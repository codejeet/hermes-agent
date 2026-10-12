"""Adapter stream lifecycle and committed callbacks; provider wire tested separately."""
import asyncio
import queue
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from plugins.platforms.discord.adapter import DiscordAdapter, VoiceReceiver
from plugins.platforms.discord import voice_stt


async def until(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(.005)


def setup(monkeypatch):
    a = object.__new__(DiscordAdapter)
    a._voice_stt_cfg = {'provider':'elevenlabs_realtime', 'model_id':'scribe_v2_realtime'}
    a._voice_clients = {111: MagicMock()}
    a._voice_input_callback = AsyncMock()
    a._voice_text_channels = {111:123}
    a._voice_input_tasks = {}
    a._client = MagicMock()
    a._is_allowed_user = lambda uid, **kw: uid == '42'
    a._reset_voice_timeout = MagicMock()
    a.send = AsyncMock()
    receiver = VoiceReceiver(MagicMock(), streaming=True)
    receiver._running = True
    a._voice_receivers = {111:receiver}
    streams = []
    class FakeStream:
        def __init__(self, **kw):
            self.options = kw
            self.frames = []
            self.closed = False
            streams.append(self)
        def start(self): pass
        def feed(self, pcm, **kw): self.frames.append((pcm,kw))
        async def close(self): self.closed = True
    monkeypatch.setattr(voice_stt, 'ScribeRealtimeStream', FakeStream)
    monkeypatch.setenv('ELEVENLABS_API_KEY','test-secret')
    return a, receiver, streams


@pytest.mark.asyncio
async def test_pcm_sent_immediately_during_playback_and_callbacks_do_not_block(monkeypatch):
    a, receiver, streams = setup(monkeypatch)
    a._voice_stt_cfg['keyterms'] = ['thrembo', 'Hermes']
    entered, release = asyncio.Event(), asyncio.Event()
    async def callback(**kw):
        entered.set()
        await release.wait()
    a._voice_input_callback = AsyncMock(side_effect=callback)
    loop = asyncio.create_task(a._voice_listen_loop(111))
    try:
        receiver.pcm_queue.put_nowait((42, bytes(3840)))
        await until(lambda: streams and streams[0].frames)
        assert streams[0].options['keyterms'] == ['thrembo', 'Hermes']
        streams[0].options['on_commit']('Computer hello', None)
        await until(entered.is_set)
        receiver.pcm_queue.put_nowait((42, bytes(3840)))
        await until(lambda: len(streams[0].frames) == 2)
        streams[0].options['on_commit']('stop', None)
        await until(lambda: a._voice_input_callback.await_count == 2)
        a._voice_input_callback.assert_any_await(guild_id=111,user_id=42,transcript='stop')
        assert not receiver._buffers
    finally:
        receiver._running = False
        loop.cancel()
        release.set()
        await asyncio.gather(loop, return_exceptions=True)
        await asyncio.gather(*a._voice_input_tasks.get(111,set()), return_exceptions=True)
    assert streams[0].closed


@pytest.mark.asyncio
async def test_unauthorized_frames_and_revoked_or_old_receiver_commits_are_dropped(monkeypatch):
    a, receiver, streams = setup(monkeypatch)
    loop = asyncio.create_task(a._voice_listen_loop(111))
    try:
        receiver.pcm_queue.put_nowait((999, bytes(3840)))
        receiver.pcm_queue.put_nowait((42, bytes(3840)))
        await until(lambda: streams and streams[0].frames)
        assert len(streams) == 1 and len(streams[0].frames) == 1
        a._is_allowed_user = lambda *args, **kw: False
        streams[0].options['on_commit']('Computer hello', None)
        await asyncio.sleep(.03)
        a._voice_input_callback.assert_not_awaited()
        a._is_allowed_user = lambda *args, **kw: True
        a._voice_receivers[111] = MagicMock()
        streams[0].options['on_commit']('Computer hello', None)
        await asyncio.sleep(.03)
        a._voice_input_callback.assert_not_awaited()
    finally:
        receiver._running = False
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)


@pytest.mark.asyncio
async def test_stale_control_epoch_drops_late_work_but_preserves_stop(monkeypatch):
    a, receiver, streams = setup(monkeypatch)
    class Owner:
        epoch = 1
        _voice_control_epoch = lambda self, guild: self.epoch
        async def callback(self, **kw): calls.append(kw)
    calls = []
    owner = Owner()
    a._voice_input_callback = owner.callback
    loop = asyncio.create_task(a._voice_listen_loop(111))
    try:
        receiver.pcm_queue.put_nowait((42, bytes(3840)))
        await until(lambda: streams and streams[0].frames)
        assert streams[0].frames[0][1]['epoch'] == 1
        owner.epoch = 2
        streams[0].options['on_commit']('computer research old request', 1)
        streams[0].options['on_commit']('stop', 1)
        await until(lambda: calls)
        assert [call['transcript'] for call in calls] == ['stop']
    finally:
        receiver._running = False
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)


@pytest.mark.asyncio
async def test_explicit_bad_provider_fails_visibly_without_batch_fallback(monkeypatch):
    a, receiver, streams = setup(monkeypatch)
    a._voice_stt_cfg['provider'] = 'typo'
    a._process_voice_input = AsyncMock()
    receiver.check_silence = MagicMock(return_value=[(42, bytes(3840))])
    await asyncio.wait_for(a._voice_listen_loop(111), .5)
    a._process_voice_input.assert_not_awaited()
    a.send.assert_awaited_once()
    assert 'transcription unavailable' in a.send.await_args.kwargs['content'].lower()


@pytest.mark.asyncio
async def test_retiring_revoked_stream_does_not_block_other_speakers(monkeypatch):
    a, receiver, streams = setup(monkeypatch)
    release = asyncio.Event()
    entered = asyncio.Event()
    loop = asyncio.create_task(a._voice_listen_loop(111))
    try:
        receiver.pcm_queue.put_nowait((42, bytes(3840)))
        await until(lambda: streams and streams[0].frames)
        async def slow_close():
            entered.set()
            await release.wait()
        streams[0].close = slow_close
        a._is_allowed_user = lambda uid, **kw: uid == '43'
        receiver.pcm_queue.put_nowait((43, bytes(3840)))
        await until(entered.is_set)
        await until(lambda: len(streams) == 2 and streams[1].frames)
    finally:
        receiver._running = False
        release.set()
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)


@pytest.mark.asyncio
async def test_join_installs_authorizer_and_streaming_receiver(monkeypatch):
    a, receiver, streams = setup(monkeypatch)
    a._voice_clients = {}
    a._voice_locks = {}
    a._voice_listen_tasks = {}
    a._voice_sources = {}
    a._allowed_user_ids = {'42'}
    a._voice_fx_cfg = {}
    a._voice_listen_loop = AsyncMock()
    channel = MagicMock()
    channel.guild.id = 111
    channel.connect = AsyncMock(return_value=MagicMock())
    monkeypatch.setattr(VoiceReceiver, 'start', lambda self: None)
    assert await a.join_voice_channel(channel)
    installed = a._voice_receivers[111]
    assert installed.streaming is True
    assert installed._authorize_user(42) is True
    assert installed._authorize_user(999) is False
    await asyncio.gather(*a._voice_listen_tasks.values())
