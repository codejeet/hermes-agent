import asyncio
from unittest.mock import AsyncMock, MagicMock
import pytest
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config
from gateway.voice_transcripts import TranscriptWindow, extract_activation


@pytest.mark.asyncio
async def test_unaddressed_and_muted_speech_is_echoed_without_model(voice_config, monkeypatch):
    r, a = setup_vc()
    channel = MagicMock()
    channel.send = AsyncMock()
    a._client.get_channel.return_value = channel
    route = AsyncMock()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'Check Paris weather')
    await r._handle_voice_channel_input(111, 42, 'mute')
    await r._handle_voice_channel_input(111, 42, 'More detail @everyone')
    await asyncio.gather(*r._background_tasks)
    texts = [c.args[0] for c in channel.send.await_args_list]
    assert len(texts) == 3
    assert 'Check Paris weather' in texts[0]
    assert '@everyone' not in ''.join(texts)
    route.assert_not_awaited()


@pytest.mark.asyncio
async def test_late_wake_delivers_original_request_to_worker(voice_config, monkeypatch):
    from gateway.voice_director import VoiceRoute
    r, a = setup_vc()
    route = AsyncMock(return_value=VoiceRoute('work', '', True, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize', AsyncMock(return_value='done'))
    await r._handle_voice_channel_input(111, 42, 'Find vegan places')
    await r._handle_voice_channel_input(111, 42, 'computer, in Paris')
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    assert route.await_args.args[0] == 'Find vegan places\nin Paris'
    assert r._run_voice_job.await_args.args[0].text == 'Find vegan places\nin Paris'


@pytest.mark.asyncio
async def test_stale_transcript_still_prints_but_cannot_wake(voice_config, monkeypatch):
    r, a = setup_vc()
    channel = MagicMock(send=AsyncMock())
    a._client.get_channel.return_value = channel
    from gateway.voice_director import VoiceRoute
    route = AsyncMock(return_value=VoiceRoute('direct', 'unwanted', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'computer stale request', transcript_only=True)
    await asyncio.gather(*r._background_tasks)
    channel.send.assert_awaited_once()
    route.assert_not_awaited()


@pytest.mark.asyncio
async def test_realtime_stale_commit_is_printed_without_execution(voice_config):
    from tests.gateway.test_discord_voice_mixer import _make_adapter
    from types import SimpleNamespace
    r, a = setup_vc()
    channel = MagicMock(send=AsyncMock())
    a._client.get_channel.return_value = channel
    actual = _make_adapter()
    receiver = SimpleNamespace(_running=True)
    actual._voice_receivers[111] = receiver
    actual._voice_input_callback = r._handle_voice_channel_input
    actual._is_allowed_user = MagicMock(return_value=True)
    r._voice_loop_state(111)['epoch'] = 1
    await actual._deliver_realtime_transcript(111, 42, 'computer old request', 0, receiver)
    await asyncio.gather(*r._background_tasks)
    channel.send.assert_awaited_once()
    r._run_voice_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_unauthorized_transcript_not_echoed_or_buffered(voice_config):
    r, a = setup_vc()
    channel = MagicMock(send=AsyncMock())
    a._client.get_channel.return_value = channel
    await r._handle_voice_channel_input(111, 999, 'computer private')
    channel.send.assert_not_awaited()
    assert not getattr(r, '_voice_transcript_window', None)



def test_activation_after_and_inside_request():
    assert extract_activation('Find vegan restaurants, computer.') == (True, 'Find vegan restaurants')
    assert extract_activation('Find restaurants, computer, near the beach') == (True, 'Find restaurants near the beach')
    assert extract_activation('Computer, find restaurants') == (True, 'find restaurants')
    assert extract_activation('computerized routing') == (False, 'computerized routing')


def test_standalone_activation_recovers_unconsumed_request():
    w = TranscriptWindow()
    w.record('a', 'Research restaurants', now=0)
    w.record('a', 'Only vegetarian ones', now=3)
    assert w.request('a', 'computer', now=4) == (True, 'Research restaurants\nOnly vegetarian ones')
    assert w.request('a', 'computer', now=5) == (True, '')


def test_before_and_after_request_and_speaker_isolation():
    w = TranscriptWindow()
    w.record('a', 'Research restaurants', now=0)
    w.record('b', 'Do not mix my conversation', now=0)
    assert w.request('a', 'computer, near the beach', now=2) == (True, 'Research restaurants\nnear the beach')
    assert w.request('b', 'pepe', now=2) == (True, 'Do not mix my conversation')


def test_expiry_bounds_and_clear_prevent_replay():
    w = TranscriptWindow(seconds=30, max_chars=100)
    w.record('a', 'old task', now=0)
    assert w.request('a', 'frog', now=31) == (True, '')
    w.record('a', 'new task', now=32)
    w.clear('a')
    assert w.request('a', 'AI', now=33) == (True, '')
    for i in range(100):
        w.record('b', 'x' * 20, now=34)
    assert len(w.request('b', 'pepe', now=35)[1]) <= 100
