"""Finite media shares the real PCM mixer with speech, never its serial queue."""
import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.gateway.test_discord_voice_mixer import _make_adapter, vm, np


def pcm(value, frames=1):
    return np.full(vm.FRAME_SIZE // 2 * frames, value, dtype=np.int16).tobytes()


def level(frame):
    return int(np.frombuffer(frame, dtype=np.int16)[0])


def test_media_ducks_without_pausing_then_smoothly_restores_and_finishes():
    mixer = vm.VoiceMixer(duck_release_ms=80)
    # Frame-varying content proves the playhead advances even while ducked.
    mixer.play_media(b''.join(pcm(v) for v in range(1000, 9000, 1000)))
    assert mixer.media_active and not mixer.speech_active
    assert level(mixer.read()) == 1000
    mixer.play_speech(pcm(100, 2), fade_in_ms=0)
    assert level(mixer.read()) == 500  # second media frame * .2 + speech
    assert level(mixer.read()) == 700
    # Release: .4, .6, .8, 1.0, continuing from frame four, no replay.
    assert [level(mixer.read()) for _ in range(5)] == [1600, 3000, 4800, 7000, 8000]
    assert mixer.read() == vm.SILENCE_FRAME
    assert not mixer.media_active and not mixer.speech_active
    assert mixer.read() == vm.SILENCE_FRAME  # finite, never loops


def test_media_does_not_replace_or_duck_ambient_and_speech_stop_only_releases():
    mixer = vm.VoiceMixer(ambient_gain=.5, duck_gain=.1, duck_release_ms=40)
    mixer.set_ambient(pcm(1000))
    for _ in range(10):
        mixer.read()  # finish ambient fade
    mixer.play_media(pcm(2000, 10))
    assert level(mixer.read()) == 2500
    mixer.play_speech(pcm(100, 5), fade_in_ms=0)
    assert level(mixer.read()) == 600
    mixer.stop_speech()
    assert mixer.media_active
    assert level(mixer.read()) == 1500  # ambient .3 + media .6
    assert level(mixer.read()) == 2500
    mixer.stop_media()
    assert not mixer.media_active
    assert level(mixer.read()) == 500


def test_cleanup_closes_all_lanes_and_rejects_late_insertions():
    mixer = vm.VoiceMixer()
    mixer.play_media(pcm(1000))
    mixer.play_speech(pcm(1000))
    mixer.cleanup()
    mixer.play_media(pcm(1000))
    mixer.play_speech(pcm(1000))
    mixer.set_ambient(pcm(1000))
    assert not mixer.media_active and not mixer.speech_active
    assert mixer.read() == vm.SILENCE_FRAME


def ready_adapter(monkeypatch):
    adapter = _make_adapter({'speech_gain': 1.0, 'lead_silence_ms': 0})
    adapter._voice_clients[111] = MagicMock()
    adapter._voice_clients[111].is_connected.return_value = True
    adapter._voice_receivers[111] = MagicMock()
    adapter._reset_voice_timeout = MagicMock()
    adapter._playback_timeout_for_audio = AsyncMock(return_value=10)
    mixer = vm.VoiceMixer()
    adapter._voice_mixers[111] = mixer
    monkeypatch.setattr(vm, 'decode_to_pcm', lambda path: pcm(1000, 100))
    return adapter, mixer


async def until(predicate):
    async with asyncio.timeout(1):
        while not predicate():
            await asyncio.sleep(.001)


async def cancel(*tasks):
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_speech_overlaps_media_but_each_lane_remains_serial(monkeypatch):
    adapter, mixer = ready_adapter(monkeypatch)
    tasks = []
    try:
        tasks.append(asyncio.create_task(adapter.play_voice_audio(111, 'music')))
        await until(lambda: mixer.media_active)
        assert adapter.is_voice_audio_active(111)
        assert not mixer.speech_active
        assert level(mixer.read()) == 1000  # media has no TTS fade/lead
        tasks.append(asyncio.create_task(adapter.play_voice_audio(111, 'next music')))
        tasks.append(asyncio.create_task(adapter.play_in_voice_channel(111, 'reply')))
        await until(lambda: mixer.speech_active)
        tasks.append(asyncio.create_task(adapter.play_in_voice_channel(111, 'next reply')))
        await asyncio.sleep(.01)
        assert adapter._playback_timeout_for_audio.await_count == 2
        assert level(mixer.read()) == 700  # half speech fade + ducked media
        assert level(mixer.read()) == 1200
        # Finishing/cancelling speech must not interrupt the other lane.
        await cancel(tasks[2], tasks[3])
        assert mixer.media_active
        assert not mixer.speech_active
        assert 200 < level(mixer.read()) < 1000
        adapter._voice_receivers[111].pause.assert_not_called()
        adapter._voice_receivers[111].stop.assert_not_called()
        adapter._voice_clients[111].stop.assert_not_called()
    finally:
        await cancel(*tasks)
    assert not mixer.media_active


@pytest.mark.asyncio
@pytest.mark.parametrize('mute', [False, True])
async def test_stop_invalidates_both_active_and_queued_lanes(monkeypatch, mute):
    adapter, mixer = ready_adapter(monkeypatch)
    mixer.set_ambient(pcm(500))
    tasks = [asyncio.create_task(adapter.play_voice_audio(111, 'media')),
             asyncio.create_task(adapter.play_in_voice_channel(111, 'speech'))]
    try:
        await until(lambda: mixer.media_active and mixer.speech_active)
        tasks.extend([asyncio.create_task(adapter.play_voice_audio(111, 'queued media')),
                      asyncio.create_task(adapter.play_in_voice_channel(111, 'queued speech'))])
        await asyncio.sleep(0)
        adapter.stop_voice_audio(111, mute=mute)
        adapter.resume_voice_audio(111)  # cannot revive old work
        assert not adapter.is_voice_audio_active(111)
        assert mixer.read() == vm.SILENCE_FRAME
        assert await asyncio.wait_for(asyncio.gather(*tasks), 1) == [False] * 4
        assert adapter._playback_timeout_for_audio.await_count == 2
        assert mixer.read() == vm.SILENCE_FRAME
    finally:
        await cancel(*tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize('lane', ['media', 'speech'])
@pytest.mark.parametrize('operation', ['stop', 'cancel'])
async def test_decode_cannot_revive_cancelled_lane_or_kill_other_lane(monkeypatch, lane, operation):
    adapter, mixer = ready_adapter(monkeypatch)
    entered, release, returned = threading.Event(), threading.Event(), threading.Event()
    def decode(path):
        entered.set()
        assert release.wait(2)
        returned.set()
        return pcm(1000, 5)
    monkeypatch.setattr(vm, 'decode_to_pcm', decode)
    play = adapter.play_voice_audio if lane == 'media' else adapter.play_in_voice_channel
    task = asyncio.create_task(play(111, 'slow'))
    try:
        await until(entered.is_set)
        if operation == 'stop':
            adapter.stop_voice_audio(111)
        else:
            task.cancel()
        # Start unrelated/new audio while the old decode is still running.
        mixer.play_media(pcm(2000, 10))
        mixer.play_speech(pcm(500, 10), fade_in_ms=0)
        release.set()
        result = (await asyncio.gather(task, return_exceptions=True))[0]
        await until(returned.is_set)
        assert result is False if operation == 'stop' else isinstance(result, asyncio.CancelledError)
        assert level(mixer.read()) == 900
    finally:
        release.set()
        await cancel(task)


@pytest.mark.asyncio
async def test_media_cancellation_does_not_stop_speech(monkeypatch):
    adapter, mixer = ready_adapter(monkeypatch)
    task = asyncio.create_task(adapter.play_voice_audio(111, 'music'))
    try:
        await until(lambda: mixer.media_active)
        mixer.play_speech(pcm(500, 10), fade_in_ms=0)
        await cancel(task)
        assert mixer.speech_active and not mixer.media_active
        assert level(mixer.read()) == 500
    finally:
        await cancel(task)


@pytest.mark.asyncio
async def test_media_decode_failure_does_not_fall_back_to_stopping_continuous_player(monkeypatch):
    adapter, mixer = ready_adapter(monkeypatch)
    mixer.play_speech(pcm(1000, 10), fade_in_ms=0)
    monkeypatch.setattr(vm, 'decode_to_pcm', lambda path: None)
    assert not await asyncio.wait_for(adapter.play_voice_audio(111, 'bad'), .5)
    assert mixer.speech_active
    adapter._voice_clients[111].play.assert_not_called()
    adapter._voice_clients[111].stop.assert_not_called()


@pytest.mark.asyncio
async def test_tool_status_observes_media_not_continuous_transport(monkeypatch):
    from tools.voice_audio_tool import control, AudioFile
    adapter, mixer = ready_adapter(monkeypatch)
    gate = asyncio.Event()
    async def probe(path):
        await gate.wait()
        return 10
    adapter._playback_timeout_for_audio = probe
    await control(adapter, 111, 'play', media=AudioFile('music', 2), epoch=0)
    task = adapter._voice_audio_tool_states[111]['task']
    try:
        await asyncio.sleep(0)
        assert (await control(adapter, 111, 'status'))['status'] == 'queued'
        gate.set()
        await until(lambda: mixer.media_active)
        assert (await control(adapter, 111, 'status'))['status'] == 'playing'
        mixer.play_speech(pcm(100, 2))
        assert (await control(adapter, 111, 'status'))['status'] == 'playing'
        adapter.stop_voice_audio(111)
        assert (await control(adapter, 111, 'status'))['status'] == 'interrupted'
        await task
    finally:
        gate.set()
        await cancel(task)


@pytest.mark.asyncio
async def test_finishing_speech_does_not_arm_idle_disconnect_during_media(monkeypatch):
    adapter, mixer = ready_adapter(monkeypatch)
    media = asyncio.create_task(adapter.play_voice_audio(111, 'music'))
    speech = asyncio.create_task(adapter.play_in_voice_channel(111, 'reply'))
    try:
        await until(lambda: mixer.media_active and mixer.speech_active)
        await cancel(speech)
        adapter._reset_voice_timeout.assert_not_called()
        await cancel(media)
        adapter._reset_voice_timeout.assert_called_once_with(111)
    finally:
        await cancel(media, speech)


@pytest.mark.asyncio
@pytest.mark.parametrize('lane', ['media', 'speech'])
async def test_sticky_mute_and_inherited_output_guard_block_both_lanes(monkeypatch, lane):
    from gateway.voice_director import _VOICE_OUTPUT_GUARD
    adapter, mixer = ready_adapter(monkeypatch)
    play = adapter.play_voice_audio if lane == 'media' else adapter.play_in_voice_channel
    adapter.stop_voice_audio(111, mute=True)
    assert not await play(111, 'muted')
    adapter.resume_voice_audio(111)
    token = _VOICE_OUTPUT_GUARD.set(lambda: False)
    try:
        assert not await play(111, 'late job')
    finally:
        _VOICE_OUTPUT_GUARD.reset(token)
    adapter._playback_timeout_for_audio.assert_not_awaited()
    assert not mixer.media_active and not mixer.speech_active


@pytest.mark.asyncio
async def test_legacy_media_and_speech_still_share_serial_transport(monkeypatch):
    import plugins.platforms.discord.adapter as module
    adapter, mixer = ready_adapter(monkeypatch)
    adapter._voice_mixers.clear()
    vc = adapter._voice_clients[111]
    playing = [False]
    callbacks = []
    vc.is_playing.side_effect = lambda: playing[0]
    def play(source, after):
        assert not playing[0]
        playing[0] = True
        callbacks.append(after)
    vc.play.side_effect = play
    monkeypatch.setattr(module.discord, 'FFmpegPCMAudio', MagicMock())
    monkeypatch.setattr(module.discord, 'PCMVolumeTransformer', MagicMock())
    media = asyncio.create_task(adapter.play_voice_audio(111, 'music'))
    speech = asyncio.create_task(adapter.play_in_voice_channel(111, 'reply'))
    try:
        await until(lambda: len(callbacks) == 1)
        await asyncio.sleep(.01)
        assert len(callbacks) == 1
        playing[0] = False
        callbacks[0](None)
        assert await asyncio.wait_for(media, 1)
        await until(lambda: len(callbacks) == 2)
        playing[0] = False
        callbacks[1](None)
        assert await asyncio.wait_for(speech, 1)
        adapter._voice_receivers[111].pause.assert_not_called()
        vc.stop.assert_not_called()
    finally:
        await cancel(media, speech)


@pytest.mark.asyncio
async def test_natural_media_completion_releases_only_media_queue(monkeypatch):
    adapter, mixer = ready_adapter(monkeypatch)
    monkeypatch.setattr(vm, 'decode_to_pcm', lambda path: pcm(2000 if path == 'next' else 1000, 2))
    first = asyncio.create_task(adapter.play_voice_audio(111, 'first'))
    second = None
    try:
        await until(lambda: mixer.media_active)
        second = asyncio.create_task(adapter.play_voice_audio(111, 'next'))
        mixer.play_speech(pcm(500, 100), fade_in_ms=0)
        assert [level(mixer.read()) for _ in range(3)] == [700, 700, 500]
        assert await asyncio.wait_for(first, 1)
        await until(lambda: mixer.media_active)
        assert mixer.speech_active
        assert [level(mixer.read()) for _ in range(3)] == [900, 900, 500]
        assert await asyncio.wait_for(second, 1)
        assert not mixer.media_active
        assert mixer.speech_active
    finally:
        await cancel(first, *([second] if second is not None else []))


@pytest.mark.asyncio
async def test_listener_activity_cannot_rearm_timeout_during_decode(monkeypatch):
    adapter, mixer = ready_adapter(monkeypatch)
    # Exercise the real timeout method, not just its playback call site.
    del adapter._reset_voice_timeout
    gate, entered = asyncio.Event(), asyncio.Event()
    async def probe(path):
        entered.set()
        await gate.wait()
        return 10
    adapter._playback_timeout_for_audio = probe
    task = asyncio.create_task(adapter.play_voice_audio(111, 'music'))
    try:
        await entered.wait()
        adapter._reset_voice_timeout(111)
        assert not adapter._voice_timeout_tasks
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    finally:
        gate.set()
        await cancel(task, *adapter._voice_timeout_tasks.values())
