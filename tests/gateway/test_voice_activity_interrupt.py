"""PCM barge-in only silences the speech lane, never work or media."""
import asyncio
from unittest.mock import MagicMock

import pytest

from tests.gateway.test_voice_media_ducking import ready_adapter, pcm, until, cancel
from plugins.platforms.discord.voice_activity import PCMVoiceActivity


class Loop:
    def __init__(self):
        self.pending = []
    def call_soon_threadsafe(self, callback):
        self.pending.append(callback)
    def drain(self):
        callbacks, self.pending = self.pending, []
        for callback in callbacks:
            callback()


def feed(detector, uid=42, count=8, start=0.0, value=1500):
    for i in range(count):
        detector.feed(uid, pcm(value), now=start + i * .02)


def test_pcm_silence_click_gap_and_sustained_activity():
    loop, events = Loop(), []
    detector = PCMVoiceActivity(loop, events.append)
    feed(detector, count=100, value=0)
    feed(detector, count=1, start=2)
    feed(detector, count=7, start=3)
    loop.drain()
    assert events == []
    detector.feed(42, pcm(1500), now=3.14)
    loop.drain()
    assert events == [42]


def test_cooldown_bounded_handoff_and_cleanup():
    loop, events = Loop(), []
    detector = PCMVoiceActivity(loop, events.append)
    for uid in range(100):
        feed(detector, uid=uid)
    assert len(loop.pending) == 1
    assert len(detector._states) <= 64
    assert len(detector._pending) <= 64
    detector.close()
    loop.drain()
    assert not events
    assert not detector._states
    feed(detector, start=1)
    assert not loop.pending


def test_sustained_voice_notifications_have_cooldown():
    loop, events = Loop(), []
    detector = PCMVoiceActivity(loop, events.append)
    feed(detector, count=30)
    loop.drain()
    assert events == [42]
    feed(detector, count=8, start=.60)
    loop.drain()
    assert events == [42, 42]


def test_delayed_loop_activity_cannot_interrupt_later_playback(monkeypatch):
    from plugins.platforms.discord import voice_activity
    loop, events = Loop(), []
    clock = [10.0]
    monkeypatch.setattr(voice_activity.time, 'monotonic', lambda: clock[0])
    detector = PCMVoiceActivity(loop, events.append)
    feed(detector)
    clock[0] += 1
    loop.drain()
    assert events == []


def test_activity_rechecks_receiver_and_admission_and_preserves_thinking(monkeypatch):
    adapter, mixer = ready_adapter(monkeypatch)
    receiver = adapter._voice_receivers[111]
    receiver._vc = adapter._voice_clients[111]
    receiver._running = True
    adapter.is_voice_participant_allowed = MagicMock(return_value=True)
    mixer.set_ambient(pcm(500))
    mixer.play_media(pcm(1000, 100))
    adapter._on_voice_activity(111, receiver, 42)
    assert adapter.voice_speech_generation(111) == 0  # thinking only
    mixer.play_speech(pcm(1000, 100))
    adapter.is_voice_participant_allowed.return_value = False
    adapter._on_voice_activity(111, receiver, 42)
    assert mixer.speech_active
    adapter.is_voice_participant_allowed.return_value = True
    adapter._voice_receivers[111] = object()
    adapter._on_voice_activity(111, receiver, 42)
    assert mixer.speech_active  # retired receiver cannot stop a new room
    adapter._voice_receivers[111] = receiver
    receiver._running = False
    adapter._on_voice_activity(111, receiver, 42)
    assert mixer.speech_active
    receiver._running = True
    adapter._on_voice_activity(111, receiver, 42)
    assert not mixer.speech_active
    assert mixer.media_active and mixer._ambient is not None
    assert adapter.voice_speech_generation(111) == 1
    assert adapter.voice_audio_generation(111) == 0
    adapter._voice_clients[111].stop.assert_not_called()


@pytest.mark.asyncio
async def test_speech_only_stop_invalidates_queued_speech_not_media(monkeypatch):
    adapter, mixer = ready_adapter(monkeypatch)
    media = asyncio.create_task(adapter.play_voice_audio(111, 'music'))
    first = asyncio.create_task(adapter.play_in_voice_channel(111, 'speech'))
    tasks = [media, first]
    try:
        await until(lambda: mixer.media_active and mixer.speech_active)
        queued = asyncio.create_task(adapter.play_in_voice_channel(111, 'queued speech'))
        tasks.append(queued)
        await asyncio.sleep(0)
        adapter.stop_voice_speech(111)
        assert await asyncio.wait_for(asyncio.gather(first, queued), 1) == [False, False]
        assert not media.done() and mixer.media_active
        assert adapter.voice_audio_generation(111) == 0
        assert adapter._playback_timeout_for_audio.await_count == 2
        adapter.stop_voice_audio(111, mute=True)
        assert adapter.voice_speech_generation(111) == 2
        assert adapter.voice_audio_generation(111) == 1
        assert await media is False
    finally:
        await cancel(*tasks)


def test_legacy_media_is_not_speech(monkeypatch):
    adapter, _ = ready_adapter(monkeypatch)
    adapter._voice_mixers.clear()
    adapter._voice_legacy_lanes = {111: 'media'}
    adapter._voice_clients[111].is_playing.return_value = True
    assert not adapter.is_voice_speech_active(111)
    adapter.stop_voice_speech(111)
    adapter._voice_clients[111].stop.assert_not_called()
    adapter._voice_legacy_lanes[111] = 'speech'
    assert adapter.is_voice_speech_active(111)
    adapter.stop_voice_speech(111)
    adapter._voice_clients[111].stop.assert_called_once()


@pytest.mark.asyncio
async def test_ack_preparation_uses_speech_generation(monkeypatch, tmp_path):
    import json
    import threading
    from tools import tts_tool
    adapter, mixer = ready_adapter(monkeypatch)
    adapter._voice_fx_cfg['ack_enabled'] = True
    entered, release = threading.Event(), threading.Event()
    target = tmp_path / 'ack.mp3'
    target.write_bytes(b'test')
    def synthesize(**kwargs):
        entered.set()
        assert release.wait(2)
        return json.dumps({'success': True, 'file_path': str(target)})
    monkeypatch.setattr(tts_tool, 'text_to_speech_tool', synthesize)
    task = asyncio.create_task(adapter.play_ack_in_voice(111, 'One moment.'))
    try:
        await until(entered.is_set)
        adapter.stop_voice_speech(111)
        release.set()
        assert not await task
        assert not mixer.speech_active
    finally:
        release.set()
        await cancel(task)
