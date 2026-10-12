import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.gateway.test_discord_voice_mixer import _make_adapter, vm


@pytest.mark.asyncio
async def test_media_stop_preserves_speech_and_all_audio_epoch(monkeypatch):
    a = _make_adapter()
    a._voice_clients[111] = MagicMock()
    a._voice_clients[111].is_connected.return_value = True
    a._playback_timeout_for_audio = AsyncMock(return_value=10)
    a._reset_voice_timeout = MagicMock()
    mx = vm.VoiceMixer()
    a._voice_mixers[111] = mx
    monkeypatch.setattr(vm, 'decode_to_pcm', lambda p: bytes(vm.FRAME_SIZE * 10))
    first = asyncio.create_task(a.play_voice_audio(111, 'first.wav'))
    for _ in range(100):
        if mx.media_active:
            break
        await asyncio.sleep(.001)
    assert mx.media_active
    queued = asyncio.create_task(a.play_voice_audio(111, 'queued.wav'))
    await asyncio.sleep(0)
    mx.play_speech(bytes(vm.FRAME_SIZE * 10))
    epochs = a.voice_audio_generation(111), a.voice_speech_generation(111)
    a.stop_voice_media(111)
    assert mx.speech_active and not mx.media_active
    assert (a.voice_audio_generation(111), a.voice_speech_generation(111)) == epochs
    assert await asyncio.wait_for(asyncio.gather(first, queued), 1) == [False, False]
    assert mx.speech_active


def test_media_stop_in_legacy_mode_does_not_stop_speech():
    a = _make_adapter()
    a._voice_clients[111] = MagicMock()
    a._voice_legacy_lanes = {111: 'speech'}
    a.stop_voice_media(111)
    a._voice_clients[111].stop.assert_not_called()
    a._voice_legacy_lanes[111] = 'media'
    a.stop_voice_media(111)
    a._voice_clients[111].stop.assert_called_once()
