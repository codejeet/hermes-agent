"""Replacing media from a live job must not invalidate speech or that job."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.session_context import clear_session_vars, set_session_vars
from gateway.voice_director import _VOICE_OUTPUT_GUARD
import gateway.voice_director as director
from tests.tools.test_voice_audio_stale_control import active_adapter
from tools import voice_audio_tool as audio


@pytest.mark.asyncio
async def test_live_job_stop_then_play_preserves_speech_and_job_guard():
    a, mixer = active_adapter()
    a._playback_timeout_for_audio = AsyncMock(return_value=1)
    a._reset_voice_timeout = MagicMock()
    generation = a.voice_audio_generation(111)
    guard = lambda: a.voice_audio_generation(111) == generation
    token = _VOICE_OUTPUT_GUARD.set(guard)
    try:
        result = await audio.control(a, 111, 'stop', epoch=generation)
        assert result['success']
        assert guard(), 'media replacement invalidated its own job'
        assert mixer.speech_active
        assert not mixer.media_active
        a.play_voice_audio = AsyncMock(return_value=True)
        result = await audio.control(a, 111, 'play', epoch=generation, media=audio.AudioFile('new.wav', 1))
        assert result['status'] == 'queued'
        await a._voice_audio_tool_states[111]['task']
        a.play_voice_audio.assert_awaited_once()
    finally:
        _VOICE_OUTPUT_GUARD.reset(token)


@pytest.mark.asyncio
async def test_stop_during_file_preparation_cannot_requeue_old_media(monkeypatch):
    a, mixer = active_adapter()
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(audio, '_live_gateway', lambda: (SimpleNamespace(_gateway_loop=loop), a))
    def prepare(_):
        async def stop():
            a.stop_voice_media(111)
        asyncio.run_coroutine_threadsafe(stop(), loop).result(2)
        return audio.AudioFile('old.wav', 1)
    monkeypatch.setattr(audio, 'prepare_audio', prepare)
    tokens = set_session_vars(platform='discord', user_id='42', chat_id='55')
    token = _VOICE_OUTPUT_GUARD.set(lambda: True)
    try:
        result = json.loads(await asyncio.to_thread(audio.voice_audio_tool, 'play', 'old.wav'))
        assert result == {'success': False, 'status': 'interrupted'}
        assert mixer.speech_active
        assert not getattr(a, '_voice_audio_tool_states', {})
    finally:
        _VOICE_OUTPUT_GUARD.reset(token)
        clear_session_vars(tokens)
        for record in getattr(a, '_voice_audio_tool_states', {}).values():
            record['task'].cancel()
            await asyncio.gather(record['task'], return_exceptions=True)


@pytest.mark.asyncio
async def test_old_request_cannot_stop_media_started_after_it_was_accepted():
    a, mixer = active_adapter()
    a._voice_audio_tool_states = {111: {'status': 'playing', 'epoch': 0, 'started_at': 20}}
    token = _VOICE_OUTPUT_GUARD.set(lambda: True)
    when = director._VOICE_REQUEST_TIME.set(10)
    try:
        result = await audio.control(a, 111, 'stop', epoch=0)
        assert result == {'success': False, 'status': 'interrupted'}
        assert mixer.media_active and mixer.speech_active
    finally:
        director._VOICE_REQUEST_TIME.reset(when)
        _VOICE_OUTPUT_GUARD.reset(token)
