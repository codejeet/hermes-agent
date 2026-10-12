"""Stale workers may neither stop newer audio nor publish new media state."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.session_context import clear_session_vars, set_session_vars
from gateway.voice_director import _VOICE_OUTPUT_GUARD
from tools import voice_audio_tool as audio
from tests.gateway.test_discord_voice_mixer import _make_adapter, vm


def active_adapter():
    """Real stop implementation and mixer, without a network connection."""
    adapter = _make_adapter()
    channel = SimpleNamespace(id=77, members=[SimpleNamespace(id=42)])
    adapter._voice_clients[111] = SimpleNamespace(
        channel=channel, is_connected=lambda: True,
    )
    adapter._voice_text_channels[111] = 55
    mixer = adapter._voice_mixers[111] = vm.VoiceMixer()
    mixer.play_media(bytes(vm.FRAME_SIZE * 10))
    mixer.play_speech(bytes(vm.FRAME_SIZE * 10))
    return adapter, mixer


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', ['guard', 'epoch'])
async def test_stale_stop_preserves_newer_media_speech_and_tool_record(reason):
    adapter, mixer = active_adapter()
    task = asyncio.create_task(asyncio.Event().wait())
    record = {'status': 'playing', 'epoch': 0, 'task': task}
    adapter._voice_audio_tool_states = {111: record}
    token = _VOICE_OUTPUT_GUARD.set(lambda: reason != 'guard')
    try:
        result = await audio.control(adapter, 111, 'stop', epoch=-1 if reason == 'epoch' else 0)
        assert mixer.media_active, 'stale stop killed newer media'
        assert mixer.speech_active, 'stale stop killed newer speech'
        assert adapter.voice_audio_generation(111) == 0
        assert adapter.voice_speech_generation(111) == 0
        assert record['status'] == 'playing'
        assert not task.cancelling()
        assert result == {'success': False, 'status': 'interrupted'}
    finally:
        _VOICE_OUTPUT_GUARD.reset(token)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize('guarded', [False, True])
async def test_current_stop_distinguishes_live_job_media_from_explicit_all_audio(guarded):
    adapter, mixer = active_adapter()
    token = _VOICE_OUTPUT_GUARD.set((lambda: True) if guarded else None)
    try:
        result = await audio.control(adapter, 111, 'stop', epoch=0)
        assert result == {'success': True, 'status': 'stopped'}
        assert not mixer.media_active
        assert mixer.speech_active == guarded
        assert adapter.voice_audio_generation(111) == (0 if guarded else 1)
        assert adapter.voice_speech_generation(111) == (0 if guarded else 1)
    finally:
        _VOICE_OUTPUT_GUARD.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['play', 'stop'])
async def test_stale_control_does_not_create_shared_state(action, tmp_path):
    adapter, mixer = active_adapter()
    path = tmp_path / 'download.wav'
    path.write_bytes(b'temporary download')
    media = audio.AudioFile(str(path), .1, True) if action == 'play' else None
    token = _VOICE_OUTPUT_GUARD.set(lambda: False)
    try:
        result = await audio.control(adapter, 111, action, media=media, epoch=0)
        assert not hasattr(adapter, '_voice_audio_tool_states')
        assert result == {'success': False, 'status': 'interrupted'}
        assert mixer.media_active and mixer.speech_active
        if media is not None:
            assert not path.exists()
    finally:
        _VOICE_OUTPUT_GUARD.reset(token)
        for record in getattr(adapter, '_voice_audio_tool_states', {}).values():
            if record.get('task'):
                record['task'].cancel()
                await asyncio.gather(record['task'], return_exceptions=True)


@pytest.mark.asyncio
async def test_stale_job_guard_survives_tool_thread_and_gateway_handoff(monkeypatch):
    adapter, mixer = active_adapter()
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(audio, '_live_gateway', lambda: (SimpleNamespace(_gateway_loop=loop), adapter))
    tokens = set_session_vars(platform='discord', user_id='42', chat_id='55')
    token = _VOICE_OUTPUT_GUARD.set(lambda: False)
    try:
        result = json.loads(await asyncio.wait_for(asyncio.to_thread(audio.voice_audio_tool, 'stop'), 2))
        assert mixer.media_active and mixer.speech_active
        assert adapter.voice_audio_generation(111) == 0
        assert result == {'success': False, 'status': 'interrupted'}
    finally:
        _VOICE_OUTPUT_GUARD.reset(token)
        clear_session_vars(tokens)


@pytest.mark.asyncio
@pytest.mark.parametrize('invalidate', ['guard', 'epoch'])
async def test_stop_rechecks_after_gateway_handoff(monkeypatch, invalidate):
    adapter, mixer = active_adapter()
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(audio, '_live_gateway', lambda: (SimpleNamespace(_gateway_loop=loop), adapter))
    entered, release = asyncio.Event(), asyncio.Event()
    original_control = audio.control
    current = True

    async def delayed_control(*args, **kwargs):
        entered.set()
        await release.wait()
        return await original_control(*args, **kwargs)

    monkeypatch.setattr(audio, 'control', delayed_control)
    tokens = set_session_vars(platform='discord', user_id='42', chat_id='55')
    token = _VOICE_OUTPUT_GUARD.set(lambda: current)
    task = asyncio.create_task(asyncio.to_thread(audio.voice_audio_tool, 'stop'))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        # The worker captured epoch 0, then a newer control/session took over.
        if invalidate == 'guard':
            current = False
        else:
            adapter._voice_audio_generations = {111: 1}
        release.set()
        result = json.loads(await asyncio.wait_for(task, 2))
        assert mixer.media_active and mixer.speech_active
        assert adapter.voice_audio_generation(111) == (1 if invalidate == 'epoch' else 0)
        assert result == {'success': False, 'status': 'interrupted'}
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        _VOICE_OUTPUT_GUARD.reset(token)
        clear_session_vars(tokens)


@pytest.mark.asyncio
async def test_stale_job_can_still_read_playback_status():
    adapter, mixer = active_adapter()
    adapter._voice_audio_tool_states = {111: {'status': 'playing', 'epoch': 0, 'duration': 10}}
    token = _VOICE_OUTPUT_GUARD.set(lambda: False)
    try:
        result = await audio.control(adapter, 111, 'status')
        assert result == {'success': True, 'status': 'playing', 'duration_seconds': 10}
        assert mixer.media_active and mixer.speech_active
        assert adapter.voice_audio_generation(111) == 0
    finally:
        _VOICE_OUTPUT_GUARD.reset(token)
