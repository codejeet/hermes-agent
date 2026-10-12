import asyncio
from unittest.mock import AsyncMock
import pytest
from gateway.voice_director import VoiceRoute
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config


@pytest.mark.asyncio
async def test_addressed_question_barges_in_before_model_finishes(voice_config, monkeypatch):
    r, a = setup_vc()
    a.is_voice_audio_active.return_value = True
    entered, release = asyncio.Event(), asyncio.Event()
    async def route(*args, **kwargs):
        entered.set()
        await release.wait()
        return VoiceRoute('direct', 'A short poem.', False, '')
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    task = asyncio.create_task(r._handle_voice_channel_input(111, 42, 'computer, what is a haiku?'))
    try:
        await asyncio.wait_for(entered.wait(), .5)
        a.stop_voice_audio.assert_called_once()
    finally:
        release.set()
        await task
        await asyncio.gather(*r._background_tasks)


@pytest.mark.asyncio
async def test_stop_during_stt_drops_older_wake_request(monkeypatch):
    from tests.gateway.test_discord_voice_mixer import _make_adapter
    from plugins.platforms.discord.adapter import VoiceReceiver
    import threading
    a = _make_adapter()
    r, _ = setup_vc()
    delivered = []
    async def callback(guild_id, user_id, transcript):
        delivered.append(transcript)
    # The real callback is a bound GatewayRunner method; retain that owner.
    from types import MethodType
    async def bound(owner, **kwargs):
        await callback(**kwargs)
    a._voice_input_callback = MethodType(bound, r)
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(VoiceReceiver, 'pcm_to_wav', lambda *args: None)
    def transcribe(*args):
        started.set()
        assert release.wait(2)
        return {'success': True, 'transcript': 'computer research this'}
    monkeypatch.setattr('tools.transcription_tools.transcribe_audio', transcribe)
    task = asyncio.create_task(a._process_voice_input(111, 42, b'pcm'))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        r._voice_control(a, 111, 'stop')
    finally:
        release.set()
        await task
    assert delivered == []


@pytest.mark.asyncio
async def test_stop_sound_keeps_research_text_result(voice_config, monkeypatch):
    r, a = setup_vc()
    entered, release = asyncio.Event(), asyncio.Event()
    async def research(*args, **kwargs):
        entered.set()
        await release.wait()
        return 'The checked answer is 42.'
    r._run_voice_job = research
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(return_value=VoiceRoute('work', '', True, '')))
    await r._handle_voice_channel_input(111, 42, 'computer, research the answer')
    await entered.wait()
    await r._handle_voice_channel_input(111, 42, 'be quiet')
    release.set()
    await asyncio.gather(*r._background_tasks)
    r._send_voice_reply.assert_not_awaited()
    assert any(call.kwargs.get('content') == 'The checked answer is 42.' for call in a._send_with_retry.await_args_list)
