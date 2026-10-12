"""Continuous VC: gates before routing, interruption, independent workers."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.voice_director import VoiceRoute
from tests.gateway.test_voice_director_gateway import runner, voice_config
from tests.gateway.test_discord_voice_mixer import _make_adapter, vm


def setup_vc():
    r, a = runner()
    r.config.multiplex_profiles = False
    a._voice_text_channels = {111: 123}
    a._voice_sources = {}
    a._client.get_channel.return_value = None
    a.handle_message = AsyncMock()
    a.stop_voice_audio = MagicMock()
    a.resume_voice_audio = MagicMock()
    a.voice_audio_generation.return_value = 0
    a.is_voice_audio_active.return_value = False
    r._is_user_authorized = lambda source: source.user_id == '42'
    r._is_duplicate_voice_transcript = lambda *args: False
    r._voice_director_history = AsyncMock(return_value=[])
    r._background_tasks = set()
    r._run_voice_job = AsyncMock(return_value='Done')
    return r, a


@pytest.mark.asyncio
async def test_unaddressed_input_never_calls_model_or_dispatch(voice_config, monkeypatch):
    r, a = setup_vc()
    route = AsyncMock(return_value=VoiceRoute('direct', 'hi', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'what do you want for dinner')
    route.assert_not_awaited()
    a.handle_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('wake', ['Computer', 'AI', 'A. I.', 'Thrembo', 'Thrombo', 'Trembo', 'Frog', 'Pepe', 'Hey computer'])
async def test_wake_and_same_user_followup(voice_config, monkeypatch, wake):
    r, a = setup_vc()
    route = AsyncMock(return_value=VoiceRoute('direct', 'Hello', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, wake + ', hello')
    await r._handle_voice_channel_input(111, 42, 'how are you')
    assert route.await_count == 2
    await asyncio.gather(*r._background_tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize('text', ['stop', 'be quiet', 'shut up', 'computer, stop', 'please stop talking', 'mute'])
async def test_authorized_stop_instant_without_router(voice_config, monkeypatch, text):
    r, a = setup_vc()
    route = AsyncMock()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 999, text)
    a.stop_voice_audio.assert_not_called()
    await r._handle_voice_channel_input(111, 42, text)
    a.stop_voice_audio.assert_called_once()
    route.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('text', ['computer do not stop', 'computer, explain the phrase "shut up"', 'computer, say stop', 'computer, mute the TV'])
async def test_mentions_negations_not_instant_controls(voice_config, monkeypatch, text):
    r, a = setup_vc()
    route = AsyncMock(return_value=VoiceRoute('direct', 'Okay', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, text)
    a.stop_voice_audio.assert_not_called()
    route.assert_awaited_once()
    await asyncio.gather(*r._background_tasks)


@pytest.mark.asyncio
async def test_stop_invalidates_pending_reply_and_mute_needs_unmute(voice_config, monkeypatch):
    r, a = setup_vc()
    entered, release = asyncio.Event(), asyncio.Event()
    async def route(*args, **kw):
        entered.set()
        await release.wait()
        return VoiceRoute('direct', 'Late reply', False, '')
    router = AsyncMock(side_effect=route)
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', router)
    task = asyncio.create_task(r._handle_voice_channel_input(111, 42, 'computer hello'))
    await entered.wait()
    await r._handle_voice_channel_input(111, 42, 'mute')
    release.set()
    await task
    await r._handle_voice_channel_input(111, 42, 'computer hello again')
    assert router.await_count == 1
    r._send_voice_reply.assert_not_awaited()
    await r._handle_voice_channel_input(111, 42, 'unmute')
    await r._handle_voice_channel_input(111, 42, 'computer hello again')
    assert router.await_count == 2
    await asyncio.gather(*r._background_tasks)


@pytest.mark.asyncio
async def test_independent_jobs_and_social_reply_while_first_job_blocked(voice_config, monkeypatch):
    r, a = setup_vc()
    starts = []
    release = asyncio.Event()
    async def work(event, *args, **kw):
        starts.append(event.text)
        await release.wait()
        return 'Done'
    r._run_voice_job = work
    routes = [VoiceRoute('work', '', True, ''), VoiceRoute('work', '', True, ''), VoiceRoute('direct', 'You bet', False, '')]
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(side_effect=routes))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize', AsyncMock(return_value='Done'))
    await r._handle_voice_channel_input(111, 42, 'computer research A')
    await asyncio.sleep(0)
    await r._handle_voice_channel_input(111, 42, 'computer research B')
    await asyncio.sleep(0)
    await r._handle_voice_channel_input(111, 42, 'thanks')
    await asyncio.sleep(0)
    assert len(starts) == 2
    assert any(call.args[1] == 'You bet' for call in r._send_voice_reply.await_args_list)
    release.set()
    await asyncio.gather(*r._background_tasks)


@pytest.mark.asyncio
async def test_media_stop_clears_current_and_queued_audio(monkeypatch):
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
    second = asyncio.create_task(a.play_voice_audio(111, 'queued.wav'))
    await asyncio.sleep(0)
    a.stop_voice_audio(111)
    assert not mx.speech_active
    assert not mx.media_active
    assert await asyncio.wait_for(asyncio.gather(first, second), 1) == [False, False]
    assert mx.read() == vm.SILENCE_FRAME


@pytest.mark.asyncio
async def test_less_obvious_control_during_playback_needs_no_wake(voice_config, monkeypatch):
    r, a = setup_vc()
    a.is_voice_audio_active.return_value = True
    classify = AsyncMock(return_value='stop')
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.control', classify, raising=False)
    route = AsyncMock()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'give my ears a rest')
    classify.assert_awaited_once()
    route.assert_not_awaited()
    a.stop_voice_audio.assert_called_once()


@pytest.mark.asyncio
async def test_addressed_question_keeps_media_playing(voice_config, monkeypatch):
    r, _ = setup_vc()
    a = _make_adapter()
    a._voice_clients[111] = MagicMock()
    a._voice_text_channels = {111: 123}
    a._client.get_channel.return_value = None
    mixer = vm.VoiceMixer()
    a._send_with_retry = AsyncMock()
    a._voice_mixers[111] = mixer
    mixer.play_media(bytes(vm.FRAME_SIZE * 10))
    # Use the real adapter so the public activity API cannot hide the lane.
    from gateway.config import Platform
    r.adapters[Platform.DISCORD] = a
    route = AsyncMock(return_value=VoiceRoute('direct', 'Hello', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    before = a.voice_audio_generation(111)
    await r._handle_voice_channel_input(111, 42, 'computer how are you')
    route.assert_awaited_once()
    assert mixer.media_active
    assert a.voice_audio_generation(111) == before
    await asyncio.gather(*r._background_tasks)
    await r._handle_voice_channel_input(111, 42, 'stop')
    assert not mixer.media_active


@pytest.mark.asyncio
async def test_receiver_keeps_polling_while_transcription_callback_waits():
    a = _make_adapter()
    a._reset_voice_timeout = MagicMock()
    a._is_allowed_user = lambda *args, **kw: True
    receiver = MagicMock(_running=True)
    a._voice_receivers[111] = receiver
    calls = []
    started, release = asyncio.Event(), asyncio.Event()
    def check():
        calls.append(1)
        if len(calls) == 1:
            return [(42, b'pcm')]
        receiver._running = False
        release.set()
        return []
    receiver.check_silence.side_effect = check
    async def process(*args):
        started.set()
        await release.wait()
    a._process_voice_input = process
    loop = asyncio.create_task(a._voice_listen_loop(111))
    try:
        await asyncio.wait_for(started.wait(), 1)
        await asyncio.wait_for(asyncio.shield(loop), .7)
        assert len(calls) >= 2
    finally:
        receiver._running = False
        release.set()
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)


@pytest.mark.asyncio
async def test_worker_uses_isolated_ids_real_source_context_and_cleans_slots(voice_config, monkeypatch, tmp_path):
    import sys
    import gateway.run as run
    from gateway.config import GatewayConfig
    from gateway.session_context import get_session_env
    from tests.gateway.test_voice_director_gateway import event
    from tests.gateway.test_streaming_tts_gateway_regression import _setup_monkeypatches, _make_runner, _NoopAgent
    _setup_monkeypatches(monkeypatch, tmp_path)
    monkeypatch.setattr(run, '_load_gateway_config', lambda: voice_config)
    monkeypatch.setattr(run, '_resolve_runtime_agent_kwargs_for_provider', lambda p: {'provider': p, 'api_key': 'fake'})
    captured = []
    class Agent(_NoopAgent):
        def __init__(self, **kw):
            super().__init__(**kw)
            captured.append((kw, {'session_key': get_session_env('HERMES_SESSION_KEY'), 'user_id': get_session_env('HERMES_SESSION_USER_ID')}))
        def run_conversation(self, *args, **kw):
            import time
            time.sleep(.1)  # let the real gateway register its running-agent slot
            return super().run_conversation(*args, **kw)
    monkeypatch.setattr(sys.modules['run_agent'], 'AIAgent', Agent)
    r = _make_runner()
    r.config = GatewayConfig()
    r._draining = False
    e = event('computer research it')
    e.channel_prompt = 'Policy for this room'
    await asyncio.gather(r._run_voice_job(e, 'owner', []), r._run_voice_job(e, 'owner', []))
    assert len(captured) == 2
    assert len({kw['session_id'] for kw, _ in captured}) == 2
    for kw, ctx in captured:
        assert kw['model'] == 'heavy-test'
        assert kw['user_id'] == 'u1' and kw['chat_id'] == '123'
        assert ctx['session_key'].startswith('owner:voice-job:')
        assert ctx['user_id'] == 'u1'
    assert not r._running_agents
    assert not r._agent_cache


@pytest.mark.asyncio
async def test_dependent_job_waits_but_stop_does_not_cancel_work(voice_config, monkeypatch):
    r, a = setup_vc()
    release, started = asyncio.Event(), asyncio.Event()
    calls = []
    async def job(event, owner, history):
        calls.append((event.text, list(history)))
        started.set()
        if len(calls) == 1:
            await release.wait()
            return 'Research result A'
        return 'Dependent result B'
    r._run_voice_job = job
    routes = [VoiceRoute('work', '', True, ''), VoiceRoute('queue', '', True, '')]
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(side_effect=routes))
    summary = AsyncMock(return_value='Summary')
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize', summary)
    await r._handle_voice_channel_input(111, 42, 'computer research A')
    await started.wait()
    await r._handle_voice_channel_input(111, 42, 'after that check B')
    await asyncio.sleep(0)
    assert len(calls) == 1
    await r._handle_voice_channel_input(111, 42, 'stop')
    release.set()
    await asyncio.gather(*r._background_tasks)
    assert len(calls) == 2
    assert any(row['content'] == 'Research result A' for row in calls[1][1])
    summary.assert_not_awaited()
    r._send_voice_reply.assert_not_awaited()
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    # Stop silences audio; completed work still reaches the original text chat.
    assert a._send_with_retry.await_count == 2


@pytest.mark.asyncio
async def test_expired_followup_and_different_speaker_do_not_route(voice_config, monkeypatch):
    r, a = setup_vc()
    r._is_user_authorized = lambda source: True
    route = AsyncMock(return_value=VoiceRoute('direct', 'Hi', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'computer hello')
    await r._handle_voice_channel_input(111, 43, 'hello')
    r._voice_loop_state(111)['followups']['42'] = 0
    await r._handle_voice_channel_input(111, 42, 'hello')
    assert route.await_count == 1
    await asyncio.gather(*r._background_tasks)


@pytest.mark.asyncio
async def test_stop_during_canned_ack_synthesis_never_restarts_audio(monkeypatch, tmp_path):
    import json
    a = _make_adapter({'ack_enabled': True})
    mx = vm.VoiceMixer()
    a._voice_mixers[111] = mx
    a._reset_voice_timeout = MagicMock()
    def tts(**kw):
        p = tmp_path / 'ack.mp3'
        p.write_bytes(b'audio')
        a.stop_voice_audio(111)
        return json.dumps({'success': True, 'file_path': str(p)})
    monkeypatch.setattr('tools.tts_tool.text_to_speech_tool', tts)
    monkeypatch.setattr(vm, 'decode_to_pcm', lambda p: bytes(vm.FRAME_SIZE))
    assert not await a.play_ack_in_voice(111, 'One moment')
    assert not mx.speech_active


@pytest.mark.asyncio
async def test_pending_normal_tts_is_also_invalidated_by_stop(monkeypatch, tmp_path):
    import json
    import gateway.run as run
    from tests.gateway.test_voice_director_gateway import event
    r, _ = runner()
    a = _make_adapter()
    a._voice_clients[111] = MagicMock()
    a._voice_clients[111].is_connected.return_value = True
    a._play_in_voice_channel_unlocked = AsyncMock(return_value=True)
    r.adapters[event().source.platform] = a
    e = event()
    e.raw_message = SimpleNamespace(guild_id=111, guild=None)
    def tts(**kw):
        p = tmp_path / 'tts.mp3'
        p.write_bytes(b'audio')
        a.stop_voice_audio(111)
        return json.dumps({'success': True, 'file_path': str(p)})
    monkeypatch.setattr('tools.tts_tool.text_to_speech_tool', tts)
    assert not await run.GatewayRunner._send_voice_reply(r, e, 'late')
    a._play_in_voice_channel_unlocked.assert_not_awaited()


@pytest.mark.asyncio
async def test_dependent_worker_does_not_wait_for_previous_final_audio(voice_config, monkeypatch):
    r, a = setup_vc()
    first_release, second_started, audio_release, first_started = [asyncio.Event() for _ in range(4)]
    async def job(event, owner, history):
        if event.text.endswith('A'):
            first_started.set()
            await first_release.wait()
        else:
            second_started.set()
        return 'Done'
    async def speak(*args):
        await audio_release.wait()
    r._run_voice_job = job
    r._send_voice_reply = speak
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(side_effect=[
        VoiceRoute('work', '', True, ''), VoiceRoute('queue', '', True, '')]))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize', AsyncMock(return_value='Done'))
    await r._handle_voice_channel_input(111, 42, 'computer research A')
    await first_started.wait()
    await r._handle_voice_channel_input(111, 42, 'then research B')
    first_release.set()
    try:
        await asyncio.wait_for(second_started.wait(), .5)
    finally:
        audio_release.set()
        while r._background_tasks:
            await asyncio.gather(*r._background_tasks)


@pytest.mark.asyncio
async def test_adapter_stop_also_suppresses_late_job_final(voice_config, monkeypatch):
    r, a = setup_vc()
    epoch = [0]
    a.voice_audio_generation.side_effect = lambda guild: epoch[0]
    release, started = asyncio.Event(), asyncio.Event()
    async def job(*args):
        started.set()
        await release.wait()
        return 'Late final'
    r._run_voice_job = job
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(return_value=VoiceRoute('work', '', True, '')))
    summary = AsyncMock()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize', summary)
    await r._handle_voice_channel_input(111, 42, 'computer research it')
    await started.wait()
    epoch[0] += 1  # public audio tool stop or disconnect, not the voice parser
    release.set()
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    a._send_with_retry.assert_awaited_once()
    summary.assert_not_awaited()


@pytest.mark.asyncio
async def test_followup_window_starts_after_spoken_reply(voice_config, monkeypatch):
    r, a = setup_vc()
    voice_config['voice']['followup_window_seconds'] = .05
    async def speak(*args):
        await asyncio.sleep(.06)
        return True
    r._send_voice_reply = speak
    route = AsyncMock(return_value=VoiceRoute('direct', 'Hi', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'computer hello')
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    await r._handle_voice_channel_input(111, 42, 'thanks')
    assert route.await_count == 2
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)


@pytest.mark.asyncio
async def test_real_stt_path_accepts_thanks_only_in_addressed_followup(voice_config, monkeypatch):
    from plugins.platforms.discord.adapter import VoiceReceiver
    r, routed_adapter = setup_vc()
    a = _make_adapter()
    a._voice_input_callback = r._handle_voice_channel_input
    monkeypatch.setattr(VoiceReceiver, 'pcm_to_wav', lambda *args: None)
    monkeypatch.setattr('tools.transcription_tools.transcribe_audio', lambda *args: {'success': True, 'transcript': 'Thanks.'})
    route = AsyncMock(return_value=VoiceRoute('direct', 'You bet', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await a._process_voice_input(111, 42, b'pcm')
    route.assert_not_awaited()
    await r._handle_voice_channel_input(111, 42, 'computer hello')
    await a._process_voice_input(111, 42, b'pcm')
    assert route.await_count == 2
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)


@pytest.mark.asyncio
async def test_leave_invalidates_audio_and_cancels_pending_stt():
    a = _make_adapter()
    pending = asyncio.create_task(asyncio.Event().wait())
    await asyncio.sleep(0)
    a._voice_input_tasks = {111: {pending}}
    before = a.voice_audio_generation(111)
    try:
        await a.leave_voice_channel(111)
        await asyncio.sleep(0)
        assert pending.cancelled()
        assert a.voice_audio_generation(111) > before
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
async def test_legacy_playback_never_pauses_receiver(monkeypatch):
    from plugins.platforms.discord import adapter as discord_module
    a = _make_adapter()
    vc = MagicMock()
    vc.is_connected.return_value = True
    vc.is_playing.return_value = False
    vc.play.side_effect = lambda source, after: after(None)
    a._voice_clients[111] = vc
    a._voice_receivers[111] = MagicMock()
    a._playback_timeout_for_audio = AsyncMock(return_value=1)
    a._reset_voice_timeout = MagicMock()
    monkeypatch.setattr(discord_module.discord, 'FFmpegPCMAudio', MagicMock())
    monkeypatch.setattr(discord_module.discord, 'PCMVolumeTransformer', MagicMock())
    assert await a.play_voice_audio(111, 'clip.mp3')
    a._voice_receivers[111].pause.assert_not_called()


@pytest.mark.asyncio
async def test_draining_allows_stop_but_no_new_router_jobs(voice_config, monkeypatch):
    r, a = setup_vc()
    r._draining = True
    route = AsyncMock(return_value=VoiceRoute('work', '', True, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'computer research')
    await r._handle_voice_channel_input(111, 42, 'stop')
    route.assert_not_awaited()
    a.stop_voice_audio.assert_called_once()


@pytest.mark.asyncio
async def test_fast_lane_uses_source_profile_scope(voice_config, monkeypatch):
    from contextlib import contextmanager
    r, a = setup_vc()
    r.config.multiplex_profiles = True
    r._resolve_profile_home_for_source = lambda source: '/safe/profile'
    entered = []
    @contextmanager
    def scope(home):
        assert home == '/safe/profile'
        entered.append(home)
        try:
            yield
        finally:
            entered.pop()
    monkeypatch.setattr('gateway.run._profile_runtime_scope', scope)
    async def route(*args, **kw):
        assert entered == ['/safe/profile']
        return VoiceRoute('ignore', '', False, '')
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'computer hello')


@pytest.mark.asyncio
@pytest.mark.parametrize('text', ["computer don't stop", 'computer do not stop the music', 'computer never mute yourself'])
async def test_negated_stop_during_audio_is_not_a_barge_in(voice_config, monkeypatch, text):
    r, a = setup_vc()
    a.is_voice_audio_active.return_value = True
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(return_value=VoiceRoute('direct', 'Okay', False, '')))
    await r._handle_voice_channel_input(111, 42, text)
    a.stop_voice_audio.assert_not_called()
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)


@pytest.mark.asyncio
async def test_attachment_control_cannot_fall_through_to_heavy_job(voice_config, monkeypatch):
    from tests.gateway.test_voice_director_gateway import event
    r, a = runner()
    e = event('be quiet')
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(return_value=VoiceRoute('stop', '', False, '')))
    result = await r._voice_director_route(e, e.text, [], 'sk', None)
    assert result.response_mode == 'ignore'
