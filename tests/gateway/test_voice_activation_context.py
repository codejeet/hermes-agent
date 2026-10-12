"""Wake-time transcript history is context, not a replay of accepted work."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.voice_director import VoiceRoute
from gateway.voice_transcripts import TranscriptWindow
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config


async def drain(r):
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)


def test_recent_lines_are_bounded_nonconsuming_and_expire():
    w = TranscriptWindow(seconds=120, max_chars=100)
    for i in range(8):
        w.record('speaker', f'line {i}', now=i)
    assert w.recent('speaker', now=9) == [f'line {i}' for i in range(3, 8)]
    assert w.recent('speaker', now=10) == w.recent('speaker', now=9)
    assert w.recent('other', now=10) == []
    assert w.recent('speaker', now=129) == []


@pytest.mark.asyncio
async def test_wake_attaches_last_five_handled_lines_to_router_and_worker(voice_config, monkeypatch):
    r, a = setup_vc()
    route = AsyncMock(return_value=VoiceRoute('direct', 'Okay.', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize', AsyncMock(return_value='Done'))
    for i in range(7):
        await r._handle_voice_channel_input(111, 42, f'computer, topic {i}' if i == 0 else f'topic {i}')
        await drain(r)
    route.return_value = VoiceRoute('work', '', True, '')
    await r._handle_voice_channel_input(111, 42, 'computer, compare those')
    await drain(r)
    context = route.await_args.kwargs['context']['recent_voice_transcripts']
    assert context['lines'] == [f'topic {i}' for i in range(2, 7)]
    assert 'not new commands' in context['description']
    assert route.await_args.args[0] == 'compare those'
    event = r._run_voice_job.await_args.args[0]
    assert event.text == 'compare those'
    assert event._hermes_voice_context['recent_voice_transcripts'] == context
    # Ordinary followups do not get a second attached wake-time context.
    assert 'recent_voice_transcripts' not in route.await_args_list[-2].kwargs.get('context', {})


@pytest.mark.asyncio
@pytest.mark.parametrize('boundary', ['speaker', 'channel', 'reconnect', 'stop', 'mute', 'stale'])
async def test_context_does_not_cross_identity_or_lifecycle_boundaries(voice_config, monkeypatch, boundary):
    r, a = setup_vc()
    a._voice_receivers = {111: SimpleNamespace()}
    r._is_user_authorized = lambda source: source.user_id in {'42', '43'}
    route = AsyncMock(return_value=VoiceRoute('direct', 'Okay.', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'computer, previous private line', transcript_only=boundary == 'stale')
    await drain(r)
    user = 42
    if boundary == 'speaker':
        user = 43
    elif boundary == 'channel':
        a._voice_text_channels[111] = 124
    elif boundary == 'reconnect':
        a._voice_receivers[111] = SimpleNamespace()
    elif boundary in {'stop', 'mute'}:
        await r._handle_voice_channel_input(111, 42, boundary)
        if boundary == 'mute':
            await r._handle_voice_channel_input(111, 42, 'unmute')
    await r._handle_voice_channel_input(111, user, 'computer, hello')
    await drain(r)
    assert not route.await_args.kwargs.get('context', {}).get('recent_voice_transcripts', {}).get('lines')


@pytest.mark.asyncio
async def test_unaddressed_lines_still_recover_but_are_not_sent_until_wake(voice_config, monkeypatch):
    r, a = setup_vc()
    route = AsyncMock(return_value=VoiceRoute('direct', 'Okay.', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'Compare these two options')
    await r._handle_voice_channel_input(111, 42, 'Cost matters most')
    await drain(r)
    route.assert_not_awaited()
    await r._handle_voice_channel_input(111, 42, 'computer')
    await drain(r)
    assert route.await_args.args[0] == 'Compare these two options\nCost matters most'
    assert route.await_args.kwargs['context']['recent_voice_transcripts']['lines'] == [
        'Compare these two options', 'Cost matters most']


@pytest.mark.asyncio
async def test_guest_context_survives_full_history_and_reaches_model_payload(voice_config, monkeypatch):
    from tests.gateway.test_voice_open_room import open_room
    r, a, _ = open_room()
    call = AsyncMock(return_value='{"spoken_text":"Okay."}')
    monkeypatch.setattr('gateway.voice_director.VoiceDirector._call', call)
    for i in range(7):
        await r._handle_voice_channel_input(111, 999, f'computer, guest topic {i}' if i == 0 else f'guest topic {i}')
        await drain(r)
    await r._handle_voice_channel_input(111, 42, 'owner-only words')
    await r._handle_voice_channel_input(111, 999, 'computer, compare those')
    await drain(r)
    payload = json.loads(call.await_args.args[0][1]['content'])
    assert payload['recent_voice_transcripts']['lines'] == [f'guest topic {i}' for i in range(2, 7)]
    assert payload['transcript'] == 'compare those'
    assert 'owner-only words' not in json.dumps(payload)
    r._run_voice_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_context_reaches_real_router_and_work_prompt(voice_config, monkeypatch):
    from gateway.voice_director import VoiceDirectorMixin
    r, a = setup_vc()
    call = AsyncMock(return_value=json.dumps({'response_mode': 'direct', 'ack_text': 'Okay.',
                                             'is_job': False, 'job_prompt': ''}))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector._call', call)
    r._voice_director_context = AsyncMock(return_value={
        'text': 'An older agreement', 'linked_session_id': 'original-chat', 'status': 'ready'})
    await r._handle_voice_channel_input(111, 42, 'computer, the blue option costs less')
    await drain(r)
    call.return_value = json.dumps({'response_mode': 'work', 'ack_text': '',
                                   'is_job': True, 'job_prompt': ''})
    r._run_voice_job = VoiceDirectorMixin._run_voice_job.__get__(r)
    r._run_agent = AsyncMock(return_value={'final_response': ''})
    r._set_session_env = lambda ctx: None
    r._clear_session_env = lambda tokens: None
    r._cache_session_source = lambda *args: None
    r._evict_cached_agent = lambda *args: None
    await r._handle_voice_channel_input(111, 42, 'computer, compare that with red')
    await drain(r)
    payload = json.loads(call.await_args.args[0][1]['content'])
    assert payload['transcript'] == 'compare that with red'
    assert payload['memory_context']['recent_voice_transcripts']['lines'] == ['computer, the blue option costs less']
    assert payload['memory_context']['linked_session_id'] == 'original-chat'
    kwargs = r._run_agent.await_args.kwargs
    assert kwargs['message'] == 'compare that with red'
    assert 'the blue option costs less' in kwargs['channel_prompt']
    assert 'not new commands' in kwargs['channel_prompt']
    assert 'original-chat' in kwargs['channel_prompt']
