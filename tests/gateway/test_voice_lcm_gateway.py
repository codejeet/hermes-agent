import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.voice_director import VoiceDirector, VoiceRoute
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config
from tests.gateway.test_voice_context import home


@pytest.mark.asyncio
async def test_router_receives_history_brief_separately_from_short_window(monkeypatch):
    call = AsyncMock(return_value=json.dumps({'response_mode':'direct', 'ack_text':'The old agreement is remembered.', 'is_job':False, 'job_prompt':'', 'job_id':''}))
    monkeypatch.setattr(VoiceDirector, '_call', call)
    d = VoiceDirector({'model':'fast-test'})
    ctx = {'text':'Older summary: launch is October 20. [node 44]', 'linked_session_id':'linked-chat', 'status':'ready'}
    route = await d.route('what was our launch date?', [{'role':'user','content':'hello'}], context=ctx)
    assert route.response_mode == 'direct'
    payload = json.loads(call.call_args.args[0][1]['content'])
    assert payload['memory_context'] == ctx
    assert payload['recent_conversation'] == [{'role':'user','content':'hello'}]


@pytest.mark.asyncio
async def test_live_owner_gets_scoped_context_before_routing(voice_config, monkeypatch):
    r, a = setup_vc()
    r._voice_director_context = AsyncMock(return_value={'text':'Earlier agreement', 'linked_session_id':'host-linked', 'status':'ready'})
    router = AsyncMock(return_value=VoiceRoute('direct','Okay',False,''))
    monkeypatch.setattr(VoiceDirector,'route',router)
    await r._handle_voice_channel_input(111,42,'computer what did we agree?')
    r._voice_director_context.assert_awaited_once()
    assert router.call_args.kwargs['context']['linked_session_id']=='host-linked'
    await __import__('asyncio').gather(*r._background_tasks)


@pytest.mark.asyncio
async def test_astra_job_receives_linked_context_and_deeper_recall_scope(voice_config):
    from tests.gateway.test_voice_director_gateway import event
    from gateway.voice_director import VoiceDirectorMixin
    r, a = setup_vc()
    r._run_agent = AsyncMock(return_value={'final_response':'Done'})
    r._set_session_env = lambda ctx: None
    r._clear_session_env = lambda tokens: None
    r._cache_session_source = lambda *args: None
    r._evict_cached_agent = lambda *args: None
    e = event('remember the launch')
    e._hermes_voice_context = {'text':'launch is October 20', 'linked_session_id':'linked-original', 'status':'ready'}
    await VoiceDirectorMixin._run_voice_job(r,e,'owner',[])
    prompt=r._run_agent.call_args.kwargs['channel_prompt']
    assert 'launch is October 20' in prompt
    assert 'linked-original' in prompt
    assert 'lcm_grep' in prompt
    assert r._run_agent.call_args.kwargs['session_id'] != 'linked-original'


@pytest.mark.asyncio
async def test_gateway_reads_real_sqlite_summary_from_linked_profile(voice_config, monkeypatch, home):
    r, a = setup_vc()
    r.session_store = SimpleNamespace()
    r._lookup_session_id_under_store_lock = lambda *args: 'linked'
    r._resolve_profile_home_for_source = lambda source: home
    router = AsyncMock(return_value=VoiceRoute('direct', 'November 9.', False, ''))
    monkeypatch.setattr(VoiceDirector, 'route', router)
    await r._handle_voice_channel_input(111, 42, 'computer what was the launch date?')
    context = router.call_args.kwargs['context']
    assert context['linked_session_id'] == 'linked'
    assert context['status'] == 'ready'
    assert 'November 9' in context['text']
    assert 'PRIVATE' not in context['text']
    await __import__('asyncio').gather(*r._background_tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize('question', [
    'Do you have memory, LCM and Honcho in this main thread?',
    'Can you access Honcho?',
    'Do you have access to memory?',
    'Is your memory available?',
])
@pytest.mark.parametrize('busy', [False, True])
async def test_memory_capability_question_routes_to_executor_without_model(monkeypatch, question, busy):
    call = AsyncMock(return_value=None)  # An unavailable router cannot block the check.
    monkeypatch.setattr(VoiceDirector, '_call', call)
    route = await VoiceDirector({'model': 'fast-test'}).route(
        question, [], busy=busy, context={'text': '', 'status': 'unavailable'})
    assert route is not None
    assert route.response_mode == 'work'
    assert route.is_job is True
    assert route.job_prompt == ''  # Original request remains authoritative.
    assert route.ack_text == "I'll check."
    call.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('text', [
    'Thanks for the memory!',
    'What is Honcho?',
    'Do you have memories of our launch?',
    'Can you access memory and delete everything?',
    'Say "do you have memory?"',
    "Do you have memory? Don't check it yet.",
])
async def test_memory_mentions_still_use_normal_router(monkeypatch, text):
    call = AsyncMock(return_value=json.dumps({
        'response_mode': 'direct', 'ack_text': 'Okay.', 'is_job': False,
        'job_prompt': '', 'job_id': '',
    }))
    monkeypatch.setattr(VoiceDirector, '_call', call)
    route = await VoiceDirector({'model': 'fast-test'}).route(text, [])
    assert route is not None
    assert route.response_mode == 'direct'
    call.assert_awaited_once()


@pytest.mark.asyncio
async def test_router_prompt_distinguishes_brief_from_memory_capability(monkeypatch):
    call = AsyncMock(return_value=None)
    monkeypatch.setattr(VoiceDirector, '_call', call)
    await VoiceDirector({'model': 'fast-test'}).route('What did we decide last month?', [])
    messages = call.call_args.args[0]
    prompt = messages[0]['content']
    assert 'brief status, not service status' in prompt
    assert 'no tools' in prompt
    assert 'Never claim memory, LCM or Honcho is unavailable' in prompt
    assert 'Use work for memory/tool capability checks' in prompt
    assert 'missing recall' in prompt


@pytest.mark.asyncio
async def test_context_preserves_fallback_reason_as_brief_status(voice_config, tmp_path):
    from tests.gateway.test_voice_director_gateway import event
    from gateway.voice_context import build_voice_context

    r, _ = setup_vc()
    r.session_store = SimpleNamespace()
    r._lookup_session_id_under_store_lock = lambda *args: 'linked'
    r._resolve_profile_home_for_source = lambda source: tmp_path
    expected = build_voice_context(profile_home=tmp_path, linked_session_id='linked')
    context = await r._voice_director_context(event(), 'owner', [], 'hello')
    assert context is not None
    assert context['fallback_reason'] == expected.fallback_reason
    assert context['fallback_reason'] is not None
    assert context['status_kind'] == 'brief'
    assert context['status'] == expected.status
    assert context['linked_session_id'] == 'linked'
    assert context['text'] == ''


@pytest.mark.asyncio
async def test_guest_does_not_read_owner_brief(voice_config):
    from tests.gateway.test_voice_director_gateway import event

    r, _ = setup_vc()
    e = event('Do you have memory?')
    e._hermes_voice_room_guest = True
    r.session_store = SimpleNamespace()
    lookup = Mock(return_value='owner-private-session')
    r._lookup_session_id_under_store_lock = lookup
    assert await r._voice_director_context(e, 'owner', [], e.text) is None
    lookup.assert_not_called()


@pytest.mark.asyncio
async def test_memory_capability_handoff_keeps_verified_source(voice_config, monkeypatch):
    r, _ = setup_vc()
    call = AsyncMock(return_value=None)
    monkeypatch.setattr(VoiceDirector, '_call', call)
    r._voice_director_context = AsyncMock(return_value=None)
    monkeypatch.setattr(VoiceDirector, 'summarize', AsyncMock(return_value='Done'))
    question = 'Do you have memory, LCM and Honcho in this main thread?'
    await r._handle_voice_channel_input(111, 42, 'computer ' + question)
    await asyncio.gather(*r._background_tasks)
    r._run_voice_job.assert_awaited_once()
    forwarded = r._run_voice_job.call_args.args[0]
    assert forwarded.text == question.rstrip('?')  # Existing admission normalization.
    call.assert_not_awaited()
    assert forwarded.source.user_id == '42'
    assert forwarded.source.chat_id == '123'
    assert forwarded.source.platform.value == 'discord'
