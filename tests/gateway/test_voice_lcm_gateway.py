import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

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
