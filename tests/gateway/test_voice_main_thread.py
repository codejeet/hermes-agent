"""Astra owns one durable writer; the speech lane never waits for it."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from gateway.voice_jobs import VoiceJobOwner, VoiceJobRegistry
from gateway.voice_director import VoiceDirectorMixin, VoiceDirector
from tests.gateway.test_voice_director_gateway import voice_config, event, runner


def test_main_identity_is_stable_and_exact_owner_scoped(tmp_path):
    from gateway.voice_main import main_identity
    owner = VoiceJobOwner(str(tmp_path), 'discord', 'room', 'user')
    assert main_identity(owner) == main_identity(owner)
    for field in owner.__dataclass_fields__:
        assert main_identity(replace(owner, **{field: getattr(owner, field) + 'x'})) != main_identity(owner)


@pytest.mark.asyncio
async def test_astra_main_reuses_session_and_serializes_writer(voice_config, tmp_path):
    from gateway.voice_main import main_identity
    r, _ = runner()
    r.config.multiplex_profiles = False
    r._resolve_profile_home_for_source = lambda source: tmp_path
    r._is_user_authorized = lambda source: True
    r._set_session_env = MagicMock(return_value=[])
    r._clear_session_env = MagicMock()
    r._cache_session_source = MagicMock()
    r._evict_cached_agent = MagicMock()
    r.session_store = MagicMock()
    r.session_store._compression_tip_for_session_id.side_effect = lambda sid: sid
    persisted = []
    r._async_session_store = SimpleNamespace(_store=r.session_store, load_transcript=AsyncMock(side_effect=lambda sid: list(persisted)))
    started, release = asyncio.Event(), asyncio.Event()
    calls = []
    async def run(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            started.set()
            await release.wait()
        persisted.extend([{'role':'user','content':kwargs['message']}, {'role':'assistant','content':'Verified first result'}])
        return {'final_response':'Verified first result', 'messages':list(persisted), 'session_id':kwargs['session_id']}
    r._run_agent = run
    voice_config['voice']['main_thread'] = {'enabled': True}
    one, two = event('First request'), event('Next request')
    a = asyncio.create_task(r._run_voice_job(one, 'chat', []))
    done, _ = await asyncio.wait([a, asyncio.create_task(started.wait())], timeout=2,
                                 return_when=asyncio.FIRST_COMPLETED)
    if a in done:
        await a
    assert started.is_set()
    b = asyncio.create_task(r._run_voice_job(two, 'chat', []))
    await asyncio.sleep(.01)
    assert len(calls) == 1
    release.set()
    await asyncio.gather(a,b)
    assert calls[0]['session_id'] == calls[1]['session_id']
    assert 'Verified first result' in str(calls[1]['history'])
    assert calls[1]['source'] is two.source
    assert 'main conversation' in calls[0]['channel_prompt']
    assert 'delegate_task' in calls[0]['channel_prompt']


def test_descendant_callbacks_are_exact_parent_scoped_and_public(tmp_path):
    from gateway.voice_jobs import run_observed_voice_child
    owner = VoiceJobOwner(str(tmp_path), 'discord', 'room', 'user')
    registry = VoiceJobRegistry()
    root = registry.create(owner, 'Public main request')
    registry.attach_key(owner, root['id'], 'main-key')
    class Child:
        session_id = 'child'
        _parent_session_id = 'main'
        def run_conversation(self, **kwargs):
            self.interim_assistant_callback('I verified the new routing path.')
            self.tool_complete_callback('call', 'terminal', {}, {'output':'PRIVATE RAW', 'exit_code':0})
            return {'final_response':'Child checked.'}
    class Main:
        session_id = 'main'
        def run_conversation(self, *args, **kwargs):
            self.interim_assistant_callback('I am checking the integration.')
            run_observed_voice_child(self, Child(), user_message='PRIVATE HANDOFF', task_id='child')
            return {'final_response':'Main checked.'}
    try:
        registry.run_conversation(owner, 'main-key', Main(), 'request')
        records = registry.snapshot(owner)
        child = next(r for r in records if r.get('session_id') == 'child')
        assert child['parent_id'] == root['id']
        assert child['session_parent_id'] == 'main'
        assert child['status'] == 'completed'
        assert 'verified the new routing' in str(child)
        assert 'PRIVATE' not in str(records)
        assert registry.snapshot(replace(owner,user_id='stranger')) == []
    finally:
        registry.close_feed()


@pytest.mark.asyncio
async def test_active_narrator_receives_main_and_child_public_evidence_only():
    director = VoiceDirector({'model':'small', 'reasoning_effort':'medium'})
    director._call = AsyncMock(return_value='{"spoken_text":"I verified routing; I am checking the integration."}')
    result = await director.narrate_progress([
        {'id':'main','kind':'main','status':'running','latest_public_update':'I am checking integration.', 'reasoning_content':'PRIVATE'},
        {'id':'child','parent_id':'main','status':'running','latest_public_update':'I verified routing.', 'raw_output':'SECRET'},
    ], history=[])
    assert result.startswith('I verified')
    request = str(director._call.await_args)
    assert 'PRIVATE' not in request and 'SECRET' not in request
    assert 'I verified routing.' in request and 'I am checking integration.' in request
    assert 'parent_id' in request


@pytest.mark.asyncio
async def test_quick_exchange_persists_in_main_without_spawning_astra(voice_config, tmp_path):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from hermes_state import SessionDB
    from gateway.voice_main import main_identity
    r, _ = runner()
    r._resolve_profile_home_for_source = lambda source: tmp_path
    r._is_user_authorized = lambda source: True
    db = SessionDB(tmp_path / 'state.db')
    r.session_store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    r.session_store._db = db
    r._run_agent = AsyncMock()
    e = event('Remember the release is named Birch')
    voice_config['voice']['main_thread'] = {'enabled': True}
    try:
        await r._voice_remember_exchange(e, 'I will keep Birch in mind.')
        registry, owner = r._voice_jobs_for(e)
        sid, _ = main_identity(owner)
        rows = db.get_messages_as_conversation(sid)
        assert [m['content'] for m in rows] == [e.text, 'I will keep Birch in mind.']
        r._run_agent.assert_not_awaited()
        # A fresh runner has the same persisted conversation identity.
        other, _ = runner()
        other._resolve_profile_home_for_source = lambda source: tmp_path
        assert main_identity(other._voice_jobs_for(e)[1])[0] == sid
        row = db.get_session(sid)
        assert row['user_id'] == e.source.user_id
        assert row['chat_id'] == e.source.chat_id
    finally:
        db.close()


@pytest.mark.asyncio
async def test_medium_reaches_provider_including_busy_recovery(monkeypatch):
    from types import SimpleNamespace
    call = MagicMock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"independent":true}'))]))
    monkeypatch.setattr('agent.auxiliary_client.call_llm', call)
    director = VoiceDirector({'model':'gpt-6-luna','provider':'openai-codex','reasoning_effort':'medium'})
    await director._call([{'role':'user','content':'test'}], recovery=True)
    assert call.call_args.kwargs['model'] == 'gpt-6-luna'
    assert call.call_args.kwargs['reasoning_config']['effort'] == 'medium'


@pytest.mark.asyncio
async def test_direct_dispatch_schedules_durable_exchange(voice_config, monkeypatch):
    from tests.gateway.test_continuous_voice import setup_vc
    from gateway.voice_director import VoiceRoute
    r, a = setup_vc()
    voice_config['voice']['main_thread'] = {'enabled': True}
    r._voice_remember_exchange = AsyncMock()
    r._voice_main_public_history = AsyncMock(return_value=[])
    monkeypatch.setattr(VoiceDirector, 'route', AsyncMock(return_value=VoiceRoute('direct','Hello.',False,'')))
    await r._handle_voice_channel_input(111,42,'computer hello')
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    r._voice_remember_exchange.assert_awaited_once()
    assert r._voice_remember_exchange.await_args.args[1] == 'Hello.'
    r._run_voice_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_fast_lane_recovers_main_public_history_after_restart(voice_config, tmp_path):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from hermes_state import SessionDB
    from gateway.voice_main import main_identity
    r, _ = runner()
    r._resolve_profile_home_for_source = lambda source: tmp_path
    r._is_user_authorized = lambda source: True
    db=SessionDB(tmp_path/'state.db')
    r.session_store=SessionStore(tmp_path/'sessions',GatewayConfig()); r.session_store._db=db
    voice_config['voice']['main_thread']={'enabled':True}
    e=event('hello'); _, owner=r._voice_jobs_for(e)
    sid, _=main_identity(owner)
    db.create_session(sid,source='discord')
    db.append_messages_batch(sid,[{'role':'user','content':'The release is Birch'},
                                 {'role':'assistant','content':'Birch is noted.','reasoning':'PRIVATE'}])
    try:
        rows=await r._voice_main_public_history(e)
        assert 'Birch' in str(rows) and 'PRIVATE' not in str(rows)
        e.source.user_id='someone-else'
        assert await r._voice_main_public_history(e)==[]
    finally: db.close()


def test_local_checkin_identifies_main_and_actual_children():
    from gateway.voice_checkins import local_job_checkin
    reply=local_job_checkin('Are you using a background worker?',[
        {'id':'main','kind':'main','status':'running'},
        {'id':'child','kind':'delegated_worker','parent_id':'main','status':'running'}])
    assert 'main conversation' in reply
    assert 'delegated' in reply
    assert 'not in the live voice conversation' not in reply
