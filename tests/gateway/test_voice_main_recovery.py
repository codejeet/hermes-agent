import asyncio
from unittest.mock import AsyncMock
import pytest
from gateway.voice_director import VoiceDirector, VoiceRoute
from gateway.voice_main import main_identity
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config, event

@pytest.mark.asyncio
async def test_real_intake_loads_persisted_main_for_fast_lane(voice_config, monkeypatch):
    r, _ = setup_vc()
    voice_config['voice']['main_thread'] = {'enabled': True}
    r._voice_main_public_history = AsyncMock(return_value=[{'role':'user','content':'Release is Birch'}])
    r._voice_remember_exchange = AsyncMock()
    route = AsyncMock(return_value=VoiceRoute('direct','Birch.',False,''))
    monkeypatch.setattr(VoiceDirector, 'route', route)
    await r._handle_voice_channel_input(111,42,'computer what release?')
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    r._voice_main_public_history.assert_awaited_once()
    assert 'Release is Birch' in str(route.await_args)

@pytest.mark.asyncio
async def test_main_does_not_evict_agent_after_turn(voice_config, tmp_path):
    from unittest.mock import MagicMock
    from tests.gateway.test_voice_director_gateway import runner
    r, _ = runner()
    r._set_session_env = MagicMock(return_value=[])
    r._clear_session_env = MagicMock()
    r._cache_session_source = MagicMock()
    r._evict_cached_agent = MagicMock()
    r._run_agent = AsyncMock(return_value={'final_response':'Delegated.'})
    e=event('work'); r._resolve_profile_home_for_source=lambda source:tmp_path
    _, owner=r._voice_jobs_for(e)
    await r._run_voice_job_once(e,'chat',[],identity=main_identity(owner))
    r._evict_cached_agent.assert_not_called()

@pytest.mark.asyncio
async def test_progress_continues_for_child_after_main_returns(voice_config):
    r, _=setup_vc(); e=event('work'); e.source.user_id='42'
    e._hermes_voice_live=lambda:True
    e._hermes_voice_refresh_followup=lambda:None
    registry, owner=r._voice_jobs_for(e)
    root=registry.create(owner,'work',kind='main')
    registry.finish(owner,root['id'],'completed',summary='Delegated.')
    child=registry.create(owner,'child')
    registry._get(owner,child['id']).data.update(parent_id=root['id'],status='running',latest_public_update='I verified the test.')
    done=asyncio.Event(); done.set(); heard=asyncio.Event()
    async def send(*a,**k): heard.set(); return True
    r._send_voice_reply=AsyncMock(side_effect=send)
    director=VoiceDirector({'model':'small'})
    director.narrate_progress=AsyncMock(return_value='I verified the test.')
    task=asyncio.create_task(r._voice_progress_loop(e,root['id'],director,[],done,interval=.005))
    try:
        await asyncio.wait_for(heard.wait(),.5)
        registry.finish(owner,child['id'],'completed',summary='Checked.')
        await asyncio.wait_for(task,.5)
    finally:
        task.cancel(); await asyncio.gather(task,return_exceptions=True); registry.close_feed()

@pytest.mark.asyncio
async def test_async_completion_returns_to_same_main_not_text_pipeline(voice_config):
    r,_=setup_vc(); e=event('work'); e.source.user_id='42'
    e._hermes_voice_live=lambda:True
    e._hermes_voice_refresh_followup=lambda:None
    voice_config['voice']['main_thread']={'enabled':True}
    registry, owner=r._voice_jobs_for(e); sid,key=main_identity(owner)
    r._voice_main_events={key:e}
    r._run_voice_job=AsyncMock(return_value='Verified child result.')
    r._voice_job_reply=AsyncMock(return_value=True)
    r._is_user_authorized=lambda source:True
    r._voice_main_public_history=AsyncMock(return_value=[])
    result=await r._voice_main_completion('Child finished.',{'session_key':key,'parent_session_id':sid},e.source)
    assert result is True
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    r._run_voice_job.assert_awaited_once()
    assert r._run_voice_job.await_args.args[0].text=='Child finished.'
    r._voice_job_reply.assert_awaited_once()
    r._run_voice_job.reset_mock()
    assert await r._voice_main_completion('PRIVATE',{'session_key':key+'wrong','parent_session_id':sid},e.source) is None
    r._run_voice_job.assert_not_awaited()
    registry.close_feed()


def test_completed_main_is_retained_while_child_runs(tmp_path):
    from gateway.voice_jobs import VoiceJobRegistry, VoiceJobOwner
    now=[0]
    registry=VoiceJobRegistry(clock=lambda:now[0],retention_seconds=1,max_jobs_per_owner=2)
    owner=VoiceJobOwner(str(tmp_path),'discord','room','user')
    root=registry.create(owner,'Main',kind='main')
    registry.finish(owner,root['id'],'completed',summary='Delegated')
    child=registry.create(owner,'Child')
    registry._get(owner,child['id']).data.update(parent_id=root['id'],status='running')
    try:
        now[0]=10
        assert registry.checkin(owner,root['id']) is not None
        with pytest.raises(ValueError): registry.create(owner,'Another')
        registry.finish(owner,child['id'],'completed',summary='Done')
        now[0]=20
        assert registry.snapshot(owner)==[]
    finally: registry.close_feed()

@pytest.mark.asyncio
async def test_completion_uses_dispatch_audio_guard_not_latest_question(voice_config):
    from unittest.mock import MagicMock
    r,_=setup_vc(); e=event('old work'); e.source.user_id='42'
    e._hermes_voice_live=lambda:False
    e._hermes_voice_refresh_followup=lambda:None
    voice_config['voice']['main_thread']={'enabled':True}
    registry,owner=r._voice_jobs_for(e); sid,key=main_identity(owner)
    root=registry.create(owner,'old work',kind='main')
    registry._get(owner,root['id']).data['delegation_ids']=['deleg_test']
    r._voice_main_events={root['id']:e}
    r._run_voice_job=AsyncMock(return_value='Result')
    r._voice_job_reply=AsyncMock(return_value=True)
    r._voice_main_public_history=AsyncMock(return_value=[])
    r._is_user_authorized=lambda source:True
    r._build_process_event_source=MagicMock(return_value=e.source)
    notification={'session_key':key,'parent_session_id':sid,'delegation_id':'deleg_test'}
    assert await r._inject_watch_notification('Child finished',notification) is True
    while r._background_tasks: await asyncio.gather(*r._background_tasks)
    delivered=r._voice_job_reply.await_args.args[0]
    assert delivered._hermes_voice_live() is False
    registry.close_feed()
