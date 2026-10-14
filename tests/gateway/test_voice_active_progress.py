import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock
import pytest
from gateway.voice_director import VoiceDirector
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config, event


@pytest.mark.asyncio
async def test_progress_speaks_main_and_child_without_waiting_for_work(voice_config, monkeypatch):
    r, adapter = setup_vc()
    e = event('Check integration')
    e.source.user_id = '42'
    e._hermes_voice_live = lambda: True
    e._hermes_voice_refresh_followup = lambda: None
    registry, owner = r._voice_jobs_for(e)
    root = registry.create(owner, e.text)
    child = registry.create(owner, 'Delegated work')
    for job, update in [(root,'I checked the main path.'),(child,'I verified child routing.')]:
        internal = registry._get(owner, job['id'])
        internal.data.update(status='running',latest_public_update=update)
    registry._get(owner,child['id']).data['parent_id'] = root['id']
    other = registry.create(replace(owner,user_id='other'), 'PRIVATE unrelated work')
    director = VoiceDirector({'model':'small'})
    director.narrate_progress = AsyncMock(return_value='I checked the main path and verified child routing.')
    done = asyncio.Event()
    heard = asyncio.Event()
    async def send(*args, **kwargs):
        heard.set()
        return True
    r._send_voice_reply = AsyncMock(side_effect=send)
    task = asyncio.create_task(r._voice_progress_loop(e, root['id'], director, [], done, interval=.005))
    try:
        await asyncio.wait_for(heard.wait(), 1)
        data = director.narrate_progress.await_args.args[0]
        assert {j['id'] for j in data} == {root['id'],child['id']}
        assert 'PRIVATE' not in str(data)
        assert registry.checkin(owner,root['id'])['status'] == 'running'
        await asyncio.sleep(.025)
        assert director.narrate_progress.await_count == 1 # unchanged evidence is quiet
    finally:
        registry.finish(owner, child['id'], 'completed', summary='Done')
        done.set()
        await asyncio.wait_for(task,1)
        registry.close_feed()


@pytest.mark.asyncio
@pytest.mark.parametrize('retire', ['stop', 'authorization', 'finished'])
async def test_progress_late_model_cannot_revive_speech(voice_config, retire):
    r, adapter = setup_vc()
    e = event('Check integration'); e.source.user_id = '42'
    live = [True]
    e._hermes_voice_live = lambda: live[0]
    e._hermes_voice_refresh_followup = lambda: None
    registry, owner = r._voice_jobs_for(e)
    root = registry.create(owner, e.text)
    registry._get(owner,root['id']).data.update(status='running', latest_public_update='I checked the path.')
    entered, release, done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def narrate(*args, **kw):
        entered.set(); await release.wait(); return 'Late progress'
    director = VoiceDirector({'model':'small'}); director.narrate_progress = narrate
    task = asyncio.create_task(r._voice_progress_loop(e,root['id'],director,[],done,interval=.005))
    try:
        await asyncio.wait_for(entered.wait(),1)
        if retire == 'stop': live[0] = False
        elif retire == 'authorization': r._is_user_authorized = lambda source: False
        else: registry.finish(owner,root['id'],'completed',summary='Done')
        release.set(); await asyncio.sleep(.03)
        r._send_voice_reply.assert_not_awaited()
        if retire != 'finished': assert registry.checkin(owner,root['id'])['status'] == 'running'
    finally:
        done.set(); release.set(); await asyncio.wait_for(task,1); registry.close_feed()


@pytest.mark.asyncio
async def test_real_dispatch_starts_progress_pump_while_astra_blocks(voice_config, monkeypatch):
    from gateway.voice_director import VoiceRoute
    r, a = setup_vc()
    voice_config['voice']['main_thread'] = {'enabled': True}
    voice_config['voice']['active_progress'] = {'enabled': True}
    entered, release, pumped = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def work(*args):
        entered.set(); await release.wait(); return 'Done'
    async def pump(*args, **kwargs):
        pumped.set()
    r._run_voice_job = work
    r._voice_progress_loop = pump
    r._voice_main_public_history = AsyncMock(return_value=[])
    monkeypatch.setattr(VoiceDirector, 'route', AsyncMock(return_value=VoiceRoute('work','On it.',True,'')))
    monkeypatch.setattr(VoiceDirector, 'summarize', AsyncMock(return_value='Done'))
    try:
        await r._handle_voice_channel_input(111,42,'computer check the integration')
        await asyncio.wait_for(entered.wait(),1)
        await asyncio.sleep(.02)
        assert pumped.is_set()
    finally:
        release.set()
        while r._background_tasks:
            await asyncio.gather(*r._background_tasks)
