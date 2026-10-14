"""Control-plane questions remain answerable when every model is unavailable."""
import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from gateway.voice_director import VoiceDirector, VoiceRoute
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config

EXACT = "You're using, uh, a sub-agent to do this, right? Not the live voice thread?"

@pytest.mark.parametrize('question', [EXACT, 'Are you using a background worker?',
    'Is this running in a separate thread?', 'Are you doing this in the live voice thread?',
    'Is the task running in the background?'])
def test_execution_questions_use_current_state_without_inventing_nested_delegation(question):
    from gateway.voice_checkins import local_job_checkin
    answer = local_job_checkin(question, [{'status':'running'}])
    assert 'separate background' in answer
    assert 'not in the live voice' in answer
    assert 'delegated another' not in answer

@pytest.mark.parametrize('question', ['Any updates?', "What's the status?", 'Are you still working on it?',
    'What are you working on?', "How's it going?"])
def test_generic_status_uses_public_evidence(question):
    from gateway.voice_checkins import local_job_checkin
    answer = local_job_checkin(question, [{'status':'running', 'finding':'The duplicate context is isolated.'}])
    assert 'duplicate context' in answer

@pytest.mark.parametrize('question', ['Use a sub-agent to do this.', 'Can you start another background worker?',
    'Are you using a sub-agent? Also delete the deployment.', 'Did you ask the background worker to change the budget?',
    'What is the status of my Miami campaign?', 'Please say "are you using a sub-agent?"',
    'Are you using a sub-agent to delete files?', 'Have you delegated another child inside that worker?'])
def test_commands_mixed_requests_and_specific_targets_stay_with_router(question):
    from gateway.voice_checkins import local_job_checkin
    assert local_job_checkin(question, [{'status':'running'}]) is None


def test_empty_queued_completed_failed_and_multiple_are_not_claimed_running():
    from gateway.voice_checkins import local_job_checkin as check
    assert 'no active' in check(EXACT, [])
    assert 'queued' in check(EXACT, [{'status':'queued'}])
    assert 'not started' in check(EXACT, [{'status':'queued'}])
    assert 'no active' in check(EXACT, [{'status':'completed'}])
    assert 'failed' in check('Status?', [{'status':'failed', 'result_summary':'Build failed.'}])
    assert 'completed' in check('Status?', [{'status':'completed','result_summary':'Tests passed.'}])
    assert '2' in check('Status?', [{'status':'running'},{'status':'queued'}])


@pytest.mark.asyncio
@pytest.mark.parametrize('running', [False, True])
async def test_exact_question_during_blocked_worker_skips_both_models_and_context(voice_config, monkeypatch, running):
    import threading
    from types import SimpleNamespace
    r, a = setup_vc()
    entered, release, spoken = asyncio.Event(), threading.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()
    captured = {}
    async def work(event, *args):
        captured['event'] = event
        if running:
            registry, owner = r._voice_jobs_for(event)
            key = 'fixture:independent-voice-worker'
            assert registry.attach_key(owner, event._hermes_voice_job_id, key)
            def conversation(*args, **kwargs):
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(3)
                return {'final_response': ''}
            agent = SimpleNamespace(session_id='voice_fixture', run_conversation=conversation)
            await asyncio.to_thread(registry.run_conversation, owner, key, agent, event.text)
        else:
            entered.set()
            await asyncio.to_thread(release.wait, 3)
        return ''
    r._run_voice_job = AsyncMock(side_effect=work)
    monkeypatch.setattr(VoiceDirector, 'route', AsyncMock(return_value=VoiceRoute('work','',True,'')))
    await r._handle_voice_channel_input(111, 42, 'computer fix duplicate transcript context')
    await entered.wait()
    event = captured['event']
    registry, owner = r._voice_jobs_for(event)
    # Actual worker hook marks jobs running; the blocked test worker is queued.
    registry.update_summary(owner, event._hermes_voice_job_id, current_action='Waiting for worker.')
    blocked = AsyncMock(side_effect=AssertionError('check-in must not call external router'))
    monkeypatch.setattr(VoiceDirector, 'route', blocked)
    recovery = AsyncMock(side_effect=AssertionError('check-in must not call recovery model'))
    monkeypatch.setattr(VoiceDirector, 'recover_busy', recovery)
    context = AsyncMock(side_effect=AssertionError('local status must not wait on LCM'))
    r._voice_director_context = context
    replies = []
    async def speech(e, text):
        replies.append(text)
        spoken.set()
        return True
    r._send_voice_reply = AsyncMock(side_effect=speech)
    try:
        await asyncio.wait_for(r._handle_voice_channel_input(111, 42, EXACT), .5)
        await asyncio.wait_for(spoken.wait(), .5)
        assert not release.is_set()
        assert r._run_voice_job.await_count == 1
        assert len(registry.snapshot(owner)) == 1
        assert ('running in a separate background' if running else 'queued') in replies[-1]
        if running:
            assert registry.checkin(owner, event._hermes_voice_job_id)['session_id'] == 'voice_fixture'
        assert not any(e['kind'].startswith('steer') for e in registry.checkin(owner,event._hermes_voice_job_id)['events'])
        blocked.assert_not_awaited()
        recovery.assert_not_awaited()
        context.assert_not_awaited()
    finally:
        release.set()
        while r._background_tasks:
            await asyncio.gather(*tuple(r._background_tasks))


@pytest.mark.asyncio
async def test_local_checkin_uses_exact_owner_not_other_users_jobs(voice_config, monkeypatch):
    r, a = setup_vc()
    from gateway.config import Platform
    from gateway.session import SessionSource
    source = SessionSource(platform=Platform.DISCORD,chat_id=str(a._voice_text_channels[111]),user_id='42',chat_type='channel')
    from gateway.voice_jobs import VoiceJobOwner, VoiceJobRegistry
    registry = r._voice_job_registry = VoiceJobRegistry()
    owner = VoiceJobOwner.from_source(source,profile=str(r._resolve_profile_home_for_source(source)))
    other = replace(owner, user_id='999')
    j = registry.create(other, 'PRIVATE other user job')
    registry.update_summary(other,j['id'],finding='PRIVATE finding')
    route = AsyncMock(side_effect=AssertionError('no provider needed'))
    monkeypatch.setattr(VoiceDirector,'route',route)
    await r._handle_voice_channel_input(111,42,'computer '+EXACT)
    while r._background_tasks:
        await asyncio.gather(*tuple(r._background_tasks))
    speech = r._send_voice_reply.await_args.args[1]
    assert 'no active' in speech and 'PRIVATE' not in speech
    r._run_voice_job.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['stop', 'mute', 'authorization', 'receiver'])
async def test_local_reply_obeys_controls_and_revocation_during_text_send(voice_config, monkeypatch, change):
    from tests.gateway.test_voice_solo_admission import solo_room
    r, a, _, _ = solo_room()
    a._voice_clients[111].stop = lambda: None
    entered, release = asyncio.Event(), asyncio.Event()
    async def send(**kwargs):
        entered.set()
        await release.wait()
    a._send_with_retry = AsyncMock(side_effect=send)
    monkeypatch.setattr(VoiceDirector, 'route', AsyncMock(side_effect=AssertionError('no model')))
    await r._handle_voice_channel_input(111, 42, 'computer ' + EXACT)
    await asyncio.wait_for(entered.wait(), 1)
    try:
        if change in {'stop', 'mute'}:
            await r._handle_voice_channel_input(111, 42, change)
        elif change == 'authorization':
            r._is_user_authorized = lambda source: False
        else:
            a._voice_receivers[111] = object()
    finally:
        release.set()
        while r._background_tasks:
            await asyncio.gather(*tuple(r._background_tasks))
    r._send_voice_reply.assert_not_awaited()
    r._run_voice_job.assert_not_awaited()
