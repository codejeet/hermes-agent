"""A busy timeout may recover a complete independent request, never fail open."""
import asyncio
import json
import threading
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from gateway.voice_director import VoiceDirector, VoiceRoute
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config

REQUEST = "Can we update the voice mode so that if I'm the only one in the call, I don't have to use the activation word?"
KANBAN = "What's the Kanban looking like?"
JOBS = [{'id': 'kanban', 'request': KANBAN, 'status': 'running'}]


async def drain(r):
    while r._background_tasks:
        await asyncio.gather(*tuple(r._background_tasks))


@pytest.mark.asyncio
@pytest.mark.parametrize('solo', [False, True])
async def test_busy_timeout_recovers_exact_request_without_waiting_for_kanban(voice_config, monkeypatch, solo):
    if solo:
        from tests.gateway.test_voice_solo_admission import solo_room
        r, _, _, _ = solo_room()
    else:
        r, _ = setup_vc()
    release, first_started, second_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    accepted = []
    async def work(event, *args):
        accepted.append(event)
        if len(accepted) == 1:
            first_started.set()
            await release.wait()
        else:
            second_started.set()
        return ''
    r._run_voice_job = AsyncMock(side_effect=work)
    monkeypatch.setattr(VoiceDirector, 'route', AsyncMock(side_effect=[VoiceRoute('work', '', True, ''), None]))
    recovery = AsyncMock(return_value='{"independent":true}')
    monkeypatch.setattr(VoiceDirector, '_call', recovery)
    try:
        await r._handle_voice_channel_input(111, 42, KANBAN if solo else 'computer ' + KANBAN)
        await asyncio.wait_for(first_started.wait(), .5)
        await r._handle_voice_channel_input(111, 42, REQUEST)
        await asyncio.wait_for(second_started.wait(), .5)
        assert not release.is_set()
        assert accepted[1].text == REQUEST
        assert accepted[1]._hermes_voice_route.response_mode == 'work'
        assert accepted[0]._hermes_voice_job_id != accepted[1]._hermes_voice_job_id
        registry, owner = r._voice_jobs_for(accepted[0])
        assert not any(e['kind'].startswith('steer') for e in registry.checkin(owner, accepted[0]._hermes_voice_job_id)['events'])
        payload = json.loads(recovery.await_args.args[0][-1]['content'])
        assert payload['transcript'] == REQUEST
        assert payload['active_requests'][0]['request'] == accepted[0].text
    finally:
        release.set()
        await drain(r)


@pytest.mark.asyncio
@pytest.mark.parametrize('raw', [None, '{}', '{"independent":"true"}', '{"independent":false}', '{"independent":true,"extra":1}'])
async def test_recovery_failure_or_uncertainty_never_starts_work(raw):
    director = VoiceDirector({})
    director._call = AsyncMock(return_value=raw)
    assert await director.recover_busy(REQUEST, JOBS) is None


@pytest.mark.asyncio
@pytest.mark.parametrize('fragment', ['Happy.\nComputer.', 'those other options', 'after that', 'yes', ''])
async def test_short_fragments_never_go_to_recovery_even_if_provider_would_approve(fragment):
    director = VoiceDirector({})
    director._call = AsyncMock(return_value='{"independent":true}')
    assert await director.recover_busy(fragment, JOBS) is None
    director._call.assert_not_awaited()


@pytest.mark.asyncio
async def test_recovery_preserves_configured_effort_and_bounded_deadline(monkeypatch):
    calls = []
    def call(**kwargs):
        calls.append(kwargs)
        return NS(choices=[NS(message=NS(content='{"independent":true}'))])
    monkeypatch.setattr('agent.auxiliary_client.call_llm', call)
    director = VoiceDirector({'model': 'fast-test', 'ack_timeout_ms': 12000, 'reasoning_effort': 'medium'})
    route = await director.recover_busy(REQUEST, JOBS)
    assert route and route.response_mode == 'work'
    assert calls[0]['timeout'] <= 3
    assert calls[0]['reasoning_config']['effort'] == 'medium'
    assert calls[0]['max_tokens'] <= 80
    assert 'dependent' in calls[0]['messages'][0]['content'].lower()
    assert director.config['reasoning_effort'] == 'medium'


@pytest.mark.asyncio
async def test_recovery_timeout_is_real_and_does_not_accept_late_result(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    def blocked(**kwargs):
        entered.set()
        release.wait(2)
        return NS(choices=[NS(message=NS(content='{"independent":true}'))])
    monkeypatch.setattr('agent.auxiliary_client.call_llm', blocked)
    try:
        director = VoiceDirector({'model': 'fast-test', 'ack_timeout_ms': 20})
        assert await asyncio.wait_for(director.recover_busy(REQUEST, JOBS), .5) is None
        assert entered.is_set()
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize('invalidate', ['stop', 'mute', 'receiver', 'authorization'])
async def test_recovery_rechecks_admission_before_dispatch(voice_config, monkeypatch, invalidate):
    r, a = setup_vc()
    a._voice_receivers = {111: object()}
    release, entered, recover = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def work(*args):
        await release.wait()
        return ''
    r._run_voice_job = AsyncMock(side_effect=work)
    monkeypatch.setattr(VoiceDirector, 'route', AsyncMock(side_effect=[VoiceRoute('work', '', True, ''), None]))
    async def classify(*args, **kwargs):
        entered.set()
        await recover.wait()
        return '{"independent":true}'
    monkeypatch.setattr(VoiceDirector, '_call', classify)
    await r._handle_voice_channel_input(111, 42, 'computer ' + KANBAN)
    await asyncio.sleep(0)
    pending = asyncio.create_task(r._handle_voice_channel_input(111, 42, REQUEST))
    try:
        await asyncio.wait_for(entered.wait(), .5)
        if invalidate in {'stop', 'mute'}:
            await r._handle_voice_channel_input(111, 42, invalidate)
        elif invalidate == 'receiver':
            a._voice_receivers[111] = object()
        else:
            r._is_user_authorized = lambda source: False
    finally:
        recover.set()
        release.set()
        await pending
        await drain(r)
    assert r._run_voice_job.await_count == 1
