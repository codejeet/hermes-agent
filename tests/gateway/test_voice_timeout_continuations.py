"""Incident regressions: a timed-out qualifier must not spawn a second executor."""
import asyncio
from unittest.mock import AsyncMock

import pytest

from gateway.voice_director import VoiceRoute
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config


async def drain(r):
    while r._background_tasks:
        await asyncio.gather(*tuple(r._background_tasks))


@pytest.mark.asyncio
@pytest.mark.parametrize('fragment', ['From 2018?', "Make sure it's from 2018.", 'No, use yt-dlp.', 'With an S.'])
async def test_timeout_qualifier_steers_one_running_request(voice_config, monkeypatch, fragment):
    r, a = setup_vc()
    release = asyncio.Event()
    accepted = []
    async def work(event, *args):
        accepted.append(event)
        await release.wait()
        return ''
    r._run_voice_job = AsyncMock(side_effect=work)
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(side_effect=[VoiceRoute('work', '', True, ''), None]))
    try:
        await r._handle_voice_channel_input(111, 42, 'Computer, play Yung Bans')
        await asyncio.sleep(0)
        await r._handle_voice_channel_input(111, 42, fragment)
        await asyncio.sleep(0)
        registry, owner = r._voice_jobs_for(accepted[0])
        jobs = registry.snapshot(owner)
        assert len(jobs) == 1
        assert any(e['kind'] == 'steer_queued' for e in jobs[0]['events'])
    finally:
        release.set()
        await drain(r)
    assert r._run_voice_job.await_count == 1


@pytest.mark.asyncio
async def test_unclassified_busy_request_does_not_create_dependent_backlog(voice_config, monkeypatch):
    r, a = setup_vc()
    release = asyncio.Event()
    async def work(*args):
        await release.wait()
        return ''
    r._run_voice_job = AsyncMock(side_effect=work)
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(side_effect=[VoiceRoute('work', '', True, ''), None]))
    try:
        await r._handle_voice_channel_input(111, 42, 'Computer, play Yung Bans')
        await asyncio.sleep(0)
        await r._handle_voice_channel_input(111, 42, 'Compare those other options')
        await asyncio.sleep(0)
    finally:
        release.set()
        await drain(r)
    assert r._run_voice_job.await_count == 1
    assert any('try again' in call.args[1].lower() for call in r._send_voice_reply.await_args_list)


@pytest.mark.asyncio
async def test_timeout_social_reply_is_not_heavy_work(voice_config, monkeypatch):
    r, a = setup_vc()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(return_value=None))
    await r._handle_voice_channel_input(111, 42, 'Computer, perfect')
    await drain(r)
    r._run_voice_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_repeat_active_request_does_not_start_duplicate_executor(voice_config, monkeypatch):
    r, a = setup_vc()
    release = asyncio.Event()
    async def work(*args):
        await release.wait()
        return ''
    r._run_voice_job = AsyncMock(side_effect=work)
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(return_value=VoiceRoute('work', '', True, '')))
    try:
        for _ in range(2):
            await r._handle_voice_channel_input(111, 42, 'Computer, play Yung Bans')
            await asyncio.sleep(0)
    finally:
        release.set()
        await drain(r)
    assert r._run_voice_job.await_count == 1


@pytest.mark.asyncio
async def test_job_keeps_original_admission_time_across_dependency_wait(voice_config, monkeypatch):
    import gateway.voice_director as director
    r, a = setup_vc()
    release, first_started = asyncio.Event(), asyncio.Event()
    observations = []
    async def work(event, *args):
        observations.append((event._hermes_voice_requested_at, director.current_voice_request_time()))
        if len(observations) == 1:
            first_started.set()
            await release.wait()
        # Real tool-thread context handoff, not a process-global substitute.
        assert await asyncio.to_thread(director.current_voice_request_time) == event._hermes_voice_requested_at
        return ''
    r._run_voice_job = work
    monkeypatch.setattr(director.VoiceDirector, 'route', AsyncMock(side_effect=[
        VoiceRoute('work', '', True, ''), VoiceRoute('queue', '', True, '')]))
    await r._handle_voice_channel_input(111, 42, 'Computer, first task')
    await first_started.wait()
    await r._handle_voice_channel_input(111, 42, 'Computer, after that second task')
    assert len(observations) == 1
    release.set()
    await drain(r)
    assert len(observations) == 2
    assert all(admitted == inherited for admitted, inherited in observations)
    assert director.current_voice_request_time() is None
