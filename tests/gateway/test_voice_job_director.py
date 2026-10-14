import json
from unittest.mock import AsyncMock
import asyncio
from unittest.mock import MagicMock
import pytest
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config
from gateway.voice_director import VoiceRoute
from gateway.voice_jobs import VoiceJobRegistry, VoiceJobOwner
from gateway.voice_director import VoiceDirector, parse_route


@pytest.mark.asyncio
async def test_checkin_uses_current_evidence_and_never_starts_work(voice_config, monkeypatch):
    r, a = setup_vc()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize', AsyncMock(return_value='done'))
    registry = r._voice_job_registry = VoiceJobRegistry()
    from gateway.session import SessionSource
    from gateway.config import Platform
    source = SessionSource(platform=Platform.DISCORD, chat_id='555', user_id='42', chat_type='channel')
    # Source details must exactly match setup_vc's bound channel.
    source.chat_id = str(a._voice_text_channels[111])
    owner = VoiceJobOwner.from_source(source, profile=str(r._resolve_profile_home_for_source(source)))
    job = registry.create(owner, 'Research pricing')
    registry.update_summary(owner, job['id'], finding='Two verified options cost less.')
    route = AsyncMock(return_value=VoiceRoute('checkin', "I've found two cheaper options.", False, '', job['id']))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'computer what have you found?')
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    r._run_voice_job.assert_not_awaited()
    assert 'Two verified options' in str(route.await_args.kwargs['jobs'])
    assert any('cheaper' in c.args[1] for c in r._send_voice_reply.await_args_list)


@pytest.mark.asyncio
async def test_steering_goes_to_existing_work_not_new_job(voice_config, monkeypatch):
    r, a = setup_vc()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize', AsyncMock(return_value='done'))
    from gateway.session import SessionSource
    from gateway.config import Platform
    source = SessionSource(platform=Platform.DISCORD, chat_id=str(a._voice_text_channels[111]), user_id='42', chat_type='channel')
    registry = r._voice_job_registry = VoiceJobRegistry()
    owner = VoiceJobOwner.from_source(source, profile=str(r._resolve_profile_home_for_source(source)))
    job = registry.create(owner, 'Research pricing')
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(return_value=VoiceRoute('steer', '', False, '', job['id'])))
    await r._handle_voice_channel_input(111, 42, 'computer focus on annual pricing instead')
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    assert registry.checkin(owner, job['id'])['events'][-1]['kind'] == 'steer_queued'
    r._run_voice_job.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['queued', 'delivered'])
async def test_successful_steering_ack_rotates_short_phrases(voice_config, monkeypatch, status):
    r, a = setup_vc()
    from gateway.session import SessionSource
    from gateway.config import Platform
    source = SessionSource(platform=Platform.DISCORD, chat_id=str(a._voice_text_channels[111]), user_id='42', chat_type='channel')
    registry = r._voice_job_registry = VoiceJobRegistry()
    owner = VoiceJobOwner.from_source(source, profile=str(r._resolve_profile_home_for_source(source)))
    job = registry.create(owner, 'Research pricing')
    steer = MagicMock(return_value={'status': status})
    monkeypatch.setattr(registry, 'steer', steer)
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(return_value=VoiceRoute('steer', '', False, '', job['id'])))
    for _ in range(6):
        await r._handle_voice_channel_input(111, 42, 'computer focus on annual pricing instead')
        while r._background_tasks:
            await asyncio.gather(*r._background_tasks)
    assert steer.call_count == 6
    assert steer.call_args.args[1] == job['id']
    assert 'annual pricing' in steer.call_args.args[2]
    r._run_voice_job.assert_not_awaited()
    assert [call.args[1] for call in r._send_voice_reply.await_args_list] == [
        'Got it.', 'Okay.', 'One moment.', 'Got it.', 'Okay.', 'One moment.',
    ]


def test_real_scribe_unicode_stop_punctuation():
    from gateway.voice_director import obvious_voice_control
    assert obvious_voice_control('Stop talking。') == 'stop'
    assert obvious_voice_control('Mute！') == 'mute'
    assert obvious_voice_control('“stop”') is None
    assert obvious_voice_control("Don't stop。") is None


def test_checkin_and_steer_routes_are_typed():
    row = {'response_mode': 'checkin', 'ack_text': 'I found two options.', 'is_job': False, 'job_prompt': '', 'job_id': 'abc'}
    route = parse_route(json.dumps(row))
    assert route is not None and route.job_id == 'abc'
    row.update(response_mode='steer', ack_text='')
    assert parse_route(json.dumps(row)).response_mode == 'steer'
    row['job_id'] = ''
    assert parse_route(json.dumps(row)) is None
    row.update(response_mode='work', is_job=True, job_id='abc')
    assert parse_route(json.dumps(row)) is None


@pytest.mark.asyncio
async def test_fast_router_sees_job_evidence_not_reasoning():
    director = VoiceDirector({'model': 'fast-test'})
    director._call = AsyncMock(return_value=json.dumps({'response_mode':'checkin','ack_text':'I found two sources.','is_job':False,'job_prompt':'','job_id':'abc'}))
    await director.route('What have you learned?', [], jobs=[{'id':'abc', 'request':'research pricing', 'status':'running', 'finding':'Two sources agree.', 'reasoning_content':'PRIVATE', 'events':[]}])
    messages = director._call.await_args.args[0]
    assert 'Two sources agree.' in messages[-1]['content']
    assert 'PRIVATE' not in str(messages)
    assert 'first person' in messages[0]['content'].lower()


@pytest.mark.asyncio
async def test_timed_out_checkin_does_not_launch_another_research_task(voice_config, monkeypatch):
    r, a = setup_vc()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(return_value=None))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize', AsyncMock(return_value='done'))
    await r._handle_voice_channel_input(111, 42, 'computer what have you learned so far?')
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    r._run_voice_job.assert_not_awaited()
