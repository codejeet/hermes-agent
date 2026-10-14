"""Task knowledge survives noisy tool activity and short display summaries."""
from gateway.voice_jobs import VoiceJobOwner, VoiceJobRegistry


def test_result_context_retains_late_workaround(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    registry = VoiceJobRegistry()
    owner = VoiceJobOwner(str(tmp_path), 'discord', 'room', 'alice')
    other = VoiceJobOwner(str(tmp_path), 'discord', 'room', 'bob')
    try:
        job = registry.create(owner, 'Restore access')
        result = 'The saved credentials failed. ' + 'Technical checks completed. ' * 32
        result += ' Workaround: use the authorized admin account and emailed verification. API access is not verified yet.'
        registry.finish(owner, job['id'], 'completed', summary=result)
        row = registry.checkin(owner, job['id'])
        assert 'Workaround:' in row.get('result_context', '')
        assert 'API access is not verified yet.' in row['result_context']
        assert len(row['result_context']) <= 4000
        assert len(row['result_summary']) <= 600
        assert registry.snapshot(other) == []
    finally:
        registry.close_feed()


def test_public_update_survives_tool_chatter(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    registry = VoiceJobRegistry(max_events=8)
    owner = VoiceJobOwner(str(tmp_path), 'discord', 'room', 'alice')
    try:
        job = registry.create(owner, 'Restore access')
        registry.attach_key(owner, job['id'], 'key')
        class Agent:
            def run_conversation(self, message, **kwargs):
                self.interim_assistant_callback('I found an admin-account workaround; I am checking its access.')
                for n in range(12):
                    self.tool_start_callback(str(n), 'web_search', {'query': 'public docs'})
                    self.tool_complete_callback(str(n), 'web_search', {}, {'success': True})
                snapshot = registry.checkin(owner, job['id'])
                assert 'admin-account workaround' in snapshot.get('latest_public_update', '')
                return {'final_response': 'Access check is complete.'}
        registry.run_conversation(owner, 'key', Agent(), 'Restore access')
    finally:
        registry.close_feed()


def test_result_context_redacts_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    registry = VoiceJobRegistry()
    owner = VoiceJobOwner(str(tmp_path), 'discord', 'room', 'alice')
    try:
        job = registry.create(owner, 'Restore access')
        secret = 'sk-proj-' + 'a' * 70
        registry.finish(owner, job['id'], 'completed', summary='Workaround confirmed. api_key=' + secret)
        snapshot = registry.checkin(owner, job['id'])
        assert secret not in str(snapshot)
        assert 'Workaround confirmed' in snapshot.get('result_context', '')
    finally:
        registry.close_feed()


def test_narration_receipt_is_owner_scoped_and_does_not_reopen_work(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    registry = VoiceJobRegistry()
    owner = VoiceJobOwner(str(tmp_path), 'discord', 'room', 'alice')
    other = VoiceJobOwner(str(tmp_path), 'discord', 'room', 'bob')
    try:
        job = registry.create(owner, 'Restore access')
        registry.finish(owner, job['id'], 'completed', summary='The workaround is ready.')
        row = registry.checkin(owner, job['id'])
        assert row is not None and row.get('narration_status') == 'pending'
        assert not registry.record_narration(other, job['id'], 'spoken')
        assert registry.record_narration(owner, job['id'], 'interrupted')
        assert registry.record_narration(owner, job['id'], 'spoken')
        row = registry.checkin(owner, job['id'])
        assert row is not None and row['narration_status'] == 'spoken'
        assert row['status'] == 'completed'
    finally:
        registry.close_feed()


def test_fast_request_contains_retained_workaround_and_delivery_state():
    from gateway.voice_director import public_job_context
    data = public_job_context([{'id': 'job', 'status': 'completed',
        'result_summary': 'Old short prefix.',
        'result_context': 'Late workaround: admin-account access was authorized.',
        'latest_public_update': 'Checking the authorized recovery route.',
        'narration_status': 'interrupted', 'reasoning_content': 'PRIVATE'}])
    assert 'Late workaround' in str(data)
    assert data[0]['narration_status'] == 'interrupted'
    assert 'Checking the authorized recovery route.' in str(data)
    assert 'PRIVATE' not in str(data)


import asyncio
from unittest.mock import AsyncMock
import pytest
from tests.gateway.test_voice_director_gateway import voice_config


@pytest.mark.asyncio
@pytest.mark.parametrize('sent,expected', [(True, 'spoken'), (False, 'interrupted')])
async def test_real_result_delivery_records_audio_not_text(voice_config, monkeypatch, sent, expected):
    from tests.gateway.test_continuous_voice import setup_vc
    from gateway.voice_director import VoiceRoute
    r, adapter = setup_vc()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route',
                        AsyncMock(return_value=VoiceRoute('work', '', True, '')))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize',
                        AsyncMock(return_value='The authorized workaround is ready.'))
    r._run_voice_job = AsyncMock(return_value='The authorized workaround is ready.')
    r._send_voice_reply = AsyncMock(return_value=sent)
    await r._handle_voice_channel_input(111, 42, 'computer restore GHL access')
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    event = r._run_voice_job.await_args.args[0]
    registry, owner = r._voice_jobs_for(event)
    row = registry.checkin(owner, event._hermes_voice_job_id)
    assert row['narration_status'] == expected
    if not sent:
        route = AsyncMock(return_value=VoiceRoute('checkin', 'The authorized workaround is ready.', False, '', row['id']))
        monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
        r._send_voice_reply = AsyncMock(return_value=True)
        await r._handle_voice_channel_input(111, 42, 'computer what was the update?')
        while r._background_tasks:
            await asyncio.gather(*r._background_tasks)
        assert route.await_args.kwargs['jobs'][0]['narration_status'] == 'interrupted'
        assert registry.checkin(owner, row['id'])['narration_status'] == 'spoken'


@pytest.mark.asyncio
async def test_bare_wake_reaches_router_as_reengagement_not_just_hello(voice_config, monkeypatch):
    from tests.gateway.test_continuous_voice import setup_vc
    from gateway.voice_director import VoiceRoute
    r, _ = setup_vc()
    router = AsyncMock(return_value=VoiceRoute('direct', 'Yes?', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', router)
    await r._handle_voice_channel_input(111, 42, 'Thrembo?')
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    assert router.await_args.kwargs.get('context', {}).get('bare_activation') is True
