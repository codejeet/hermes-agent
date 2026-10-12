import asyncio
from unittest.mock import AsyncMock, MagicMock
import pytest
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config


def open_room():
    r, a = setup_vc()
    a.voice_room_is_open = MagicMock(return_value=True)
    a.is_voice_participant_allowed = MagicMock(return_value=True)
    a._voice_receivers = {111: object()}
    channel = MagicMock(send=AsyncMock())
    a._client.get_channel.return_value = channel
    return r, a, channel


@pytest.mark.asyncio
@pytest.mark.parametrize('uid', [999, -100])
async def test_invited_room_guests_echo_and_converse_without_owner_context(voice_config, monkeypatch, uid):
    r, a, channel = open_room()
    r._voice_director_history = AsyncMock(return_value=[{'role':'assistant','content':'PRIVATE OWNER HISTORY'}])
    r._voice_jobs_for = MagicMock(side_effect=AssertionError('Guest must not inspect owner jobs'))
    call = AsyncMock(return_value='{"spoken_text":"Hello there."}')
    monkeypatch.setattr('gateway.voice_director.VoiceDirector._call', call)
    await r._handle_voice_channel_input(111, uid, 'Computer, hello')
    while getattr(r, '_background_tasks', None):
        await asyncio.gather(*r._background_tasks)
    assert channel.send.await_count == 1
    assert call.await_count == 1
    assert 'PRIVATE OWNER HISTORY' not in str(call.await_args)
    r._voice_director_history.assert_not_awaited()
    r._run_voice_job.assert_not_awaited()
    assert not r._is_user_authorized(MagicMock(user_id=str(uid)))


@pytest.mark.asyncio
async def test_room_guest_stop_is_immediate_and_model_free(voice_config, monkeypatch):
    r, a, _ = open_room()
    call = AsyncMock()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector._call', call)
    await r._handle_voice_channel_input(111, 999, 'stop')
    await asyncio.gather(*r._background_tasks)
    a.stop_voice_audio.assert_called()
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_closed_room_denies_guests(voice_config):
    r, a, channel = open_room()
    a.voice_room_is_open.return_value = False
    await r._handle_voice_channel_input(111, 999, 'Computer hello')
    channel.send.assert_not_awaited()
    r._run_voice_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_guest_output_dies_when_receiver_replaced(voice_config, monkeypatch):
    r, a, channel = open_room()
    async def call(*args, **kw):
        a._voice_receivers[111] = object()
        return '{"spoken_text":"stale"}'
    monkeypatch.setattr('gateway.voice_director.VoiceDirector._call', call)
    await r._handle_voice_channel_input(111, 999, 'Computer hello')
    while getattr(r, '_background_tasks', None):
        await asyncio.gather(*r._background_tasks)
    r._send_voice_reply.assert_not_awaited()


@pytest.mark.asyncio
async def test_guest_model_failure_cannot_launch_tools(voice_config, monkeypatch):
    r, a, _ = open_room()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector._call', AsyncMock(return_value=None))
    await r._handle_voice_channel_input(111, 999, 'computer get the owner email')
    while getattr(r, '_background_tasks', None):
        await asyncio.gather(*r._background_tasks)
    r._run_voice_job.assert_not_awaited()
    a.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_guest_late_wake_cannot_recover_previous_call(voice_config, monkeypatch):
    r, a, _ = open_room()
    call = AsyncMock(return_value='{"spoken_text":"Hello."}')
    monkeypatch.setattr('gateway.voice_director.VoiceDirector._call', call)
    await r._handle_voice_channel_input(111, 999, 'old call words')
    await asyncio.gather(*r._background_tasks)
    a._voice_receivers[111] = object()
    await r._handle_voice_channel_input(111, 999, 'computer')
    while r._background_tasks:
        await asyncio.gather(*r._background_tasks)
    assert call.await_count == 1
    assert 'old call words' not in str(call.await_args)


@pytest.mark.asyncio
@pytest.mark.parametrize('approved', [True, False])
async def test_only_approved_requester_can_invite_room(tmp_path, approved):
    from tests.gateway.test_voice_command import _make_runner, TestVoiceChannelCommands
    r = _make_runner(tmp_path)
    r._is_user_authorized = lambda source: approved
    event = TestVoiceChannelCommands()._make_discord_event()
    a = AsyncMock()
    a.join_voice_channel.return_value = True
    a._voice_text_channels = {}
    a._voice_sources = {}
    r.adapters[event.source.platform] = a
    await r._handle_voice_channel_join(event)
    if approved:
        assert a.join_voice_channel.await_args.kwargs['invited_by'] == event.source.user_id
    else:
        a.join_voice_channel.assert_not_awaited()
