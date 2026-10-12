"""Voice-room invitations grant conversation, never text/user authorization."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from plugins.platforms.discord import adapter as module
from plugins.platforms.discord.adapter import DiscordAdapter, VoiceReceiver
from tests.gateway.test_discord_realtime_adapter import setup as stream_setup, until


@pytest.fixture
def room(monkeypatch):
    a = object.__new__(DiscordAdapter)
    guild = SimpleNamespace(id=111)
    channel = SimpleNamespace(id=222, guild=guild)
    vc = MagicMock()
    vc.channel = channel
    vc.is_connected.return_value = True
    vc.disconnect = AsyncMock()
    async def move_to(target):
        vc.channel = target
    vc.move_to = AsyncMock(side_effect=move_to)
    channel.connect = AsyncMock(return_value=vc)
    a._client = MagicMock()
    a._client.get_guild.return_value = guild
    for attr in ('_voice_clients', '_voice_receivers', '_voice_locks', '_voice_listen_tasks',
                 '_voice_text_channels', '_voice_sources', '_voice_timeout_tasks'):
        setattr(a, attr, {})
    a._allowed_user_ids = {'42'}
    a._is_allowed_user = MagicMock(side_effect=lambda uid, **kw: uid == '42')
    a._voice_stt_cfg = {'provider': 'elevenlabs_realtime'}
    a._voice_fx_cfg = {}
    a._reset_voice_timeout = MagicMock()
    a._voice_listen_loop = AsyncMock()
    a._voice_input_callback = AsyncMock()
    monkeypatch.setattr(module, 'DISCORD_AVAILABLE', True)
    monkeypatch.setattr(VoiceReceiver, 'start', lambda self: setattr(self, '_running', True))
    return a, channel, vc


async def join(a, channel, **kwargs):
    result = await a.join_voice_channel(channel, **kwargs)
    await asyncio.gather(*a._voice_listen_tasks.values())
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize('existing', ['none', 'same', 'other'])
async def test_unapproved_inviter_rejected_before_any_connect_move_or_early_return(room, existing):
    a, channel, vc = room
    if existing != 'none':
        a._voice_clients[111] = vc
        if existing == 'other':
            vc.channel = SimpleNamespace(id=333)
    assert await join(a, channel, invited_by='999') is False
    a._is_allowed_user.assert_called_once_with('999', guild=channel.guild, is_dm=False)
    channel.connect.assert_not_awaited()
    vc.move_to.assert_not_awaited()
    a._reset_voice_timeout.assert_not_called()


@pytest.mark.asyncio
async def test_authorized_invitation_opens_only_voice_for_current_room(room):
    a, channel, vc = room
    assert await join(a, channel, invited_by='42', text_channel_id=123)
    receiver = a._voice_receivers[111]
    assert a.voice_room_is_open(111) is True
    assert a.is_voice_participant_allowed(111, 999) is True
    assert a.is_voice_participant_allowed(111, -201) is True
    assert receiver.allow_unknown_speakers is True
    assert receiver._authorize_user(999) is True
    assert a._is_allowed_user('999', guild=channel.guild, is_dm=False) is False
    assert a.is_voice_participant_allowed(222, 999) is False
    assert a._voice_text_channels[111] == 123


@pytest.mark.asyncio
async def test_programmatic_join_is_restricted_and_same_room_invitation_can_open_it(room):
    a, channel, vc = room
    assert await join(a, channel)
    receiver = a._voice_receivers[111]
    assert a.voice_room_is_open(111) is False
    assert receiver.allow_unknown_speakers is False
    assert a.is_voice_participant_allowed(111, 42) is True
    assert a.is_voice_participant_allowed(111, 999) is False
    assert await join(a, channel, invited_by='42')
    assert a._voice_receivers[111] is receiver
    assert receiver.allow_unknown_speakers is True
    assert a.voice_room_is_open(111) is True
    assert await join(a, channel)  # Idempotent same-room call is not a new room.
    assert a.voice_room_is_open(111) is True
    assert await join(a, channel, invited_by='999') is False
    assert a.voice_room_is_open(111) is True


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['receiver', 'client', 'stopped', 'disconnected', 'channel'])
async def test_grant_does_not_survive_changed_connection_or_receiver(room, change):
    a, channel, vc = room
    assert await join(a, channel, invited_by='42')
    receiver = a._voice_receivers[111]
    if change == 'receiver':
        a._voice_receivers[111] = VoiceReceiver(vc)
    elif change == 'client':
        a._voice_clients[111] = MagicMock()
    elif change == 'stopped':
        receiver._running = False
    elif change == 'disconnected':
        vc.is_connected.return_value = False
    else:
        vc.channel = SimpleNamespace(id=333)
    assert a.voice_room_is_open(111) is False
    assert a.is_voice_participant_allowed(111, 999) is False
    assert receiver._authorize_user(999) is False
    assert a.is_voice_participant_allowed(111, 42) is True


@pytest.mark.asyncio
@pytest.mark.parametrize('inviter', [None, '42'])
async def test_move_requires_its_own_invitation_to_open_new_room(room, inviter):
    a, channel, vc = room
    assert await join(a, channel, invited_by='42')
    target = SimpleNamespace(id=333, guild=channel.guild)
    assert await join(a, target, invited_by=inviter)
    vc.move_to.assert_awaited_once_with(target)
    assert a.voice_room_is_open(111) is (inviter is not None)
    assert a._voice_receivers[111].allow_unknown_speakers is (inviter is not None)


@pytest.mark.asyncio
async def test_move_cannot_commit_old_rooms_guest_transcript_under_new_invitation(room):
    a, channel, vc = room
    await join(a, channel, invited_by='42')
    old_receiver = a._voice_receivers[111]
    old_receiver.pcm_queue.put_nowait((999, b'old room pcm'))
    target = SimpleNamespace(id=333, guild=channel.guild)
    await join(a, target, invited_by='42')
    await a._deliver_realtime_transcript(111, 999, 'old room transcript', None, old_receiver)
    a._voice_input_callback.assert_not_awaited()
    assert old_receiver._running is False
    assert old_receiver.pcm_queue.empty()
    assert a._voice_receivers[111] is not old_receiver


@pytest.mark.asyncio
async def test_reconnect_stops_old_receiver_and_discards_queued_guest_audio(room):
    a, channel, vc = room
    await join(a, channel, invited_by='42')
    old_receiver = a._voice_receivers[111]
    old_receiver.pcm_queue.put_nowait((999, b'old connection'))
    vc.is_connected.return_value = False
    replacement = MagicMock()
    replacement.channel = channel
    channel.connect.return_value = replacement
    await join(a, channel, invited_by='42')
    assert old_receiver._running is False
    assert old_receiver.pcm_queue.empty()
    assert old_receiver._authorize_user(999) is False
    assert a.voice_room_is_open(111) is True


@pytest.mark.asyncio
async def test_move_preserves_existing_mixer_instead_of_reinstalling(room):
    a, channel, vc = room
    a._voice_fx_cfg = {'enabled': True}
    a._voice_mixers = {}
    async def install(guild_id, client):
        a._voice_mixers[guild_id] = object()
    a._install_voice_mixer = AsyncMock(side_effect=install)
    await join(a, channel, invited_by='42')
    await join(a, SimpleNamespace(id=333, guild=channel.guild), invited_by='42')
    a._install_voice_mixer.assert_awaited_once_with(111, vc)


@pytest.mark.asyncio
async def test_failed_connect_or_receiver_start_cannot_leave_room_grant(room, monkeypatch):
    a, channel, vc = room
    channel.connect.side_effect = RuntimeError('no connection')
    with pytest.raises(RuntimeError):
        await join(a, channel, invited_by='42')
    assert a.voice_room_is_open(111) is False
    channel.connect.side_effect = None
    monkeypatch.setattr(VoiceReceiver, 'start', MagicMock(side_effect=RuntimeError('no listener')))
    await join(a, channel, invited_by='42')
    assert a.voice_room_is_open(111) is False
    assert not getattr(a, '_voice_room_grants', {})


@pytest.mark.asyncio
async def test_leave_revokes_before_pending_guest_audio_or_disconnect(room):
    a, channel, vc = room
    await join(a, channel, invited_by='42')
    receiver = a._voice_receivers[111]
    receiver.flush_pending = MagicMock(return_value=[(999, b'pcm'), (-201, b'pcm')])
    a._process_voice_input = AsyncMock()
    async def disconnect():
        assert a.voice_room_is_open(111) is False
        assert not a._voice_room_grants
    vc.disconnect.side_effect = disconnect
    await a.leave_voice_channel(111)
    a._process_voice_input.assert_not_awaited()
    assert not a._voice_room_grants
    assert await join(a, channel)
    assert not a.voice_room_is_open(111)


@pytest.mark.asyncio
async def test_invited_guest_frames_commits_and_revocation_use_voice_policy(monkeypatch):
    a, receiver, streams = stream_setup(monkeypatch)
    receiver._vc = a._voice_clients[111]
    vc = receiver._vc
    vc.channel.id = 222
    a._voice_room_grants = {111: ('42', vc, receiver, 222)}
    loop = asyncio.create_task(a._voice_listen_loop(111))
    try:
        receiver.pcm_queue.put_nowait((999, bytes(3840)))
        receiver.pcm_queue.put_nowait((-201, bytes(3840)))
        await until(lambda: len(streams) == 2 and streams[1].frames)
        streams[0].options['on_commit']('hello from a guest', None)
        streams[1].options['on_commit']('hello anonymously', None)
        await until(lambda: a._voice_input_callback.await_count == 2)
        assert {c.kwargs['user_id'] for c in a._voice_input_callback.await_args_list} == {999, -201}
        a._voice_room_grants.clear()
        streams[0].options['on_commit']('late guest text', None)
        await until(lambda: all(s.closed for s in streams))
        assert a._voice_input_callback.await_count == 2
    finally:
        receiver._running = False
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)
        await asyncio.gather(*a._voice_input_tasks.get(111, set()), return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize('revoke_at', ['before', 'after_wav', 'after_stt'])
async def test_batch_stt_rechecks_voice_policy_before_work_and_commit(room, monkeypatch, revoke_at):
    a, channel, vc = room
    await join(a, channel, invited_by='42')
    wav = MagicMock()
    stt = MagicMock(return_value={'success': True, 'transcript': 'hello from guest'})
    def convert(*args):
        wav(*args)
        if revoke_at == 'after_wav':
            a._voice_room_grants.clear()
    def transcribe(*args):
        result = stt(*args)
        if revoke_at == 'after_stt':
            a._voice_room_grants.clear()
        return result
    monkeypatch.setattr(VoiceReceiver, 'pcm_to_wav', convert)
    monkeypatch.setattr('tools.transcription_tools.transcribe_audio', transcribe)
    if revoke_at == 'before':
        a._voice_room_grants.clear()
    await a._process_voice_input(111, 999, b'pcm')
    a._voice_input_callback.assert_not_awaited()
    if revoke_at == 'before':
        wav.assert_not_called()
    if revoke_at != 'after_stt':
        stt.assert_not_called()
