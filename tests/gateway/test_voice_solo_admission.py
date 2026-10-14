"""Live voice-state evidence, never inferred SSRC identity, opens the solo gate."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.voice_director import VoiceRoute
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_discord_voice_mixer import _make_adapter
from tests.gateway.test_voice_director_gateway import voice_config


def solo_room(uid=42):
    r, _ = setup_vc()
    a = _make_adapter()
    a._voice_text_channels = {111: 123}
    a._client.get_channel.return_value = None
    a._client.is_ready.return_value = True
    members = {uid: NS(id=uid, bot=False), 7: NS(id=7, bot=True)}
    guild = NS(id=111, unavailable=False, get_member=members.get)
    channel = NS(id=222, guild=guild)
    channel.voice_states = {member: NS(channel=channel) for member in members}
    vc = NS(channel=channel, guild=guild, is_connected=lambda: True, is_playing=lambda: False)
    a._client.get_guild.return_value = guild
    a._voice_clients[111] = vc
    a._voice_receivers[111] = NS(_vc=vc, _running=True)
    a._send_with_retry = AsyncMock()
    a._is_allowed_user = lambda user, **kw: user == '42'
    r.adapters[Platform.DISCORD] = a
    return r, a, members, channel


async def drain(r):
    while r._background_tasks:
        await asyncio.gather(*tuple(r._background_tasks))


def test_solo_proof_uses_current_voice_states_not_partial_member_list():
    _, a, members, channel = solo_room()
    assert a.is_solo_voice_participant(111, 42) is True
    channel.voice_states[99] = NS(channel=channel)
    # No cached Member does NOT mean the newly joined participant is absent.
    assert a.is_solo_voice_participant(111, 42) is False
    members[99] = NS(id=99, bot=False)
    assert a.is_solo_voice_participant(111, 42) is False
    del channel.voice_states[99]
    assert a.is_solo_voice_participant(111, 42) is True


@pytest.mark.parametrize('condition', [
    'anonymous', 'missing_speaker', 'missing_states', 'unknown_bot', 'wrong_state',
    'stopped_receiver', 'wrong_receiver_client', 'disconnected', 'not_ready', 'unavailable',
])
def test_uncertain_or_stale_membership_fails_closed(condition):
    _, a, members, channel = solo_room()
    uid = 42
    if condition == 'anonymous': uid = -42
    if condition == 'missing_speaker': del channel.voice_states[42]
    if condition == 'missing_states': del channel.voice_states
    if condition == 'unknown_bot': members[7].bot = None
    if condition == 'wrong_state': channel.voice_states[42].channel = NS(id=999)
    if condition == 'stopped_receiver': a._voice_receivers[111]._running = False
    if condition == 'wrong_receiver_client': a._voice_receivers[111]._vc = object()
    if condition == 'disconnected': a._voice_clients[111].is_connected = lambda: False
    if condition == 'not_ready': a._client.is_ready.return_value = False
    if condition == 'unavailable': channel.guild.unavailable = True
    assert a.is_solo_voice_participant(111, uid) is False


@pytest.mark.asyncio
async def test_solo_second_human_solo_rechecks_without_leaking_followup(voice_config, monkeypatch):
    r, a, members, channel = solo_room()
    route = AsyncMock(return_value=VoiceRoute('direct', 'Hello.', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'hello there')
    await drain(r)
    assert route.await_count == 1
    members[99] = NS(id=99, bot=False)
    channel.voice_states[99] = NS(channel=channel)
    await r._handle_voice_channel_input(111, 42, 'room conversation')
    await drain(r)
    assert route.await_count == 1
    del channel.voice_states[99]
    await r._handle_voice_channel_input(111, 42, 'how are you')
    await drain(r)
    assert route.await_count == 2
    assert route.await_args.args[0] == 'how are you'


@pytest.mark.asyncio
@pytest.mark.parametrize('uid', [999, -99])
async def test_solo_is_not_authorization_or_anonymous_owner_inference(voice_config, monkeypatch, uid):
    r, a, _, _ = solo_room(uid)
    route = AsyncMock()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, uid, 'read owner email')
    await drain(r)
    route.assert_not_awaited()
    r._run_voice_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_verified_solo_guest_retains_tool_free_isolation(voice_config, monkeypatch):
    r, a, _, channel = solo_room(999)
    vc, receiver = a._voice_clients[111], a._voice_receivers[111]
    a._voice_room_grants = {111: ('42', vc, receiver, channel.id)}
    guest = AsyncMock(return_value='Hello guest.')
    route = AsyncMock()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.guest_reply', guest)
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 999, 'hello there')
    await drain(r)
    guest.assert_awaited_once()
    route.assert_not_awaited()
    r._voice_director_history.assert_not_awaited()
    r._run_voice_job.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('control', ['stop', 'mute'])
async def test_solo_does_not_override_silence(voice_config, monkeypatch, control):
    r, a, _, _ = solo_room()
    # Avoid transport player plumbing; retain real admission + director control.
    a.stop_voice_audio = lambda *a, **kw: None
    route = AsyncMock(return_value=VoiceRoute('direct', 'Hello.', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, control)
    await r._handle_voice_channel_input(111, 42, 'hello there')
    await drain(r)
    route.assert_not_awaited()
    await r._handle_voice_channel_input(111, 42, 'computer hello')
    await drain(r)
    assert route.await_count == (1 if control == 'stop' else 0)


@pytest.mark.asyncio
async def test_solo_reconnect_during_route_cannot_dispatch_stale_work(voice_config, monkeypatch):
    r, a, _, _ = solo_room()
    entered, release = asyncio.Event(), asyncio.Event()
    async def route(*args, **kwargs):
        entered.set()
        await release.wait()
        return VoiceRoute('work', '', True, '')
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    pending = asyncio.create_task(r._handle_voice_channel_input(111, 42, 'research the weather'))
    try:
        await asyncio.wait_for(entered.wait(), .5)
        a._voice_receivers[111] = NS(_vc=a._voice_clients[111], _running=True)
    finally:
        release.set()
        await pending
        await drain(r)
    r._run_voice_job.assert_not_awaited()
