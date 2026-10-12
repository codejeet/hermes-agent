"""Capture real voice websocket identity before connect() returns."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import pytest
import discord
from discord.gateway import DiscordVoiceWebSocket
from plugins.platforms.discord.adapter import DiscordAdapter
from tests.integration.test_voice_channel_flow import _make_secret_key, _build_encrypted_rtp_packet


@pytest.mark.asyncio
async def test_handshake_speaking_event_reaches_pcm_without_a_second_announcement():
    client = discord.Client(intents=discord.Intents.none())
    await client._async_setup_hook()
    channel = MagicMock()
    channel.guild.id = 111
    key = _make_secret_key()
    made = []
    async def connect(**kw):
        vc = kw.get('cls', discord.VoiceClient)(client, channel)
        made.append(vc)
        conn = vc._connection
        conn.secret_key = list(key)
        conn.ssrc = 999
        conn.add_socket_listener = MagicMock()
        conn.remove_socket_listener = MagicMock()
        ws = DiscordVoiceWebSocket(MagicMock(), asyncio.get_running_loop(), hook=conn.hook)
        ws._connection = conn
        conn.ws = ws
        # Discord sends this while channel.connect is still awaiting handshake.
        await ws.received_message({'op':5,'d':{'ssrc':100,'user_id':'42'}})
        return vc
    channel.connect = AsyncMock(side_effect=connect)
    a = object.__new__(DiscordAdapter)
    a._client = client
    a._voice_locks = {}
    a._voice_clients = {}
    a._voice_receivers = {}
    a._voice_listen_tasks = {}
    a._voice_text_channels = {}
    a._voice_sources = {}
    a._voice_stt_cfg = {'provider':'elevenlabs_realtime'}
    a._voice_fx_cfg = {}
    a._allowed_user_ids = {'42'}
    a._is_allowed_user = lambda uid, **kw: uid == '42'
    a._reset_voice_timeout = MagicMock()
    a._voice_listen_loop = AsyncMock()
    try:
        assert await a.join_voice_channel(channel, text_channel_id=123)
        receiver = a._voice_receivers[111]
        receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=100))
        assert not receiver.pcm_queue.empty(), 'Initial SPEAKING was lost before receiver startup'
        uid, pcm = receiver.pcm_queue.get_nowait()
        assert uid == 42 and len(pcm) == 3840
        # A real disconnect must revoke the mapping rather than retain identity.
        await made[0]._connection.ws.received_message({'op':13,'d':{'user_id':'42'}})
        receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=100, seq=2))
        assert receiver.pcm_queue.empty()
        # Unknown SSRC still cannot borrow the sole authorized speaker's identity.
        receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=200))
        assert receiver.pcm_queue.empty()
        # Subsequent valid announcements still work through the chained hook.
        await made[0]._connection.ws.received_message({'op':5,'d':{'ssrc':101,'user_id':'42'}})
        receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=101, seq=3))
        assert receiver.pcm_queue.get_nowait()[0] == 42
        # A fresh transport invalidates mappings; a resume must not invent one.
        made[0]._connection.ws.initial_connection = AsyncMock()
        await made[0]._connection.ws.received_message({'op':2,'d':{}})
        receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=101, seq=4))
        assert receiver.pcm_queue.empty()
    finally:
        for receiver in a._voice_receivers.values(): receiver.stop()
        for task in a._voice_listen_tasks.values(): task.cancel()
        await asyncio.gather(*a._voice_listen_tasks.values(), return_exceptions=True)
        for vc in made: vc._connection._socket_reader.stop()
        await client.close()
