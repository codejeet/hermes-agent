import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as run
from tests.gateway.test_voice_director_gateway import runner, event
from tests.gateway.test_discord_voice_mixer import _make_adapter


@pytest.mark.asyncio
async def test_speech_interruption_during_synthesis_does_not_restart_audio(monkeypatch, tmp_path):
    r, _ = runner()
    a = _make_adapter()
    a._voice_clients[111] = MagicMock()
    a._voice_clients[111].is_connected.return_value = True
    a._play_in_voice_channel_unlocked = AsyncMock(return_value=True)
    r.adapters[event().source.platform] = a
    e = event()
    e.raw_message = SimpleNamespace(guild_id=111, guild=None)
    generation = a.voice_audio_generation(111)
    def tts(**kw):
        p = tmp_path / 'tts.mp3'
        p.write_bytes(b'audio')
        a.stop_voice_speech(111)
        return json.dumps({'success': True, 'file_path': str(p)})
    monkeypatch.setattr('tools.tts_tool.text_to_speech_tool', tts)
    assert not await run.GatewayRunner._send_voice_reply(r, e, 'late')
    assert a.voice_audio_generation(111) == generation
    a._play_in_voice_channel_unlocked.assert_not_awaited()
