"""Voice-channel media control: real decoding, isolated context and async playback."""
import asyncio
import json
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tools import voice_audio_tool as audio


def wav(path):
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b'\x00\x00' * 1600)
    return str(path)


def adapter():
    member = SimpleNamespace(id=42)
    channel = SimpleNamespace(id=77, members=[member])
    client = SimpleNamespace(channel=channel, is_connected=lambda: True)
    return SimpleNamespace(
        _voice_clients={111: client}, _voice_text_channels={111: 55},
        get_user_voice_channel=AsyncMock(return_value=channel),
        voice_audio_generation=lambda gid: 0,
        stop_voice_audio=lambda gid: True,
        play_voice_audio=AsyncMock(return_value=True),
    )


def test_resolve_requires_discord_and_verified_user():
    a = adapter()
    with pytest.raises(ValueError, match='Discord'):
        audio.resolve_target(a, {'platform': 'telegram', 'user_id': '42', 'chat_id': '55'})
    with pytest.raises(ValueError, match='identity'):
        audio.resolve_target(a, {'platform': 'discord', 'chat_id': '55'})


def test_resolve_cannot_cross_channel_or_user():
    a = adapter()
    with pytest.raises(ValueError, match='voice channel'):
        audio.resolve_target(a, {'platform': 'discord', 'user_id': '43', 'chat_id': '55'})
    with pytest.raises(ValueError, match='voice channel'):
        audio.resolve_target(a, {'platform': 'discord', 'user_id': '42', 'chat_id': '999'})
    assert audio.resolve_target(a, {'platform': 'discord', 'user_id': '42', 'chat_id': '55'}) == 111


def test_dm_requires_requester_present_not_merely_one_connected_guild():
    a = adapter()
    assert audio.resolve_target(a, {'platform': 'discord', 'user_id': '42', 'chat_id': '9', 'chat_type': 'dm'}) == 111
    a._voice_clients[111].channel.members = []
    with pytest.raises(ValueError):
        audio.resolve_target(a, {'platform': 'discord', 'user_id': '42', 'chat_id': '9', 'chat_type': 'dm'})


def test_local_audio_is_really_probed(tmp_path):
    path = wav(tmp_path / 'generated.wav')
    info = audio.prepare_audio(path)
    assert info.path == path
    assert info.duration == pytest.approx(.1)
    assert not info.temporary
    bad = tmp_path / 'pretend.mp3'
    bad.write_text('not audio')
    with pytest.raises(ValueError, match='audio'):
        audio.prepare_audio(str(bad))


@pytest.mark.parametrize('url', ['http://127.0.0.1/private', 'http://169.254.169.254/latest/meta-data/', 'file:///etc/passwd'])
def test_unsafe_url_not_downloaded(url):
    with pytest.raises(ValueError):
        audio.prepare_audio(url)


@pytest.mark.asyncio
async def test_play_returns_before_clip_finishes_and_stop_cancels(tmp_path):
    a = adapter()
    started, release = asyncio.Event(), asyncio.Event()
    async def play(*args, **kwargs):
        started.set()
        await release.wait()
        return True
    a.play_voice_audio = play
    media = audio.prepare_audio(wav(tmp_path / 'generated.wav'))
    result = await audio.control(a, 111, 'play', media=media, epoch=0)
    assert result['status'] == 'queued'
    await asyncio.wait_for(started.wait(), .5)
    assert (await audio.control(a, 111, 'status'))['status'] == 'playing'
    result = await audio.control(a, 111, 'stop')
    assert result['status'] == 'stopped'
    release.set()
    await asyncio.sleep(0)
    assert (await audio.control(a, 111, 'status'))['status'] == 'stopped'


@pytest.mark.asyncio
async def test_late_download_cannot_restart_after_stop(tmp_path):
    a = adapter()
    a.voice_audio_generation = lambda gid: 1
    media = audio.prepare_audio(wav(tmp_path / 'late.wav'))
    result = await audio.control(a, 111, 'play', media=media, epoch=0)
    assert result['status'] == 'interrupted'
    a.play_voice_audio.assert_not_called()


@pytest.mark.asyncio
async def test_requester_leaving_during_download_does_not_play(tmp_path):
    a = adapter()
    media = audio.AudioFile(wav(tmp_path / 'download.wav'), .1, True)
    a._voice_clients[111].channel.members = []
    with pytest.raises(ValueError):
        await audio.control(a, 111, 'play', media=media, epoch=0,
                            context={'platform': 'discord', 'user_id': '42', 'chat_id': '55'})
    assert not Path(media.path).exists()
    a.play_voice_audio.assert_not_called()


@pytest.mark.asyncio
async def test_stopped_download_is_removed(tmp_path):
    a = adapter()
    a.voice_audio_generation = lambda gid: 2
    media = audio.AudioFile(wav(tmp_path / 'download.wav'), .1, True)
    result = await audio.control(a, 111, 'play', media=media, epoch=1)
    assert result['status'] == 'interrupted'
    assert not Path(media.path).exists()


@pytest.mark.asyncio
async def test_tool_thread_uses_gateway_loop_without_waiting_for_playback(tmp_path, monkeypatch):
    from gateway.session_context import set_session_vars, clear_session_vars
    a = adapter()
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(audio, '_live_gateway', lambda: (SimpleNamespace(_gateway_loop=loop), a))
    started, release = asyncio.Event(), asyncio.Event()
    async def play(*args, **kwargs):
        assert asyncio.get_running_loop() is loop
        started.set()
        await release.wait()
        return True
    a.play_voice_audio = play
    tokens = set_session_vars(platform='discord', user_id='42', chat_id='55')
    try:
        path = wav(tmp_path / 'tool.wav')
        result = json.loads(await asyncio.wait_for(asyncio.to_thread(audio.voice_audio_tool, 'play', path), 2))
        assert result['status'] == 'queued'
        await asyncio.wait_for(started.wait(), .5)
        result = json.loads(await asyncio.to_thread(audio.voice_audio_tool, 'stop'))
        assert result['status'] == 'stopped'
        release.set()
        await asyncio.sleep(0)
    finally:
        clear_session_vars(tokens)


@pytest.mark.asyncio
async def test_real_discord_mixer_plays_generated_pcm_and_interrupts(tmp_path):
    from tests.gateway.test_discord_voice_mixer import _make_adapter, vm
    from unittest.mock import MagicMock
    a = _make_adapter()
    a._voice_clients[111] = MagicMock()
    a._voice_clients[111].is_connected.return_value = True
    a._reset_voice_timeout = MagicMock()
    a._voice_mixers[111] = vm.VoiceMixer()
    media = audio.prepare_audio(wav(tmp_path / 'real.wav'))
    result = await audio.control(a, 111, 'play', media=media, epoch=a.voice_audio_generation(111))
    assert result['status'] == 'queued'
    deadline = asyncio.get_running_loop().time() + 3
    while not a._voice_mixers[111].media_active:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(.01)
    frame = a._voice_mixers[111].read()
    assert len(frame) == vm.FRAME_SIZE
    # Same primitive the spoken interrupt path invokes, not the tool stop.
    a.stop_voice_audio(111)
    await asyncio.wait_for(a._voice_audio_tool_states[111]['task'], 1)
    assert not a._voice_mixers[111].speech_active
    assert not a._voice_mixers[111].media_active
    assert (await audio.control(a, 111, 'status'))['status'] == 'interrupted'


def test_voice_audio_is_available_to_discord_agent():
    from toolsets import TOOLSETS
    assert 'voice_audio' in TOOLSETS['discord']['tools']
    assert 'voice_audio' in TOOLSETS['hermes-discord']['tools']


def test_schema_explains_web_and_generation_workflows():
    schema = audio.VOICE_AUDIO_SCHEMA
    assert schema['name'] == 'voice_audio'
    assert 'text_to_speech' in schema['description']
    assert 'web' in schema['description'].lower()
    assert set(schema['parameters']['properties']['action']['enum']) == {'play', 'stop', 'status'}
