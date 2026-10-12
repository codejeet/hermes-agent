"""Reproduce the Oct 12 Carti request gap without a live provider or Discord."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.voice_director import VoiceRoute, split_wake_word
from gateway.platforms.base import SendResult
from gateway.voice_transcripts import extract_activation
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config


async def drain(runner):
    while runner._background_tasks:
        await asyncio.gather(*runner._background_tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize('send_success', [True, False])
async def test_text_result_renews_followup_after_audio_barge_in(voice_config, monkeypatch, send_success):
    r, a = setup_vc()
    voice_config['voice']['followup_window_seconds'] = 30
    a._send_with_retry.return_value = SendResult(success=send_success)
    clock = [100.0]
    monkeypatch.setattr('gateway.voice_director.time', SimpleNamespace(monotonic=lambda: clock[0]))
    generation = [0]
    a.voice_audio_generation.side_effect = lambda guild: generation[0]
    a.stop_voice_audio.side_effect = lambda *args, **kwargs: generation.__setitem__(0, generation[0] + 1)
    started, release = asyncio.Event(), asyncio.Event()
    requests = []

    async def work(event, owner, history):
        requests.append(event.text)
        if len(requests) == 1:
            started.set()
            await release.wait()
        return 'Verified result'

    monkeypatch.setattr(r, '_run_voice_job', work)
    router = AsyncMock(side_effect=[
        VoiceRoute('work', '', True, ''),
        VoiceRoute('ignore', '', False, ''),
        VoiceRoute('work', '', True, ''),
    ])
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', router)
    summary = AsyncMock(return_value='Verified result')
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize', summary)
    await r._handle_voice_channel_input(111, 42, 'computer find memes')
    await started.wait()
    clock[0] = 120
    a.is_voice_audio_active.return_value = True
    await r._handle_voice_channel_input(111, 42, 'Yeah, I got it.')
    a.is_voice_audio_active.return_value = False
    clock[0] = 148
    release.set()
    await drain(r)
    assert any(c.kwargs['content'] == 'Verified result' for c in a._send_with_retry.await_args_list)
    summary.assert_not_awaited()  # Text delivery must not revive interrupted speech.
    clock[0] = 170
    await r._handle_voice_channel_input(111, 42, 'Play a Playboi Carti TikTok song?')
    await drain(r)
    expected = ['find memes']
    if send_success:
        expected.append('Play a Playboi Carti TikTok song?')
    assert requests == expected


@pytest.mark.asyncio
@pytest.mark.parametrize('control', ['stop', 'mute'])
async def test_late_text_result_cannot_reopen_stopped_conversation(voice_config, monkeypatch, control):
    r, a = setup_vc()
    a._send_with_retry.return_value = SendResult(success=True)
    started, release = asyncio.Event(), asyncio.Event()

    async def work(event, owner, history):
        started.set()
        await release.wait()
        return 'Result retained in chat'

    monkeypatch.setattr(r, '_run_voice_job', work)
    router = AsyncMock(return_value=VoiceRoute('work', '', True, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', router)
    summary = AsyncMock()
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize', summary)
    await r._handle_voice_channel_input(111, 42, 'computer research')
    await started.wait()
    await r._handle_voice_channel_input(111, 42, control)
    release.set()
    await drain(r)
    assert not r._voice_loop_state(111)['followups']
    await r._handle_voice_channel_input(111, 42, 'some room conversation')
    await drain(r)
    router.assert_awaited_once()
    summary.assert_not_awaited()


@pytest.mark.asyncio
async def test_observed_trimbo_wake_recovers_song_request_once(voice_config, monkeypatch):
    r, a = setup_vc()
    worker = AsyncMock(return_value='Done')
    monkeypatch.setattr(r, '_run_voice_job', worker)
    clock = [100.0]
    monkeypatch.setattr('gateway.voice_transcripts.time', SimpleNamespace(monotonic=lambda: clock[0]))
    router = AsyncMock(return_value=VoiceRoute('work', '', True, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', router)
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.summarize', AsyncMock(return_value='Done'))
    await r._handle_voice_channel_input(111, 42, 'Can you play, uh, a trending...')
    clock[0] = 102
    await r._handle_voice_channel_input(111, 42, 'Play a Playboi Carti TikTok song?')
    router.assert_not_awaited()
    clock[0] = 158
    await r._handle_voice_channel_input(111, 42, 'Trimbo.')
    await drain(r)
    assert router.await_count == 1
    assert worker.await_args is not None
    assert worker.await_args.args[0].text == 'Can you play, uh, a trending...\nPlay a Playboi Carti TikTok song?'
    await r._handle_voice_channel_input(111, 42, 'Pepe.')
    await drain(r)
    assert router.await_args is not None
    assert router.await_args.args[0] == 'Hello'


def test_trimbo_is_whole_wake_token_in_both_paths():
    assert split_wake_word('Trimbo, hello') == (True, 'hello')
    assert extract_activation('play that, Trimbo.') == (True, 'play that')
    assert extract_activation('trimboard') == (False, 'trimboard')
