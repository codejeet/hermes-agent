import asyncio
from unittest.mock import AsyncMock

import pytest

from gateway.voice_director import VoiceRoute
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config


@pytest.mark.asyncio
async def test_thinking_is_not_interrupted_and_fragments_share_next_route(voice_config, monkeypatch):
    r, a = setup_vc()
    entered, release = asyncio.Event(), asyncio.Event()
    texts = []
    async def route(text, *args, **kwargs):
        texts.append(text)
        if len(texts) == 1:
            entered.set()
            await release.wait()
        return VoiceRoute('direct', 'Okay', False, '')
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', AsyncMock(side_effect=route))
    r._voice_echo_transcript = AsyncMock()
    first = asyncio.create_task(r._handle_voice_channel_input(111, 42, 'computer hello'))
    await entered.wait()
    for text in ('find restaurants', 'vegan', 'in Paris'):
        await asyncio.wait_for(r._handle_voice_channel_input(111, 42, text), .1)
    await asyncio.sleep(0)
    assert texts == ['hello']
    assert r._voice_echo_transcript.await_count == 4
    assert not first.done()
    a.stop_voice_audio.assert_not_called()
    release.set()
    await first
    assert texts == ['hello', 'find restaurants\nvegan\nin Paris']
    await asyncio.gather(*r._background_tasks)


@pytest.mark.asyncio
async def test_control_bypasses_blocked_route_and_drops_pending_fragments(voice_config, monkeypatch):
    r, a = setup_vc()
    entered, release = asyncio.Event(), asyncio.Event()
    async def route(*args, **kwargs):
        entered.set()
        await release.wait()
        return VoiceRoute('direct', 'Late', False, '')
    router = AsyncMock(side_effect=route)
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', router)
    first = asyncio.create_task(r._handle_voice_channel_input(111, 42, 'computer hello'))
    await entered.wait()
    await asyncio.wait_for(r._handle_voice_channel_input(111, 42, 'more words'), .1)
    await asyncio.wait_for(r._handle_voice_channel_input(111, 42, 'stop'), .1)
    a.stop_voice_audio.assert_called_once()
    release.set()
    await first
    await asyncio.gather(*r._background_tasks)
    assert router.await_count == 1
    r._send_voice_reply.assert_not_awaited()


@pytest.mark.asyncio
async def test_optional_quiet_window_batches_initial_fragments(voice_config, monkeypatch):
    voice_config['voice']['transcript_batch_window_ms'] = 25
    r, a = setup_vc()
    router = AsyncMock(return_value=VoiceRoute('direct', 'Okay', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', router)
    first = asyncio.create_task(r._handle_voice_channel_input(111, 42, 'computer find food'))
    await asyncio.sleep(.005)
    await r._handle_voice_channel_input(111, 42, 'in Paris')
    await first
    assert router.await_count == 1
    assert router.call_args.args[0] == 'find food\nin Paris'
    await asyncio.gather(*r._background_tasks)
