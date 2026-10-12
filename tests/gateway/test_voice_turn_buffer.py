import asyncio
from types import SimpleNamespace

import pytest

from gateway.voice_turn_buffer import VoiceTurnBuffer


def event(text):
    return SimpleNamespace(text=text)


@pytest.mark.asyncio
async def test_burst_has_one_combined_turn():
    buffer = VoiceTurnBuffer(quiet_seconds=.02, max_wait_seconds=.06)
    received = []
    async def handle(e):
        received.append(e.text)
    first = asyncio.create_task(buffer.submit('speaker', event('computer find food'), handle))
    await asyncio.sleep(0)
    await buffer.submit('speaker', event('vegan please'), handle)
    await buffer.submit('speaker', event('in Paris'), handle)
    await first
    assert received == ['computer find food\nvegan please\nin Paris']
    assert not buffer.lanes


@pytest.mark.asyncio
async def test_input_while_thinking_is_coalesced_without_cancelling_or_parallel_routes():
    buffer = VoiceTurnBuffer(quiet_seconds=0)
    entered, release = asyncio.Event(), asyncio.Event()
    received = []
    async def handle(e):
        received.append(e.text)
        if len(received) == 1:
            entered.set()
            await release.wait()
    first = asyncio.create_task(buffer.submit('speaker', event('first'), handle))
    await entered.wait()
    for n in range(10):
        await asyncio.wait_for(buffer.submit('speaker', event(f'fragment {n}'), handle), .1)
    assert received == ['first']
    assert not first.done()
    release.set()
    await first
    assert received == ['first', '\n'.join(f'fragment {n}' for n in range(10))]


@pytest.mark.asyncio
async def test_stop_clears_pending_not_active_work_and_new_input_survives():
    buffer = VoiceTurnBuffer(quiet_seconds=0)
    entered, release = asyncio.Event(), asyncio.Event()
    received = []
    async def handle(e):
        received.append(e.text)
        if len(received) == 1:
            entered.set()
            await release.wait()
    first = asyncio.create_task(buffer.submit((111, 42), event('work'), handle))
    await entered.wait()
    await buffer.submit((111, 42), event('old pending'), handle)
    buffer.clear(lambda key: key[0] == 111)
    await buffer.submit((111, 42), event('new wake'), handle)
    release.set()
    await first
    assert received == ['work', 'new wake']


@pytest.mark.asyncio
async def test_bounded_pending_and_revoked_connection_is_not_dispatched():
    buffer = VoiceTurnBuffer(quiet_seconds=0, max_items=3, max_chars=30)
    entered, release = asyncio.Event(), asyncio.Event()
    current = True
    received = []
    async def handle(e):
        received.append(e.text)
        entered.set()
        await release.wait()
    first = asyncio.create_task(buffer.submit('a', event('first'), handle))
    await entered.wait()
    for n in range(100):
        await buffer.submit('a', event(f'item {n}'), handle, is_current=lambda: current)
    assert len(buffer.lanes['a'].pending) <= 3
    assert sum(len(row[0].text) for row in buffer.lanes['a'].pending) <= 30
    current = False
    release.set()
    await first
    assert received == ['first']


@pytest.mark.asyncio
async def test_other_speaker_does_not_wait_and_duplicate_pending_is_not_repeated():
    buffer = VoiceTurnBuffer(quiet_seconds=.02)
    received = []
    async def handle(e):
        received.append(e.text)
    first = asyncio.create_task(buffer.submit('a', event('hello'), handle))
    await asyncio.sleep(0)
    await buffer.submit('a', event('hello'), handle)
    await buffer.submit('b', event('other'), handle)
    await first
    assert sorted(received) == ['hello', 'other']


@pytest.mark.asyncio
async def test_overflow_does_not_execute_a_truncated_request():
    buffer = VoiceTurnBuffer(quiet_seconds=0, max_chars=30)
    entered, release = asyncio.Event(), asyncio.Event()
    received = []
    async def handle(e):
        received.append(e.text)
        entered.set()
        await release.wait()
    first = asyncio.create_task(buffer.submit('a', event('first'), handle))
    await entered.wait()
    await buffer.submit('a', event('delete all the files'), handle)
    await buffer.submit('a', event('but do not touch anything yet'), handle)
    release.set()
    await first
    assert received == ['first']
