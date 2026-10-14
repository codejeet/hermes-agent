"""Transient narrator failures must not silently drop requested spoken answers."""
import asyncio
import threading
import time
from unittest.mock import MagicMock

import httpx
import openai
import pytest

from gateway.voice_director import VoiceDirector
from tests.gateway.test_voice_director import response
from tests.gateway.test_voice_director_gateway import voice_config
from tests.gateway.test_voice_result_delivery import harness, drain


def api_error(status=None):
    request = httpx.Request('POST', 'https://provider.invalid/responses')
    if status is None:
        return openai.APIError('fixture stream failure', request=request, body=None)
    return openai.APIStatusError('fixture status', response=httpx.Response(status, request=request), body=None)


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [None, 500, 503])
async def test_summary_retries_transient_error_once_with_same_payload_and_remaining_budget(monkeypatch, status):
    calls = []
    def provider(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            time.sleep(.02)
            raise api_error(status)
        return response('{"spoken_text":"The movie is rated PG-13."}')
    monkeypatch.setattr('agent.auxiliary_client.call_llm', provider)
    d = VoiceDirector({'model': 'fixture', 'summary_timeout_ms': 1000, 'reasoning_effort': 'medium'})
    assert await d.summarize('The movie is rated PG-13.', request='What is its rating?') == 'The movie is rated PG-13.'
    assert len(calls) == 2
    assert calls[1]['messages'] == calls[0]['messages']
    assert 0 < calls[1]['timeout'] < calls[0]['timeout'] == 1
    assert calls[1]['reasoning_config']['effort'] == 'medium'


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [400, 401, 403, 404, 422, 429])
async def test_permanent_or_rate_limit_error_is_not_blindly_retried(monkeypatch, status):
    call = MagicMock(side_effect=api_error(status))
    monkeypatch.setattr('agent.auxiliary_client.call_llm', call)
    assert await VoiceDirector({'model': 'fixture'}).summarize('Answer') is None
    assert call.call_count == 1


@pytest.mark.asyncio
async def test_two_errors_stop_after_one_retry_and_route_does_not_retry(monkeypatch):
    call = MagicMock(side_effect=api_error())
    monkeypatch.setattr('agent.auxiliary_client.call_llm', call)
    d = VoiceDirector({'model': 'fixture'})
    assert await d.summarize('Answer') is None
    assert call.call_count == 2
    call.reset_mock()
    assert await d.route('hello', []) is None
    assert call.call_count == 1


@pytest.mark.asyncio
async def test_deliberate_silence_is_not_retried(monkeypatch):
    call = MagicMock(return_value=response('{"spoken_text":""}'))
    monkeypatch.setattr('agent.auxiliary_client.call_llm', call)
    assert await VoiceDirector({'model': 'fixture'}).summarize('Routine detail') == ''
    assert call.call_count == 1


@pytest.mark.asyncio
async def test_retry_cannot_extend_total_summary_deadline(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []
    def provider(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise api_error()
        entered.set()
        release.wait(2)
        return response('{"spoken_text":"Late."}')
    monkeypatch.setattr('agent.auxiliary_client.call_llm', provider)
    started = time.monotonic()
    try:
        d = VoiceDirector({'model': 'fixture', 'summary_timeout_ms': 300})
        assert await d.summarize('Answer') is None
        assert entered.is_set()
        assert time.monotonic() - started < .6
    finally:
        release.set()


@pytest.mark.asyncio
async def test_recovered_answer_reaches_real_gateway_tts_once(voice_config, monkeypatch, tmp_path):
    real_summary = VoiceDirector.summarize
    r, a, _, tts, _ = harness(monkeypatch, tmp_path)
    monkeypatch.setattr(VoiceDirector, 'summarize', real_summary)
    call = MagicMock(side_effect=[api_error(), response('{"spoken_text":"The movie is rated PG-13."}')])
    monkeypatch.setattr('agent.auxiliary_client.call_llm', call)
    r._run_voice_job.return_value = 'The movie is rated PG-13.'
    await r._handle_voice_channel_input(111, 42, 'computer what is the movie rating?')
    await drain(r)
    assert call.call_count == 2
    assert tts == ['The movie is rated PG-13.']
    assert a.play_in_voice_channel.await_count == 1
    assert a._send_with_retry.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['stop', 'mute', 'authorization', 'receiver'])
async def test_interruption_during_retry_does_not_resurrect_speech(voice_config, monkeypatch, tmp_path, change):
    real_summary = VoiceDirector.summarize
    r, a, _, tts, _ = harness(monkeypatch, tmp_path)
    monkeypatch.setattr(VoiceDirector, 'summarize', real_summary)
    entered, release = threading.Event(), threading.Event()
    calls = []
    def provider(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise api_error()
        entered.set()
        release.wait(2)
        return response('{"spoken_text":"The movie is rated PG-13."}')
    monkeypatch.setattr('agent.auxiliary_client.call_llm', provider)
    r._run_voice_job.return_value = 'The movie is rated PG-13.'
    await r._handle_voice_channel_input(111, 42, 'computer what is the movie rating?')
    try:
        async with asyncio.timeout(1):
            while not entered.is_set():
                await asyncio.sleep(.005)
        if change in {'stop', 'mute'}:
            await r._handle_voice_channel_input(111, 42, change)
        elif change == 'authorization':
            r._is_user_authorized = lambda source: False
        else:
            a._voice_receivers[111] = object()
    finally:
        release.set()
        await drain(r)
    assert not tts
    a.play_in_voice_channel.assert_not_awaited()
