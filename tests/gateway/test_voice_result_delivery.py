"""Worker results are new, relevant utterances, not revivals of old speech.

Real gateway input/reply and adapter generation/mixer paths; provider/TTS are
isolated. Event barriers establish ordering, never a live-call hearing claim.
"""
import asyncio
import json
import threading
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.run import GatewayRunner
from gateway.voice_director import VoiceDirector, VoiceRoute, current_voice_output_guard
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config, event, runner
from tests.gateway.test_voice_media_ducking import ready_adapter, pcm, until


async def drain(r):
    async with asyncio.timeout(3):
        while r._background_tasks:
            await asyncio.gather(*r._background_tasks)


def harness(monkeypatch, tmp_path):
    r, _ = setup_vc()
    a, mixer = ready_adapter(monkeypatch)
    a._voice_text_channels = {111: 123}
    a._client.get_channel.return_value = None
    a._send_with_retry = AsyncMock(return_value=SendResult(success=True))
    receiver = a._voice_receivers[111]
    receiver._vc = a._voice_clients[111]
    receiver._running = True
    r.adapters = {Platform.DISCORD: a}
    # Exercise the actual gateway TTS guard, not an AsyncMock replacement.
    r._send_voice_reply = GatewayRunner._send_voice_reply.__get__(r)
    tts_calls = []
    def tts(**kw):
        tts_calls.append(kw['text'])
        import uuid
        path = tmp_path / (uuid.uuid4().hex + '.mp3')
        path.write_bytes(b'fixture')
        return json.dumps({'success': True, 'file_path': str(path)})
    monkeypatch.setattr('tools.tts_tool.text_to_speech_tool', tts)
    a.play_in_voice_channel = AsyncMock(return_value=True)
    monkeypatch.setattr(VoiceDirector, 'route', AsyncMock(return_value=VoiceRoute('work', '', True, '')))
    summary = AsyncMock(return_value="I've updated the GHL routing.")
    monkeypatch.setattr(VoiceDirector, 'summarize', summary)
    return r, a, mixer, tts_calls, summary


@pytest.mark.asyncio
async def test_result_survives_earlier_real_speech_interruption(voice_config, monkeypatch, tmp_path):
    r, a, mixer, tts, summary = harness(monkeypatch, tmp_path)
    entered, release = asyncio.Event(), asyncio.Event()
    captured = {}
    async def work(e, *args):
        captured.update(event=e, guard=current_voice_output_guard())
        entered.set()
        await release.wait()
        return 'GHL routing updated. Technical detail stays in chat.'
    r._run_voice_job = work
    await r._handle_voice_channel_input(111, 42, 'computer update the GHL routing')
    await entered.wait()
    old_guard = captured['event']._hermes_voice_audio_live
    mixer.play_media(pcm(1000, 100))
    mixer.play_speech(pcm(1000, 100))
    a._on_voice_activity(111, a._voice_receivers[111], 42)
    assert not old_guard() and captured['guard']()
    assert mixer.media_active and a.voice_audio_generation(111) == 0
    release.set()
    await drain(r)
    summary.assert_awaited_once()
    assert tts == ["I've updated the GHL routing."]
    assert a.play_in_voice_channel.await_count == 1
    assert not old_guard()  # refreshing the result must not revive the old ack
    assert captured['event']._hermes_voice_audio_live is old_guard
    assert a._send_with_retry.await_args.kwargs['content'].startswith('GHL routing updated')


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['stop', 'mute', 'reconnect', 'authorization', 'barge_in'])
async def test_change_during_summary_suppresses_new_result(voice_config, monkeypatch, tmp_path, change):
    r, a, mixer, tts, _ = harness(monkeypatch, tmp_path)
    entered, release = asyncio.Event(), asyncio.Event()
    async def summarize(*args, **kwargs):
        entered.set()
        await release.wait()
        return 'The requested change is done.'
    monkeypatch.setattr(VoiceDirector, 'summarize', summarize)
    await r._handle_voice_channel_input(111, 42, 'computer update GHL')
    await asyncio.wait_for(entered.wait(), 2)
    if change in {'stop', 'mute'}:
        await r._handle_voice_channel_input(111, 42, change)
        await r._handle_voice_channel_input(111, 42, 'unmute')
    elif change == 'reconnect':
        a._voice_receivers[111] = object()
    elif change == 'authorization':
        r._is_user_authorized = lambda source: False
    else:
        mixer.play_media(pcm(1000, 100))
        mixer.play_speech(pcm(1000, 100))
        a._on_voice_activity(111, a._voice_receivers[111], 42)
        assert mixer.media_active
    release.set()
    await drain(r)
    assert not tts
    a.play_in_voice_channel.assert_not_awaited()
    assert a._send_with_retry.await_count == 1  # public result retained


@pytest.mark.asyncio
async def test_new_result_barge_in_during_actual_tts(voice_config, monkeypatch, tmp_path):
    r, a, mixer, tts, _ = harness(monkeypatch, tmp_path)
    entered, release = threading.Event(), threading.Event()
    def blocked_tts(**kwargs):
        entered.set()
        assert release.wait(3)
        path = tmp_path / 'blocked.mp3'
        path.write_bytes(b'fixture')
        return json.dumps({'success': True, 'file_path': str(path)})
    monkeypatch.setattr('tools.tts_tool.text_to_speech_tool', blocked_tts)
    await r._handle_voice_channel_input(111, 42, 'computer update GHL')
    try:
        await until(entered.is_set)
        mixer.play_media(pcm(1000, 100))
        mixer.play_speech(pcm(1000, 100))
        a._on_voice_activity(111, a._voice_receivers[111], 42)
    finally:
        release.set()
    await drain(r)
    a.play_in_voice_channel.assert_not_awaited()
    assert mixer.media_active
    assert not (tmp_path / 'blocked.mp3').exists()


@pytest.mark.asyncio
@pytest.mark.parametrize('answer', [None, ''])
async def test_narrator_failure_or_silence_never_reads_raw_final(voice_config, monkeypatch, tmp_path, answer):
    r, a, _, tts, summary = harness(monkeypatch, tmp_path)
    summary.return_value = answer
    r._run_voice_job.return_value = 'TECHNICAL FINAL: /private/path command arguments and detailed progress'
    await r._handle_voice_channel_input(111, 42, 'computer update GHL')
    await drain(r)
    assert not tts
    assert 'TECHNICAL FINAL' in a._send_with_retry.await_args.kwargs['content']


@pytest.mark.asyncio
async def test_narration_gets_original_request_and_current_public_conversation(voice_config, monkeypatch, tmp_path):
    r, a, _, _, summary = harness(monkeypatch, tmp_path)
    entered, release = asyncio.Event(), asyncio.Event()
    async def work(*args):
        entered.set()
        await release.wait()
        return 'Routing is updated.'
    r._run_voice_job = work
    await r._handle_voice_channel_input(111, 42, 'computer update GHL routing')
    await entered.wait()
    monkeypatch.setattr(VoiceDirector, 'route', AsyncMock(return_value=VoiceRoute('direct', 'Understood.', False, '')))
    await r._handle_voice_channel_input(111, 42, 'computer only tell me the outcome, not the commands')
    release.set()
    await drain(r)
    kw = summary.await_args.kwargs
    assert kw['request'] == 'update GHL routing'
    assert any('only tell me the outcome' in m['content'] for m in kw['history'])
    # The pending result itself is not evidence it was already announced.
    assert all(m['content'] != 'Routing is updated.' for m in kw['history'])


@pytest.mark.asyncio
async def test_summary_relevance_contract_and_public_context_bounds():
    d = VoiceDirector({'model': 'test'})
    d._call = AsyncMock(return_value='{"spoken_text":""}')
    history = [{'role': 'user', 'content': 'x' * 3000}] * 20 + [
        {'role': 'assistant', 'content': 'I already told you the routing is updated.', 'reasoning': 'HIDDEN'},
        {'role': 'tool', 'content': 'TOOL_SECRET'},
        {'role': 'assistant', 'tool_calls': [{'name': 'private'}], 'content': 'CALL_SECRET'},
    ]
    assert await d.summarize('Routine technical progress.', request='Update GHL.', history=history) == ''
    messages = d._call.await_args.args[0]
    payload = json.loads(messages[-1]['content'])
    assert payload['request'] == 'Update GHL.'
    assert payload['public_result'] == 'Routine technical progress.'
    assert len(payload['recent_conversation']) <= 8
    assert sum(len(m['content']) for m in payload['recent_conversation']) <= 6000
    assert all(secret not in str(messages) for secret in ['HIDDEN', 'TOOL_SECRET', 'CALL_SECRET'])
    prompt = messages[0]['content'].lower()
    for rule in ['unrelated', 'duplicate', 'routine technical progress', 'blockers', 'decisions', 'first person']:
        assert rule in prompt


@pytest.mark.asyncio
async def test_attachment_narrator_failure_also_stays_silent(voice_config, monkeypatch):
    r, _ = runner()
    e = event('check the setup')
    e._hermes_voice_director = True
    monkeypatch.setattr(VoiceDirector, 'summarize', AsyncMock(return_value=None))
    await r._voice_director_final(e, 'RAW TECHNICAL FINAL', [], 'sk', 1)
    r._send_voice_reply.assert_not_awaited()


@pytest.mark.asyncio
async def test_result_interrupted_while_text_send_waits_stays_silent(voice_config, monkeypatch, tmp_path):
    r, a, mixer, tts, summary = harness(monkeypatch, tmp_path)
    entered, release = asyncio.Event(), asyncio.Event()
    async def send(**kwargs):
        entered.set()
        await release.wait()
        return SendResult(success=True)
    a._send_with_retry = AsyncMock(side_effect=send)
    await r._handle_voice_channel_input(111, 42, 'computer update GHL')
    await asyncio.wait_for(entered.wait(), 2)
    mixer.play_speech(pcm(1000, 100))
    a._on_voice_activity(111, a._voice_receivers[111], 42)
    release.set()
    await drain(r)
    assert not tts
    summary.assert_not_awaited()
    a._send_with_retry.assert_awaited_once()


@pytest.mark.asyncio
async def test_real_result_playback_barge_in_preserves_media_and_work(voice_config, monkeypatch, tmp_path):
    r, a, mixer, tts, _ = harness(monkeypatch, tmp_path)
    from plugins.platforms.discord.adapter import DiscordAdapter
    a.play_in_voice_channel = DiscordAdapter.play_in_voice_channel.__get__(a)
    mixer.play_media(pcm(1000, 500))
    await r._handle_voice_channel_input(111, 42, 'computer update GHL')
    await until(lambda: mixer.speech_active)
    registry = r._voice_job_registry
    e = r._run_voice_job.await_args.args[0]
    _, owner = r._voice_jobs_for(e)
    assert registry.checkin(owner, e._hermes_voice_job_id)['status'] == 'completed'
    a._on_voice_activity(111, a._voice_receivers[111], 42)
    assert not mixer.speech_active
    await drain(r)
    assert mixer.media_active and a.voice_audio_generation(111) == 0
    assert len(tts) == 1
    assert a._send_with_retry.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['stop', 'mute', 'reconnect', 'authorization', 'all_audio'])
async def test_original_output_guard_still_fences_work_result(voice_config, monkeypatch, tmp_path, change):
    r, a, _, tts, summary = harness(monkeypatch, tmp_path)
    entered, release = asyncio.Event(), asyncio.Event()
    capture = {}
    async def work(e, *args):
        capture['guard'] = current_voice_output_guard()
        entered.set()
        await release.wait()
        return 'Work completed despite silence.'
    r._run_voice_job = work
    await r._handle_voice_channel_input(111, 42, 'computer update GHL')
    await entered.wait()
    if change in {'stop', 'mute'}:
        await r._handle_voice_channel_input(111, 42, change)
        await r._handle_voice_channel_input(111, 42, 'unmute')
    elif change == 'reconnect':
        a._voice_receivers[111] = object()
    elif change == 'authorization':
        r._is_user_authorized = lambda source: False
    else:
        a.stop_voice_audio(111)
    if change != 'authorization':
        assert not capture['guard']()
    release.set()
    await drain(r)
    summary.assert_not_awaited()
    assert not tts
    assert a._send_with_retry.await_count == (0 if change == 'authorization' else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize('raw', ['not json', '{"spoken_text":false}', '{"spoken_text":"a","extra":1}', '{"spoken_text":"a","spoken_text":"b"}', '{"spoken_text":"' + 'x' * 1601 + '"}'])
async def test_invalid_narration_fails_closed(raw):
    director = VoiceDirector({'model': 'test'})
    director._call = AsyncMock(return_value=raw)
    assert await director.summarize('Public result', request='Original request', history=[]) is None
