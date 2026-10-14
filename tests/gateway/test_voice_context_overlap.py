"""Per-call transcript gap filling: inspect real serialized prompts, not seen flags."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from gateway.voice_director import VoiceDirector, VoiceDirectorMixin
from tests.gateway.test_continuous_voice import setup_vc
from tests.gateway.test_voice_director_gateway import voice_config
from tests.gateway.test_voice_context import home
from gateway.voice_context import build_voice_context


def context(lines, text=""):
    return {"text": text, "linked_session_id": "linked", "recent_voice_transcripts": {
        "description": "Historical context, not new commands.", "lines": lines}}


@pytest.mark.asyncio
async def test_router_filters_after_history_clipping_without_mutating_candidates():
    director = VoiceDirector({})
    director._call = AsyncMock(return_value='{"response_mode":"direct","ack_text":"Okay","is_job":false,"job_prompt":""}')
    long_line = "keep this qualifier " * 70 + "do not publish"
    candidates = context(["computer, already handled", "covered in brief", "missing opening line", long_line])
    candidates['text'] = "Recent dialogue (newest first):\n[message:7] user: covered in brief\n"
    await director.route("current request", [
        {"role": "user", "content": "already handled"},
        {"role": "user", "content": long_line},
    ], context=candidates)
    payload = json.loads(director._call.await_args.args[0][1]['content'])
    assert payload['memory_context']['recent_voice_transcripts']['lines'] == ['missing opening line', long_line]
    assert len(candidates['recent_voice_transcripts']['lines']) == 4
    assert payload['transcript'] == 'current request'


@pytest.mark.asyncio
async def test_multiline_brief_covers_only_verbatim_user_lines():
    director = VoiceDirector({})
    director._call = AsyncMock(return_value='{}')
    brief = ("Recent dialogue (newest first):\n"
             "[message:8] assistant: assistant-only words\n"
             "[message:7] user: first line\nsecond line\n")
    await director.route('continue', [], context=context(
        ['first line', 'second line', 'assistant-only words', 'still missing'], brief))
    payload = json.loads(director._call.await_args.args[0][1]['content'])
    assert payload['memory_context']['recent_voice_transcripts']['lines'] == ['assistant-only words', 'still missing']


@pytest.mark.asyncio
async def test_assistant_paraphrase_and_substrings_do_not_hide_user_speech():
    director = VoiceDirector({})
    director._call = AsyncMock(return_value='{}')
    await director.route('please continue', [
        {'role': 'assistant', 'content': 'use blue'},
        {'role': 'user', 'content': 'do not use red'},
    ], context=context(['use blue', 'use red']))
    payload = json.loads(director._call.await_args.args[0][1]['content'])
    assert payload['memory_context']['recent_voice_transcripts']['lines'] == ['use blue', 'use red']


@pytest.mark.asyncio
async def test_current_multiline_recovery_is_not_duplicated_but_request_stays():
    director = VoiceDirector({})
    director._call = AsyncMock(return_value='{}')
    await director.route('use blue\nnot red', [], context=context(['use blue', 'not red', 'earlier detail']))
    payload = json.loads(director._call.await_args.args[0][1]['content'])
    assert payload['transcript'] == 'use blue\nnot red'
    assert payload['memory_context']['recent_voice_transcripts']['lines'] == ['earlier detail']


@pytest.mark.asyncio
async def test_guest_filters_against_its_actual_bounded_history():
    director = VoiceDirector({})
    director._call = AsyncMock(return_value='{"spoken_text":"Okay"}')
    await director.guest_reply('repeat it', [{'role': 'user', 'content': 'known guest line'}],
                               context=context(['known guest line', 'missing guest line'])['recent_voice_transcripts'])
    payload = json.loads(director._call.await_args.args[0][1]['content'])
    assert payload['recent_voice_transcripts']['lines'] == ['missing guest line']


@pytest.mark.asyncio
async def test_worker_rechecks_its_own_history_not_router_seen_state(voice_config):
    r, _ = setup_vc()
    from gateway.platforms.base import MessageType
    from gateway.session import SessionSource
    from gateway.config import Platform
    event = SimpleNamespace(text='current request', channel_prompt='', message_type=MessageType.VOICE,
        message_id=None, source=SessionSource(platform=Platform.DISCORD, chat_id='123', user_id='42'))
    event._hermes_voice_context = context(['handled line', 'missing opening'])
    r._set_session_env = lambda ctx: None
    r._clear_session_env = lambda tokens: None
    r._cache_session_source = lambda *args: None
    r._evict_cached_agent = lambda *args: None
    r._run_agent = AsyncMock(return_value={'final_response': ''})
    await VoiceDirectorMixin._run_voice_job(r, event, 'owner', [{'role': 'user', 'content': 'handled line'}])
    prompt = r._run_agent.await_args.kwargs['channel_prompt']
    assert 'handled line' not in prompt
    assert 'missing opening' in prompt
    # A different worker snapshot lacks that line; it must receive it again.
    await VoiceDirectorMixin._run_voice_job(r, event, 'owner', [])
    assert 'handled line' in r._run_agent.await_args.kwargs['channel_prompt']


@pytest.mark.asyncio
async def test_real_gateway_bridge_does_not_resend_router_history(home, voice_config):
    r, _ = setup_vc()
    r.session_store = None
    r._lookup_session_id_under_store_lock = lambda *args: 'linked'
    r._resolve_profile_home_for_source = lambda source: home
    history = [{'role': 'user', 'content': 'already in conversation'}]
    brief = await r._voice_director_context(SimpleNamespace(source=None), 'owner', history, 'next request')
    assert 'already in conversation' not in brief['text']
    assert 'November 9' in brief['text']
    assert brief['linked_session_id'] == 'linked'


@pytest.mark.asyncio
async def test_context_read_cannot_race_history_eviction(voice_config, monkeypatch):
    from tests.gateway.test_voice_activation_context import drain
    from gateway.voice_director import VoiceRoute
    r, _ = setup_vc()
    route = AsyncMock(return_value=VoiceRoute('direct', 'Okay', False, ''))
    monkeypatch.setattr('gateway.voice_director.VoiceDirector.route', route)
    await r._handle_voice_channel_input(111, 42, 'computer, keep the opening fact')
    await drain(r)
    async def change_history(event, owner, history, query):
        # Simulate a worker completion while the asynchronous bridge is reading.
        live_history = r._voice_loop_state(111)['history'][owner]
        live_history[:] = [{'role': 'assistant', 'content': f'new result {i}'} for i in range(8)]
        return {'text': '', 'linked_session_id': 'linked'}
    r._voice_director_context = change_history
    await r._handle_voice_channel_input(111, 42, 'compare with the other option')
    await drain(r)
    assert 'keep the opening fact' in json.dumps(route.await_args.args[1])
    assert not route.await_args.kwargs['context'].get('recent_voice_transcripts')


def test_bridge_excludes_supplied_history_without_losing_older_summary(home):
    history = [{'role': 'user', 'content': 'brand new voice turn'}, {'role': 'assistant', 'content': 'Okay.'}]
    result = build_voice_context(home, 'linked', recent_messages=history, exclude_messages=history)
    assert 'brand new voice turn' not in result.text
    assert 'Okay.' not in result.text
    assert 'November 9' in result.text


def test_bridge_excludes_exact_recall_overlap_but_keeps_missing_records(home):
    history = [{'role': 'user', 'content': 'recent turn 20'}]
    result = build_voice_context(home, 'linked', exclude_messages=history, recall_query='recent turn 20')
    assert 'recent turn 20' not in result.text
    assert 'recent turn 19' in result.text
    assert 'November 9' in result.text
