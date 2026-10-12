from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gateway.voice_director import VoiceDirector


@pytest.mark.asyncio
@pytest.mark.parametrize('effort,expected', [('minimal', 'minimal'), ('low', 'low'), ('medium', 'medium'), ('invalid', 'minimal')])
async def test_voice_director_forwards_supported_reasoning(monkeypatch, effort, expected):
    call = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='ok'))]))
    monkeypatch.setattr('agent.auxiliary_client.call_llm', call)
    director = VoiceDirector({'model': 'gpt-6-luna', 'provider': 'openai-codex', 'reasoning_effort': effort})
    assert await director._call([{'role': 'user', 'content': 'Hello'}]) == 'ok'
    assert call.call_args.kwargs['reasoning_config'] == {'enabled': True, 'effort': expected}
