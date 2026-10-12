"""Exercise the real gateway agent-construction/executor/callback wiring."""
import importlib
import sys
import types

import pytest

from gateway.config import Platform
from gateway.session import SessionSource
from gateway.voice_jobs import VoiceJobOwner, VoiceJobRegistry
from tests.gateway.test_run_progress_topics import ProgressCaptureAdapter, _make_runner


@pytest.mark.asyncio
async def test_normal_run_agent_hooks_attached_voice_job_only(monkeypatch, tmp_path):
    import yaml
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"display": {"tool_progress": "off", "thinking_progress": False}}))
    adapter = ProgressCaptureAdapter(platform=Platform.DISCORD)
    runner = _make_runner(adapter)
    source = SessionSource(platform=Platform.DISCORD, chat_id="room", user_id="alice", scope_id="guild")
    registry = runner._voice_job_registry = VoiceJobRegistry()
    monkeypatch.setattr(runner, "_resolve_profile_home_for_source", lambda s: tmp_path)
    who = VoiceJobOwner.from_source(source, profile=str(tmp_path))
    job = registry.create(who, "Find options")
    registry.attach_key(who, job["id"], "voicejob:test")
    seen = []

    class Agent:
        def __init__(self, **kwargs):
            self.tools = []

        def run_conversation(self, message, conversation_history=None, task_id=None):
            observed = registry.checkin(who, job["id"])
            seen.append(observed["status"])
            if task_id == "voice-job":
                assert observed["status"] == "running"
                assert self.tool_start_callback is not None
                self.tool_start_callback("id1", "web_search", {"query": "PRIVATE ARG"})
                self.tool_complete_callback("id1", "web_search", {}, '{"success":true,"content":"RAW PRIVATE RESULT","reasoning_delta":"HIDDEN"}')
                self.interim_assistant_callback("Found two vendors, now checking limits.", already_streamed=False)
                assert registry.checkin(who, job["id"])["current_action"] == "Found two vendors, now checking limits."
            else:
                assert getattr(self, "tool_complete_callback", None) is None
            return {"final_response": "Both vendors checked.", "messages": [], "api_calls": 1}

    fake = types.ModuleType("run_agent")
    fake.AIAgent = Agent
    monkeypatch.setitem(sys.modules, "run_agent", fake)
    gateway = importlib.import_module("gateway.run")
    monkeypatch.setattr(gateway, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "test"})
    result = await runner._run_agent(message="Find options", context_prompt="", history=[], source=source,
                                     session_id="voice-job", session_key="voicejob:test")
    assert result["final_response"] == "Both vendors checked."
    snapshot = registry.checkin(who, job["id"])
    assert snapshot["status"] == "completed"
    assert {e["kind"] for e in snapshot["events"]} >= {"running", "tool_started", "tool_completed", "commentary", "completed"}
    assert "PRIVATE" not in str(snapshot) and "HIDDEN" not in str(snapshot)
    await runner._run_agent(message="Ordinary", context_prompt="", history=[], source=source,
                            session_id="ordinary", session_key="normal-key")
    assert seen == ["running", "completed"]
    assert registry.checkin(who, job["id"]) == snapshot
