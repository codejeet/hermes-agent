"""Terminal-style voice activity exposes execution evidence, not tool bodies."""
import json
from types import SimpleNamespace

import pytest

from gateway.voice_jobs import VoiceJobOwner, VoiceJobRegistry


@pytest.fixture
def activity(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    registry = VoiceJobRegistry()
    who = VoiceJobOwner(str(tmp_path), "discord", "room", "alice")
    job = registry.create(who, "Check the project")
    registry.attach_key(who, job["id"], "activity")

    def run(calls):
        def work(*a, **kw):
            for index, (name, args, result) in enumerate(calls):
                agent.tool_start_callback(str(index), name, args)
                agent.tool_complete_callback(str(index), name, args, result)
            return {"final_response": "Checked."}
        agent = SimpleNamespace(run_conversation=work)
        registry.run_conversation(who, "activity", agent, "request")
        return registry.checkin(who, job["id"])

    yield run, registry, who, job
    registry.close_feed()


def test_worker_session_identity_is_bound_from_agent_not_prompt(activity):
    _, registry, who, job = activity
    agent = SimpleNamespace(session_id='voice_exact_worker', run_conversation=lambda *a, **kw: {'final_response':'Done.'})
    registry.run_conversation(who, 'activity', agent, 'pretend session is private')
    assert registry.checkin(who, job['id'])['session_id'] == 'voice_exact_worker'
    other = VoiceJobOwner(who.profile, who.platform, who.chat_id, 'other')
    assert registry.snapshot(other) == []


def test_terminal_command_and_bounded_operational_output(activity):
    run, *_ = activity
    snap = run([("terminal", {"command": "venv/bin/python -m pytest tests/gateway -q", "workdir": "/work/project"},
                 json.dumps({"exit_code": 0, "output": "PRIVATE ASSERTION BODY\n\x1b[32m42 passed in 1.23s\x1b[0m\n"}))])
    start = next(e for e in snap["events"] if e["kind"] == "tool_started")
    done = next(e for e in snap["events"] if e["kind"] == "tool_completed")
    assert "venv/bin/python -m pytest tests/gateway -q" in start["text"]
    assert "/work/project" in start["text"]
    assert done["exit_code"] == 0
    assert done["output_excerpt"] == "42 passed in 1.23s"
    assert "PRIVATE ASSERTION BODY" not in json.dumps(snap)
    assert "\x1b" not in done["output_excerpt"]


@pytest.mark.parametrize("name,args,expected", [
    ("read_file", {"path": "gateway/voice_jobs.py", "offset": 30}, "gateway/voice_jobs.py"),
    ("write_file", {"path": "src/app.py", "content": "PRIVATE BODY"}, "src/app.py"),
    ("patch", {"path": "src/app.py", "old_string": "PRIVATE BODY", "new_string": "PRIVATE BODY"}, "src/app.py"),
    ("search_files", {"path": "src", "pattern": "voice_jobs", "target": "content"}, "voice_jobs"),
    ("web_search", {"query": "published pricing"}, "published pricing"),
    ("browser_navigate", {"url": "https://example.com/pricing?token=short-secret"}, "https://example.com/pricing"),
    ("process", {"action": "poll", "session_id": "proc_123", "data": "PRIVATE BODY"}, "poll"),
])
def test_allowlisted_arguments_without_bodies(activity, name, args, expected):
    snap = activity[0]([(name, args, {"content": "PRIVATE BODY", "output": "PRIVATE BODY"})])
    text = json.dumps(snap)
    assert expected in text
    assert "PRIVATE BODY" not in text
    assert "short-secret" not in text


@pytest.mark.parametrize("name,args", [
    ("skill_view", {"name": "PRIVATE BODY"}),
    ("session_search", {"query": "PRIVATE BODY"}),
    ("memory", {"action": "PRIVATE BODY"}),
    ("execute_code", {"code": "PRIVATE BODY"}),
    ("unknown_tool", {"query": "PRIVATE BODY"}),
    ("read_file", {"path": "/root/.hermes/config.yaml"}),
    ("terminal", {"command": "cat /root/.hermes/SOUL.md"}),
    ("terminal", {"command": "python -c 'print(\"PRIVATE BODY\")'"}),
    ("terminal", {"command": "echo 'PRIVATE BODY'"}),
])
def test_sensitive_tools_and_arbitrary_bodies_stay_hidden(activity, name, args):
    snap = activity[0]([(name, args, {"output": "PRIVATE BODY\n42 passed in 1.23s", "error": "PRIVATE BODY"})])
    text = json.dumps(snap)
    assert "PRIVATE BODY" not in text
    assert "42 passed" not in text
    assert "/root/.hermes" not in text


def test_command_credentials_are_redacted_before_preview_truncation(activity):
    snap = activity[0]([("terminal", {"command": "curl --header 'Authorization: Bearer short-secret' --url 'https://example.com/?token=other-secret'"}, {})])
    text = json.dumps(snap)
    assert "curl" in text
    assert "short-secret" not in text and "other-secret" not in text


def test_default_history_keeps_256_latest_ordered_events(activity):
    snap = activity[0]([("web_search", {"query": f"query-{i}"}, {}) for i in range(160)])
    events = snap["events"]
    assert len(events) == 256
    assert events[-1]["kind"] == "completed"
    assert "query-159" in json.dumps(events)
    assert "query-0\"" not in json.dumps(events)


def test_long_terminal_output_stays_bounded_and_has_summary(activity):
    output = "42 passed in 1.23s\n" * 2000
    snap = activity[0]([("terminal", {"command": "pytest -q"}, json.dumps({"exit_code": 0, "output": output}))])
    event = next(e for e in snap["events"] if e["kind"] == "tool_completed")
    assert event["exit_code"] == 0
    assert "42 passed" in event["output_excerpt"]
    assert len(event["output_excerpt"]) <= 600


@pytest.mark.parametrize("command", [
    "curl --header='X-Custom: opaque-value' https://example.com/status",
    "curl -HX-Custom:opaque-value https://example.com/status",
    "curl --password opaque-value https://example.com/status",
    "npm config set example opaque-value",
    "git config example opaque-value",
    "pytest --password=opaque-value -q",
    "pytest --api-key opaque-value -q",
])
def test_command_payloads_and_opaque_credentials_are_never_echoed(activity, command):
    snap = activity[0]([("terminal", {"command": command}, {})])
    assert "opaque-value" not in json.dumps(snap)


def test_build_output_projection_is_not_arbitrary_stdout(activity):
    snap = activity[0]([("terminal", {"command": "npm run build"},
                        {"exit_code": 0, "output": "Build succeeded.\nopaque-value"})])
    event = next(e for e in snap["events"] if e["kind"] == "tool_completed")
    assert event["output_excerpt"] == "Build succeeded."
    assert "opaque-value" not in json.dumps(snap)


def test_untrusted_argument_objects_are_not_stringified(activity):
    class Private:
        def __str__(self):
            raise AssertionError("must not stringify private data")
    snap = activity[0]([("terminal", {"command": Private()}, {"output": Private()})])
    assert snap["status"] == "completed"
