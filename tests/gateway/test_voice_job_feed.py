"""Real registry callbacks -> atomic files -> independent owner-scoped reader."""
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest

from gateway.voice_job_feed import read_feed, owner_scope_hash
from gateway.voice_jobs import VoiceJobOwner, VoiceJobRegistry


OWNER = VoiceJobOwner("main", "discord", "room", "alice", scope_id="guild")


def eventually(predicate):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError("feed did not converge")


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    reg = VoiceJobRegistry()
    yield reg
    reg.close_feed()


def feed_job(home, status):
    data = read_feed(home, OWNER)
    return data if data["jobs"] and data["jobs"][0]["status"] == status else None


def test_missing_feed_is_awaiting_activation_without_creating_files(tmp_path):
    assert read_feed(tmp_path, OWNER) == {
        "mode": "awaiting_activation", "updated_at": None, "jobs": []}
    assert not (tmp_path / "voice-job-feed").exists()


def test_registry_worker_events_are_live_safe_and_terminal(tmp_path, registry):
    job = registry.create(OWNER, "Check API_KEY=super-secret-value")
    registry.attach_key(OWNER, job["id"], "PRIVATE_EXECUTION_KEY")
    eventually(lambda: feed_job(tmp_path, "queued"))
    release = threading.Event()
    agent = SimpleNamespace(tool_start_callback=None, tool_complete_callback=None,
                            interim_assistant_callback=None)

    def work(*args, **kwargs):
        agent.interim_assistant_callback("Comparing providers API_KEY=super-secret-value")
        agent.interim_assistant_callback("<think>HIDDEN_REASONING</think>")
        agent.tool_start_callback("test", "terminal", {"command": "pytest tests/gateway -q"})
        agent.tool_complete_callback("test", "terminal", {"command": "pytest tests/gateway -q"},
                                     {"exit_code": 0, "output": "RAW_RESULT\n42 passed in 1.23s"})
        agent.tool_start_callback("id", "read_file", {"path": "/root/.hermes/auth.json"})
        agent.tool_complete_callback("id", "read_file", {"path": "/root/.hermes/auth.json"},
                                     {"success": True, "content": "RAW_RESULT"})
        assert release.wait(5)
        return {"final_response": "Finished API_KEY=super-secret-value", "reasoning": "HIDDEN_FINAL"}

    agent.run_conversation = work
    worker = threading.Thread(target=registry.run_conversation,
                              args=(OWNER, "PRIVATE_EXECUTION_KEY", agent, "SYSTEM_PROMPT"))
    worker.start()
    try:
        def tool_returned():
            data = feed_job(tmp_path, "running")
            return data if data and data["jobs"][0]["current_action"] == "read_file returned." else None
        live = eventually(tool_returned)
        assert live["mode"] == "live"
        assert live["jobs"][0]["current_action"] == "read_file returned."
        assert any(e["kind"] == "tool_completed" for e in live["jobs"][0]["events"])
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    final = eventually(lambda: feed_job(tmp_path, "completed"))
    assert final["jobs"] == registry.snapshot(OWNER)
    assert final["jobs"][0]["current_action"] == ""
    assert final["jobs"][0]["events"][-1]["kind"] == "completed"
    assert any("pytest tests/gateway -q" in event["text"] for event in final["jobs"][0]["events"])
    assert any(event.get("output_excerpt") == "42 passed in 1.23s" for event in final["jobs"][0]["events"])
    directory = tmp_path / "voice-job-feed"
    assert directory.stat().st_mode & 0o777 == 0o700
    text = "".join(p.read_text() for p in directory.glob("*.json"))
    for secret in ("PRIVATE_EXECUTION_KEY", "/root/.hermes/auth.json", "RAW_RESULT", "HIDDEN_REASONING",
                   "HIDDEN_FINAL", "SYSTEM_PROMPT", "super-secret-value"):
        assert secret not in text
    for path in directory.glob("*.json"):
        assert path.stat().st_mode & 0o777 == 0o600
    payload = json.loads((directory / (owner_scope_hash(OWNER) + ".json")).read_text())
    assert payload["pid"] == os.getpid()
    assert payload["registry_instance_id"]
    assert payload["owner_scope_hash"] == owner_scope_hash(OWNER)
    assert payload["generated_at"] == final["updated_at"]


@pytest.mark.parametrize("field", [f.name for f in fields(VoiceJobOwner)])
def test_exact_owner_is_required_including_all_alternate_scope_fields(tmp_path, registry, field):
    registry.create(OWNER, "Only Alice may read this")
    eventually(lambda: feed_job(tmp_path, "queued"))
    outsider = replace(OWNER, **{field: "other"})
    assert read_feed(tmp_path, outsider)["jobs"] == []
    assert owner_scope_hash(outsider) != owner_scope_hash(OWNER)
    # Even a file copied into the outsider's path cannot cross scopes.
    directory = tmp_path / "voice-job-feed"
    (directory / (owner_scope_hash(outsider) + ".json")).write_bytes(
        (directory / (owner_scope_hash(OWNER) + ".json")).read_bytes())
    assert read_feed(tmp_path, outsider)["jobs"] == []


def test_broken_disk_does_not_break_jobs_then_recovers(tmp_path, registry):
    directory = tmp_path / "voice-job-feed"
    directory.write_text("not a directory")
    job = registry.create(OWNER, "work without dashboard")
    assert registry.finish(OWNER, job["id"], "completed", summary="Done")
    assert registry.checkin(OWNER, job["id"])["status"] == "completed"
    assert read_feed(tmp_path, OWNER)["mode"] == "offline"
    directory.unlink()
    registry.update_summary(OWNER, registry.create(OWNER, "retry")["id"], finding="Ready")
    eventually(lambda: feed_job(tmp_path, "queued"))


def test_stopped_registry_and_old_instance_never_report_running(tmp_path, registry):
    registry.create(OWNER, "old process job")
    eventually(lambda: feed_job(tmp_path, "queued"))
    registry.close_feed()
    offline = read_feed(tmp_path, OWNER)
    assert offline["mode"] == "offline"
    assert offline["jobs"][0]["status"] == "offline"
    assert offline["jobs"][0]["previous_status"] == "queued"
    replacement = VoiceJobRegistry()
    try:
        replacement.create(replace(OWNER, user_id="bob"), "new instance")
        eventually(lambda: read_feed(tmp_path, replace(OWNER, user_id="bob"))["mode"] == "live")
        assert read_feed(tmp_path, OWNER)["mode"] == "offline"
        assert read_feed(tmp_path, OWNER)["jobs"][0]["status"] == "offline"
    finally:
        replacement.close_feed()


def test_process_identity_and_heartbeat_fail_closed(tmp_path, registry):
    registry.create(OWNER, "job")
    eventually(lambda: feed_job(tmp_path, "queued"))
    path = tmp_path / "voice-job-feed" / "publisher.json"
    original = json.loads(path.read_text())
    for update in ({"pid": 999999999}, {"process_identity": "different-start-time"},
                   {"generated_at": time.time() - 60}):
        path.write_text(json.dumps({**original, **update}))
        result = read_feed(tmp_path, OWNER)
        assert result["mode"] == "offline"
        assert result["jobs"][0]["status"] == "offline"


def test_corrupt_feed_is_unavailable_without_exposing_file_contents(tmp_path):
    directory = tmp_path / "voice-job-feed"
    directory.mkdir()
    (directory / (owner_scope_hash(OWNER) + ".json")).write_text("PRIVATE_BROKEN_PAYLOAD")
    result = read_feed(tmp_path, OWNER)
    assert result["mode"] == "offline"
    assert result["jobs"] == []
    assert "PRIVATE_BROKEN_PAYLOAD" not in json.dumps(result)


def test_slow_disk_never_blocks_event_callbacks(tmp_path, registry, monkeypatch):
    import gateway.voice_job_feed as module
    entered, release = threading.Event(), threading.Event()
    real_write = module._atomic_write

    def slow_write(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return real_write(*args, **kwargs)

    monkeypatch.setattr(module, "_atomic_write", slow_write)
    job = registry.create(OWNER, "slow disk")
    assert entered.wait(5)
    done = threading.Event()

    def events():
        for _ in range(1000):
            registry.update_summary(OWNER, job["id"], current_action="Working")
        registry.finish(OWNER, job["id"], "completed")
        done.set()

    worker = threading.Thread(target=events)
    worker.start()
    try:
        assert done.wait(3), "callbacks blocked behind disk IO"
    finally:
        release.set()
        worker.join(5)
    eventually(lambda: feed_job(tmp_path, "completed"))


def test_reader_expires_terminal_jobs_without_new_events(tmp_path, registry, monkeypatch):
    import gateway.voice_job_feed as module
    job = registry.create(OWNER, "done")
    registry.finish(OWNER, job["id"], "completed")
    data = eventually(lambda: feed_job(tmp_path, "completed"))
    monkeypatch.setattr(module.time, "time", lambda: data["updated_at"] + 1801)
    assert read_feed(tmp_path, OWNER)["jobs"] == []


def test_independent_process_feed_goes_offline_immediately_on_process_death(tmp_path):
    # Real IPC/files/process identity, not a reader sharing the registry object.
    code = """
import sys
from gateway.voice_jobs import VoiceJobOwner, VoiceJobRegistry
registry = VoiceJobRegistry()
registry.create(VoiceJobOwner('main', 'discord', 'room', 'alice', scope_id='guild'), 'subprocess job')
sys.stdin.read()
"""
    process = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               env={**os.environ, "HERMES_HOME": str(tmp_path)})
    try:
        data = eventually(lambda: feed_job(tmp_path, "queued"))
        assert data["mode"] == "live"
        process.terminate()
        process.wait(timeout=5)
        offline = read_feed(tmp_path, OWNER)
        assert offline["mode"] == "offline"
        assert offline["jobs"][0]["status"] == "offline"
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=5)


def test_heartbeat_refreshes_quiet_jobs_without_another_event(tmp_path, registry, monkeypatch):
    import gateway.voice_job_feed as module
    monkeypatch.setattr(module, "_HEARTBEAT_SECONDS", .05)
    registry.create(OWNER, "quiet worker")
    first = eventually(lambda: feed_job(tmp_path, "queued"))
    def refreshed():
        data = read_feed(tmp_path, OWNER)
        return data if data["updated_at"] > first["updated_at"] else None
    later = eventually(refreshed)
    assert later["mode"] == "live"
    assert later["jobs"] == first["jobs"]
