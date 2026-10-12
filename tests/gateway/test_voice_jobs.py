"""Voice jobs expose evidence, not private reasoning or guessed progress."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor

from dataclasses import replace
from types import SimpleNamespace

import pytest

from gateway.voice_jobs import VoiceJobOwner, VoiceJobRegistry


def owner(**changes):
    source = SimpleNamespace(platform=SimpleNamespace(value="discord"), chat_id="room",
                             user_id="alice", thread_id=None, scope_id="guild", **changes)
    return VoiceJobOwner.from_source(source, profile="/profiles/main")


def test_jobs_are_queued_and_snapshots_are_detached():
    registry = VoiceJobRegistry()
    who = owner()
    job = registry.create(who, "Compare providers")
    assert job["status"] == "queued"
    assert job["finding"] == job["blocker"] == job["result_summary"] == ""
    job["events"].clear()
    assert registry.checkin(who, job["id"])["events"]
    assert registry.snapshot(who)[0]["id"] == job["id"]


@pytest.mark.parametrize("field,value", [
    ("user_id", "bob"), ("chat_id", "elsewhere"), ("thread_id", "thread"),
    ("profile", "/profiles/other"), ("platform", "slack"), ("scope_id", "other-guild"),
])
def test_exact_owner_required_for_all_access(field, value):
    registry = VoiceJobRegistry()
    who = owner()
    job = registry.create(who, "Private assignment")
    outsider = replace(who, **{field: value})
    assert registry.snapshot(outsider) == []
    assert registry.checkin(outsider, job["id"]) is None
    assert registry.steer(outsider, job["id"], "hijack")["status"] == "not_found"
    assert registry.attach_key(outsider, job["id"], "voicejob:bad") is False
    assert registry.finish(outsider, job["id"], "failed") is False
    assert registry.update_summary(outsider, job["id"], finding="stolen") is False


def test_missing_requester_or_profile_fails_closed():
    with pytest.raises(ValueError):
        VoiceJobOwner.from_source(SimpleNamespace(platform="discord", chat_id="room", user_id=None), profile="main")
    with pytest.raises(ValueError):
        VoiceJobOwner.from_source(SimpleNamespace(platform="discord", chat_id="room", user_id="alice"), profile="")


def test_completed_retention_and_capacity_never_evict_live_jobs():
    registry = VoiceJobRegistry(max_jobs_per_owner=2, max_jobs=3, retention_seconds=10, clock=lambda: now[0])
    now = [10.0]
    who = owner()
    first = registry.create(who, "first")
    second = registry.create(who, "second")
    with pytest.raises(ValueError, match="capacity"):
        registry.create(who, "overflow")
    registry.finish(who, first["id"], "completed", summary="Verified result")
    assert registry.checkin(who, first["id"])["result_summary"] == "Verified result"
    third = registry.create(who, "third")
    assert registry.checkin(who, first["id"]) is None
    assert {j["id"] for j in registry.snapshot(who)} == {second["id"], third["id"]}
    registry.finish(who, third["id"], "cancelled")
    now[0] += 11
    assert registry.checkin(who, third["id"]) is None
    assert registry.checkin(who, second["id"]) is not None
    registry.create(replace(who, user_id="bob"), "other")
    registry.create(replace(who, user_id="charlie"), "third owner")
    with pytest.raises(ValueError, match="capacity"):
        registry.create(replace(who, user_id="dan"), "global overflow")


def test_summary_is_explicit_bounded_redacted_and_terminal_state_sticks():
    registry = VoiceJobRegistry(max_events=3)
    who = owner()
    job = registry.create(who, "Check API_KEY=super-secret-value")
    for _ in range(8):
        assert registry.update_summary(who, job["id"], finding="Found two providers", approach="Compare published prices",
                                       current_action="Checking limits", blocker="API_KEY=super-secret-value")
    snapshot = registry.checkin(who, job["id"])
    assert len(snapshot["events"]) == 3
    assert "super-secret-value" not in json.dumps(snapshot)
    assert snapshot["finding"] == "Found two providers"
    registry.finish(who, job["id"], "failed", summary="x" * 10000)
    assert len(registry.checkin(who, job["id"])["result_summary"]) <= 600
    assert registry.finish(who, job["id"], "completed") is False
    assert registry.steer(who, job["id"], "too late")["status"] == "finished"
    assert registry.update_summary(who, job["id"], finding="late") is False


def test_keys_are_unique_and_only_attached_to_own_queued_jobs():
    registry = VoiceJobRegistry()
    who = owner()
    a, b = registry.create(who, "a"), registry.create(who, "b")
    assert registry.attach_key(who, a["id"], "isolated-key")
    assert not registry.attach_key(who, b["id"], "isolated-key")
    assert not registry.attach_key(who, a["id"], "different-key")
    registry.finish(who, b["id"], "failed")
    assert not registry.attach_key(who, b["id"], "another-key")


def real_steer_agent(run):
    from run_agent import AIAgent
    agent = object.__new__(AIAgent)
    agent._pending_steer = None
    agent._pending_steer_lock = threading.Lock()
    agent.run_conversation = lambda *args, **kwargs: run(agent)
    agent.tool_start_callback = None
    agent.tool_complete_callback = None
    agent.interim_assistant_callback = None
    return agent


def test_queued_steer_delivers_to_real_agent_and_public_callbacks_are_restored():
    registry, who = VoiceJobRegistry(), owner()
    job = registry.create(who, "Compare providers")
    registry.attach_key(who, job["id"], "job-key")
    assert registry.steer(who, job["id"], "Check the cheaper provider")["status"] == "queued"
    assert registry.steer(who, job["id"], "  ")["status"] == "rejected"
    seen = []
    original = lambda *a, **kw: seen.append((a, kw))
    def work(agent):
        assert registry.checkin(who, job["id"])["status"] == "running"
        assert agent._drain_pending_steer() == "Check the cheaper provider"
        agent.interim_assistant_callback("I found two options; comparing prices.", already_streamed=True)
        agent.tool_start_callback("tool-1", "read_file", {"path": "/private/secret"})
        agent.tool_complete_callback("tool-1", "read_file", {}, '{"content":"PRIVATE FILE", "reasoning_content":"HIDDEN", "success":true}')
        # Hidden callbacks are not installed or forwarded to the registry.
        return {"final_response": "Option A costs less.", "reasoning_content": "HIDDEN FINAL"}
    agent = real_steer_agent(work)
    agent.interim_assistant_callback = original
    result = registry.run_conversation(who, "job-key", agent, "request")
    assert result["final_response"] == "Option A costs less."
    snap = registry.checkin(who, job["id"])
    assert snap["status"] == "completed"
    assert snap["result_summary"] == "Option A costs less."
    assert any(e["kind"] == "commentary" for e in snap["events"])
    assert any(e["kind"] == "tool_completed" and e["tool"] == "read_file" for e in snap["events"])
    assert not any(v in json.dumps(snap) for v in ["PRIVATE FILE", "HIDDEN", "/private/secret"])
    assert agent.interim_assistant_callback is original
    assert agent.tool_start_callback is None
    assert len(seen) == 1


def test_two_blocked_workers_are_independently_visible_and_steerable():
    registry, who = VoiceJobRegistry(), owner()
    a, b = registry.create(who, "A"), registry.create(who, "B")
    registry.attach_key(who, a["id"], "a")
    registry.attach_key(who, b["id"], "b")
    started = threading.Barrier(3)
    release = threading.Event()
    def work(agent):
        started.wait(timeout=5)
        assert release.wait(timeout=5)
        return {"final_response": "done"}
    agents = [real_steer_agent(work), real_steer_agent(work)]
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(registry.run_conversation, who, k, agent, "request")
                   for k, agent in zip(["a", "b"], agents)]
        try:
            started.wait(timeout=5)
            assert [j["status"] for j in registry.snapshot(who)] == ["running", "running"]
            receipt = registry.steer(who, b["id"], "new direction")
            assert receipt["status"] == "delivered"
            assert agents[1]._drain_pending_steer() == "new direction"
            assert agents[0]._drain_pending_steer() is None
        finally:
            release.set()
        for f in futures:
            f.result(timeout=5)
    assert registry.steer(who, b["id"], "too late")["status"] == "finished"


def test_completion_racing_steer_reports_finished_not_delivered():
    registry, who = VoiceJobRegistry(), owner()
    job = registry.create(who, "Race")
    registry.attach_key(who, job["id"], "race")
    def work(agent):
        def finishing_steer(text):
            registry.finish(who, job["id"], "completed")
            return True
        agent.steer = finishing_steer
        assert registry.steer(who, job["id"], "late direction")["status"] == "finished"
        return {"final_response": "already done"}
    registry.run_conversation(who, "race", real_steer_agent(work), "request")


def test_unconsumed_steer_at_completion_is_not_claimed_applied():
    registry, who = VoiceJobRegistry(), owner()
    job = registry.create(who, "Race")
    registry.attach_key(who, job["id"], "race")
    def work(agent):
        assert registry.steer(who, job["id"], "late direction")["status"] == "delivered"
        return {"final_response": "done"}
    registry.run_conversation(who, "race", real_steer_agent(work), "request")
    snap = registry.checkin(who, job["id"])
    assert any(e["kind"] == "steer_unconsumed" for e in snap["events"])
    assert registry.steer(who, job["id"], "late direction")["status"] == "finished"


def test_wrong_owner_or_unattached_key_cannot_hook_regular_agent():
    registry, who = VoiceJobRegistry(), owner()
    job = registry.create(who, "A")
    registry.attach_key(who, job["id"], "a")
    def work(agent):
        assert agent.tool_start_callback is None
        return {"final_response": "ordinary turn"}
    for current_owner, key in [(replace(who, user_id="bob"), "a"), (who, "not-attached")]:
        registry.run_conversation(current_owner, key, real_steer_agent(work), "request")
    assert registry.checkin(who, job["id"])["status"] == "queued"


@pytest.mark.parametrize("outcome,expected", [
    ({"final_response": "partial", "error": "PRIVATE ERROR"}, "failed"),
    ({"final_response": "partial", "interrupted": True}, "cancelled"),
    (RuntimeError("PRIVATE ERROR"), "failed"),
])
def test_worker_failure_and_interrupt_are_terminal_without_exception_disclosure(outcome, expected):
    registry, who = VoiceJobRegistry(), owner()
    job = registry.create(who, "A")
    registry.attach_key(who, job["id"], "a")
    def work(agent):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    try:
        registry.run_conversation(who, "a", real_steer_agent(work), "request")
    except RuntimeError:
        assert isinstance(outcome, Exception)
    snap = registry.checkin(who, job["id"])
    assert snap["status"] == expected
    assert "PRIVATE ERROR" not in json.dumps(snap)


def test_queue_bound_and_private_summary_fields_rejected():
    registry, who = VoiceJobRegistry(), owner()
    job = registry.create(who, "A")
    for _ in range(8):
        assert registry.steer(who, job["id"], "bounded")["status"] == "queued"
    assert registry.steer(who, job["id"], "overflow")["status"] == "rejected"
    assert registry.steer(who, job["id"], "x" * 4001)["status"] == "rejected"
    for field in ["thinking", "reasoning_content", "reasoning_delta", "raw_result"]:
        assert not registry.update_summary(who, job["id"], **{field: "PRIVATE"})
    assert "PRIVATE" not in json.dumps(registry.snapshot(who))


@pytest.mark.parametrize("result", [
    {"final_response": "partial", "failed": True},
    {"final_response": "partial", "completed": False, "partial": True},
])
def test_actual_finalizer_failure_flags_are_not_reported_completed(result):
    registry, who = VoiceJobRegistry(), owner()
    job = registry.create(who, "job")
    registry.attach_key(who, job["id"], "job")
    registry.run_conversation(who, "job", real_steer_agent(lambda a: result), "request")
    assert registry.checkin(who, job["id"])["status"] == "failed"


def test_finalizer_leftover_steer_is_reported_without_retaining_its_text():
    registry, who = VoiceJobRegistry(), owner()
    job = registry.create(who, "job")
    registry.attach_key(who, job["id"], "job")
    def work(agent):
        assert registry.steer(who, job["id"], "SENSITIVE STEER")["status"] == "delivered"
        return {"final_response": "done", "pending_steer": agent._drain_pending_steer()}
    registry.run_conversation(who, "job", real_steer_agent(work), "request")
    snap = registry.checkin(who, job["id"])
    assert any(e["kind"] == "steer_unconsumed" for e in snap["events"])
    assert "SENSITIVE STEER" not in json.dumps(snap)


def test_running_worker_steering_is_bounded_not_an_unbounded_agent_buffer():
    registry, who = VoiceJobRegistry(), owner()
    job = registry.create(who, "job")
    registry.attach_key(who, job["id"], "job")
    def work(agent):
        for _ in range(8):
            assert registry.steer(who, job["id"], "x" * 4000)["status"] == "delivered"
        assert registry.steer(who, job["id"], "x" * 4000)["status"] == "rejected"
        agent._drain_pending_steer()
        assert registry.steer(who, job["id"], "after drain")["status"] == "delivered"
        return {"final_response": "done"}
    registry.run_conversation(who, "job", real_steer_agent(work), "request")


def test_completed_tool_does_not_stay_currently_running_and_errors_are_safe():
    registry, who = VoiceJobRegistry(), owner()
    job = registry.create(who, "job")
    registry.attach_key(who, job["id"], "job")
    def work(agent):
        agent.tool_start_callback("1", "terminal", {"command": "PRIVATE"})
        agent.tool_complete_callback("1", "terminal", {}, '{"exit_code":1,"output":"PRIVATE","error":"SECRET"}')
        snap = registry.checkin(who, job["id"])
        assert "Running terminal" not in snap["current_action"]
        event = snap["events"][-1]
        assert event["kind"] == "tool_failed" and event["exit_code"] == 1
        assert "PRIVATE" not in str(snap) and "SECRET" not in str(snap)
        return {"final_response": "done"}
    registry.run_conversation(who, "job", real_steer_agent(work), "request")


def test_long_running_job_is_not_expired_while_completion_summary_is_sanitized(monkeypatch):
    import gateway.voice_jobs as module
    now = [0.0]
    registry, who = VoiceJobRegistry(clock=lambda: now[0], retention_seconds=10), owner()
    job = registry.create(who, "job")
    now[0] = 100
    entered, release = threading.Event(), threading.Event()
    original = module._public_text
    def sanitize(text, *a, **kw):
        if text == "done":
            entered.set()
            assert release.wait(5)
        return original(text, *a, **kw)
    monkeypatch.setattr(module, "_public_text", sanitize)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(registry.finish, who, job["id"], "completed", summary="done")
        try:
            assert entered.wait(5)
            registry.create(replace(who, user_id="bob"), "trigger prune")
        finally:
            release.set()
        future.result(5)
    assert registry.checkin(who, job["id"]) is not None
