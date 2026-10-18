"""Requeue intent supersedes historical success/PR hints, not claim fences."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(kb.time, "time", lambda: 2_000_000_000)
    kb.init_db()
    with kb.connect_closing() as conn:
        yield conn


def task(conn, **kwargs):
    return kb.create_task(conn, title="Continue existing owner", assignee="default", **kwargs)


def pr(conn, tid):
    return kb.add_comment(conn, tid, "worker", "Prior work: https://github.com/example/repo/pull/42")


def event(conn, tid, kind, payload=None):
    with kb.write_txn(conn):
        kb._append_event(conn, tid, kind, payload)


def requeue(conn, tid, kind):
    if kind == "unblocked":
        assert kb.block_task(conn, tid, reason="operator pause")
        assert kb.unblock_task(conn, tid)
    elif kind == "promoted_manual":
        assert kb.block_task(conn, tid, reason="operator pause")
        assert kb.promote_task(conn, tid, actor="operator") == (True, None)
    elif kind == "reclaimed":
        assert kb.claim_task(conn, tid) is not None
        assert kb.reclaim_task(conn, tid, reason="continue existing work")
    else:
        # Dashboard's supported direct status transition / dependency promotion.
        event(conn, tid, kind, {"status": "ready"} if kind == "status" else None)


@pytest.mark.parametrize("kind", ["unblocked", "promoted_manual", "reclaimed", "status", "promoted"])
@pytest.mark.parametrize("same_second", [False, True])
def test_requeue_after_pr_allows_same_owner(board, monkeypatch, kind, same_second):
    tid = task(board)
    pr(board, tid)
    if not same_second:
        monkeypatch.setattr(kb.time, "time", lambda: 2_000_000_001)
    requeue(board, tid, kind)
    assert kb.check_respawn_guard(board, tid) is None


@pytest.mark.parametrize("same_second", [False, True])
def test_pr_after_requeue_still_guards(board, monkeypatch, same_second):
    tid = task(board)
    requeue(board, tid, "unblocked")
    if not same_second:
        monkeypatch.setattr(kb.time, "time", lambda: 2_000_000_001)
    pr(board, tid)
    assert kb.check_respawn_guard(board, tid) == "active_pr"


def test_new_comment_after_requeue_does_not_revive_old_pr(board):
    tid = task(board)
    pr(board, tid)
    requeue(board, tid, "unblocked")
    kb.add_comment(board, tid, "operator", "Keep the existing worktree.")
    assert kb.check_respawn_guard(board, tid) is None
    pr(board, tid)
    assert kb.check_respawn_guard(board, tid) == "active_pr"


def test_new_comment_event_identifies_its_comment(board):
    tid = task(board)
    cid = pr(board, tid)
    commented = [e for e in kb.list_events(board, tid) if e.kind == "commented"][-1]
    assert commented.payload is not None
    assert commented.payload["comment_id"] == cid


@pytest.mark.parametrize("after", [False, True])
def test_legacy_comment_same_second_uses_event_fence(board, after):
    tid = task(board)
    if not after:
        requeue(board, tid, "unblocked")
    pr(board, tid)
    # Prior versions recorded author/length but no comment_id.
    with kb.write_txn(board):
        board.execute("UPDATE task_events SET payload = ? WHERE task_id = ? AND kind = 'commented'",
                      (json.dumps({"author": "worker", "len": 55}), tid))
    if after:
        requeue(board, tid, "unblocked")
    assert kb.check_respawn_guard(board, tid) == (None if after else "active_pr")


def test_missing_legacy_comment_event_requires_strictly_newer_time(board, monkeypatch):
    tid = task(board)
    pr(board, tid)
    with kb.write_txn(board):
        board.execute("DELETE FROM task_events WHERE task_id = ? AND kind = 'commented'", (tid,))
    requeue(board, tid, "unblocked")
    assert kb.check_respawn_guard(board, tid) == "active_pr"
    monkeypatch.setattr(kb.time, "time", lambda: 2_000_000_001)
    event(board, tid, "status", {"status": "ready"})
    assert kb.check_respawn_guard(board, tid) is None


@pytest.mark.parametrize("kind,payload", [("commented", {}), ("respawn_guarded", {}),
                                         ("status", {"status": "done"}),
                                         ("status", {"status": "todo"})])
def test_non_requeue_event_cannot_clear_pr(board, kind, payload):
    tid = task(board)
    pr(board, tid)
    event(board, tid, kind, payload)
    assert kb.check_respawn_guard(board, tid) == "active_pr"


def test_other_tasks_requeue_does_not_clear_pr(board):
    tid = task(board)
    pr(board, tid)
    requeue(board, task(board), "unblocked")
    assert kb.check_respawn_guard(board, tid) == "active_pr"


def test_pr_window_still_expires(board, monkeypatch):
    tid = task(board)
    pr(board, tid)
    monkeypatch.setattr(kb.time, "time", lambda: 2_000_000_001 + kb._RESPAWN_GUARD_PR_WINDOW)
    assert kb.check_respawn_guard(board, tid) is None


def test_success_requires_requeue_after_completion_even_within_same_second(board):
    tid = task(board)
    requeue(board, tid, "unblocked")
    assert kb.complete_task(board, tid, result="finished")
    assert kb.check_respawn_guard(board, tid) == "recent_success"
    event(board, tid, "status", {"status": "ready"})
    assert kb.check_respawn_guard(board, tid) is None


def test_manual_promotion_after_success_clears_both_hints(board):
    tid = task(board)
    pr(board, tid)
    assert kb.complete_task(board, tid, result="finished")
    # A done card can be moved to todo before manual promotion.
    with kb.write_txn(board):
        board.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (tid,))
    assert kb.promote_task(board, tid, actor="operator") == (True, None)
    assert kb.check_respawn_guard(board, tid) is None


def test_requeue_cannot_override_auth_blocker(board):
    tid = task(board)
    pr(board, tid)
    requeue(board, tid, "unblocked")
    with kb.write_txn(board):
        board.execute("UPDATE tasks SET last_failure_error = 'HTTP 401 unauthorized' WHERE id = ?", (tid,))
    assert kb.check_respawn_guard(board, tid) == "blocker_auth"


def test_dispatch_resumes_high_priority_owner_and_keeps_claim_fence(board, monkeypatch):
    monkeypatch.setattr("hermes_cli.profiles.profile_exists", lambda _: True)
    high = task(board, priority=3000)
    low = task(board, priority=1)
    pr(board, high)
    requeue(board, high, "unblocked")
    result = kb.dispatch_once(board, max_spawn=1, spawn_fn=lambda task, workspace: os.getpid())
    assert [tid for tid, _, _ in result.spawned] == [high]
    assert result.respawn_guarded == []
    waiting = kb.get_task(board, low)
    assert waiting is not None and waiting.status == "ready"
    assert kb.claim_task(board, high) is None


def test_dispatch_reports_fresh_pr_without_claiming(board, monkeypatch):
    monkeypatch.setattr("hermes_cli.profiles.profile_exists", lambda _: True)
    tid = task(board)
    pr(board, tid)
    result = kb.dispatch_once(board, dry_run=True)
    assert result.spawned == []
    assert result.respawn_guarded == [(tid, "active_pr")]
    guarded = kb.get_task(board, tid)
    assert guarded is not None and guarded.claim_lock is None


def test_fresh_cli_json_shows_guard_then_resumed_owner(board):
    tid = task(board, priority=3000)
    pr(board, tid)
    command = [sys.executable, "-m", "hermes_cli.main", "kanban", "--board", "default",
               "dispatch", "--dry-run", "--max", "1", "--json"]

    def dispatch_json():
        result = subprocess.run(command, cwd=Path(__file__).resolve().parents[2],
                                text=True, capture_output=True, timeout=30, check=True)
        return json.loads(result.stdout)

    guarded = dispatch_json()
    assert guarded["respawn_guarded"] == [{"task_id": tid, "reason": "active_pr"}]
    assert guarded["spawned"] == []
    assert guarded["rate_limited"] == []
    requeue(board, tid, "unblocked")
    resumed = dispatch_json()
    assert resumed["respawn_guarded"] == []
    assert [row["task_id"] for row in resumed["spawned"]] == [tid]


def test_requeue_cannot_override_rate_limit_cooldown(board, monkeypatch):
    monkeypatch.setattr(kb, "_resolve_rate_limit_cooldown_seconds", lambda: 300)
    tid = task(board)
    pr(board, tid)
    assert kb.claim_task(board, tid) is not None
    with kb.write_txn(board):
        kb._end_run(board, tid, outcome="rate_limited")
        board.execute("UPDATE tasks SET status = 'ready', claim_lock = NULL, "
                      "last_failure_error = 'quota wall' WHERE id = ?", (tid,))
    event(board, tid, "status", {"status": "ready"})
    assert kb.check_respawn_guard(board, tid) == "rate_limit_cooldown"
    monkeypatch.setattr(kb.time, "time", lambda: 2_000_000_301)
    assert kb.check_respawn_guard(board, tid) is None


def test_requeue_does_not_override_dependency_claim_fence(board):
    parent = task(board)
    child = task(board)
    pr(board, child)
    requeue(board, child, "unblocked")
    kb.link_tasks(board, parent, child)
    # Even a stale ready snapshot after a legitimate requeue cannot claim it.
    with kb.write_txn(board):
        board.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (child,))
    assert kb.check_respawn_guard(board, child) is None
    assert kb.claim_task(board, child) is None


def test_latest_completion_same_second_is_not_cleared_by_older_requeue(board):
    tid = task(board)
    assert kb.complete_task(board, tid, result="first")
    with kb.write_txn(board):
        board.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,))
    event(board, tid, "status", {"status": "ready"})
    assert kb.complete_task(board, tid, result="second")
    assert kb.check_respawn_guard(board, tid) == "recent_success"


@pytest.mark.parametrize("payload", ["not json", "[]", "null", '{}'])
def test_malformed_status_event_is_not_a_requeue(board, payload):
    tid = task(board)
    pr(board, tid)
    with kb.write_txn(board):
        board.execute("INSERT INTO task_events(task_id, kind, payload, created_at) "
                      "VALUES (?, 'status', ?, ?)", (tid, payload, 2_000_000_000))
    assert kb.check_respawn_guard(board, tid) == "active_pr"


def test_missing_legacy_event_with_another_comment_fails_closed(board):
    tid = task(board)
    kb.add_comment(board, tid, "operator", "Earlier context")
    requeue(board, tid, "unblocked")
    pr(board, tid)
    with kb.write_txn(board):
        board.execute("DELETE FROM task_events WHERE id = ("
                      "SELECT MAX(id) FROM task_events WHERE task_id = ? AND kind = 'commented')", (tid,))
    assert kb.check_respawn_guard(board, tid) == "active_pr"
