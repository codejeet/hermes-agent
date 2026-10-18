"""Exercise the real CLI goal-loop wiring against an isolated Kanban database."""
import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from hermes_cli import goals, kanban_db as kb


@pytest.fixture
def owner(tmp_path, monkeypatch):
    for key in ('HERMES_KANBAN_TASK', 'HERMES_KANBAN_RUN_ID', 'HERMES_KANBAN_DB', 'HERMES_KANBAN_BOARD'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'home'))
    connect = kb.connect
    path = tmp_path / 'isolated.db'
    monkeypatch.setattr(kb, 'connect', lambda *a, **kw: connect(path))
    monkeypatch.setattr(kb, '_fire_kanban_lifecycle_hook', lambda *a, **kw: None)
    with kb.connect() as conn:
        task_id = kb.create_task(conn, title='Retained investigation', body='Finish measured work', assignee='default', goal_mode=True, goal_max_turns=1, initial_status='blocked')
        assert kb.unblock_task(conn, task_id)
        task = kb.claim_task(conn, task_id)
        assert task is not None
    monkeypatch.setenv('HERMES_KANBAN_TASK', task_id)
    monkeypatch.setenv('HERMES_KANBAN_RUN_ID', str(task.current_run_id))
    # Extract exactly the production wiring, avoiding unrelated interactive CLI imports.
    source = Path(__file__).resolve().parents[2] / 'cli.py'
    node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == '_run_kanban_goal_loop_q')
    namespace = {'logger': logging.getLogger(__name__)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    cli = SimpleNamespace(agent=SimpleNamespace(run_conversation=lambda **kw: pytest.fail('stale continuation ran')), conversation_history=[], session_id='test')
    return task_id, task.current_run_id, lambda: namespace['_run_kanban_goal_loop_q'](cli, 'checkpoint')


def replace_owner(task_id):
    with kb.connect() as conn:
        assert kb.reclaim_task(conn, task_id)
        return kb.claim_task(conn, task_id).current_run_id


def assert_running(task_id, run_id):
    with kb.connect() as conn:
        task = kb.get_task(conn, task_id)
        assert (task.status, task.current_run_id) == ('running', run_id)
        assert conn.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'


def test_stale_owner_stops_before_judge(owner, monkeypatch):
    task_id, _, run = owner
    replacement = replace_owner(task_id)
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **kw: pytest.fail('stale owner reached judge'))
    run()
    assert_running(task_id, replacement)


def test_replacement_during_judge_cannot_be_blocked(owner, monkeypatch):
    task_id, _, run = owner
    replacement = []
    def judge(*a, **kw):
        replacement.append(replace_owner(task_id))
        return 'continue', 'unfinished', False, None, False
    monkeypatch.setattr(goals, 'judge_goal', judge)
    run()
    assert_running(task_id, replacement[0])


def test_current_owner_can_block_at_budget(owner, monkeypatch):
    task_id, _, run = owner
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **kw: ('continue', 'unfinished', False, None, False))
    run()
    with kb.connect() as conn:
        assert kb.get_task(conn, task_id).status == 'blocked'


@pytest.mark.parametrize('run_id', [None, '', 'invalid', '0', '-1'])
def test_missing_or_invalid_run_identity_stops(owner, monkeypatch, run_id):
    task_id, expected, run = owner
    if run_id is None:
        monkeypatch.delenv('HERMES_KANBAN_RUN_ID')
    else:
        monkeypatch.setenv('HERMES_KANBAN_RUN_ID', run_id)
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **kw: pytest.fail('unbound worker reached judge'))
    run()
    assert_running(task_id, expected)


def test_ready_yield_does_not_continue(owner, monkeypatch):
    task_id, _, run = owner
    with kb.connect() as conn:
        assert kb.reclaim_task(conn, task_id)
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **kw: pytest.fail('yielded worker reached judge'))
    run()
    with kb.connect() as conn:
        assert kb.get_task(conn, task_id).status == 'ready'


def test_owner_lost_during_judge_stops_before_continuation(owner, monkeypatch):
    task_id, _, run = owner
    with kb.connect() as conn:
        conn.execute('UPDATE tasks SET goal_max_turns=3 WHERE id=?', (task_id,))
    replacement = []
    def judge(*a, **kw):
        replacement.append(replace_owner(task_id))
        return 'continue', 'unfinished', False, None, False
    monkeypatch.setattr(goals, 'judge_goal', judge)
    run()
    assert_running(task_id, replacement[0])
