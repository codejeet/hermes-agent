"""Scheduling must not race dispatch or force a false completion at worker exit."""
from hermes_cli import kanban_db as kb
from agent.kanban_stop import build_kanban_stop_nudge


def test_schedule_respects_expected_status(tmp_path):
    conn=kb.connect(tmp_path/'board.db')
    try:
        tid=kb.create_task(conn,title='test',assignee='default')
        kb.recompute_ready(conn)
        assert kb.claim_task(conn,tid) is not None
        assert not kb.schedule_task(conn,tid,expected_status='ready')
        assert kb.get_task(conn,tid).status=='running'
    finally: conn.close()


def test_scheduled_exit_reads_authoritative_board(tmp_path,monkeypatch):
    path=tmp_path/'board.db'
    conn=kb.connect(path)
    try:
        tid=kb.create_task(conn,title='test',assignee='default')
        monkeypatch.setenv('HERMES_KANBAN_TASK',tid)
        monkeypatch.setenv('HERMES_KANBAN_DB',str(path))
        monkeypatch.delenv('HERMES_KANBAN_STOP_NUDGE',raising=False)
        kb.recompute_ready(conn)
        kb.claim_task(conn,tid)
        assert build_kanban_stop_nudge(messages=[],task_id=tid)
        assert kb.schedule_task(conn,tid,reason='monitoring',expected_status='running')
        assert build_kanban_stop_nudge(messages=[],task_id=tid) is None
    finally: conn.close()
