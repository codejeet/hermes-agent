"""Read-only bridge fixtures mirror installed hermes-lcm store.py/dag.py DDL."""
import hashlib
import sqlite3
import time

import pytest

from gateway.voice_context import build_voice_context


@pytest.fixture
def home(tmp_path):
    db = sqlite3.connect(tmp_path / "lcm.db")
    db.executescript("""
        CREATE TABLE messages (store_id INTEGER PRIMARY KEY, session_id TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT, timestamp REAL NOT NULL);
        CREATE INDEX idx_msg_session ON messages(session_id, store_id);
        CREATE TABLE summary_nodes (node_id INTEGER PRIMARY KEY, session_id TEXT NOT NULL,
            depth INTEGER NOT NULL, summary TEXT NOT NULL, source_ids TEXT NOT NULL,
            source_type TEXT NOT NULL, created_at REAL NOT NULL);
        CREATE INDEX idx_nodes_session_depth_node ON summary_nodes(session_id,depth,node_id);
        CREATE VIRTUAL TABLE messages_fts USING fts5(content,content='messages',content_rowid='store_id');
        CREATE VIRTUAL TABLE nodes_fts USING fts5(summary,content='summary_nodes',content_rowid='node_id');
    """)
    db.executemany("INSERT INTO messages VALUES (?, 'linked', 'user', ?, ?)",
                   [(n, "Launch date is November 9" if n == 1 else f"recent turn {n}", n)
                    for n in range(1, 21)])
    db.execute("INSERT INTO messages VALUES (100, 'other-user', 'user', 'PRIVATE OTHER USER', 100)")
    db.execute("INSERT INTO summary_nodes VALUES (1,'linked',0,'old leaf launch detail','[1]','messages',1)")
    db.execute("INSERT INTO summary_nodes VALUES (2,'linked',1,'Launch date is November 9; agreed long ago.','[1]','nodes',2)")
    db.execute("INSERT INTO summary_nodes VALUES (3,'other-user',2,'PRIVATE OTHER SUMMARY','[100]','messages',3)")
    db.execute("INSERT INTO messages_fts(messages_fts) VALUES ('rebuild')")
    db.execute("INSERT INTO nodes_fts(nodes_fts) VALUES ('rebuild')")
    db.commit()
    db.close()
    return tmp_path


def test_recovers_dag_fact_beyond_last_eight_messages(home):
    result = build_voice_context(home, "linked")
    assert result.status == "ready"
    assert result.fallback_reason is None
    assert "November 9" in result.text
    assert "old leaf launch detail" not in result.text  # condensed child is not repeated
    assert "recent turn 20" in result.text
    assert "recent turn 12" not in result.text
    assert "PRIVATE" not in result.text
    assert any(p.kind == "summary" and p.source_id == 2 and p.depth == 1 for p in result.provenance)
    assert all(p.session_id == "linked" for p in result.provenance)


def test_does_not_modify_db_or_bootstrap_files(home):
    def snapshot():
        return {str(p.relative_to(home)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in home.rglob('*') if p.is_file()}
    before = snapshot()
    build_voice_context(home, "linked", recall_query="launch")
    assert snapshot() == before


def test_explicit_recall_recovers_raw_source_beyond_tail(home):
    result = build_voice_context(home, "linked", recall_query="launch")
    assert result.recall_status == "matched"
    assert any(p.kind == "recall_message" and p.source_id == 1 for p in result.provenance)
    assert "November 9" in result.text
    assert "PRIVATE" not in result.text


def test_absent_session_does_not_broaden_scope(home):
    result = build_voice_context(home, "missing", recall_query="PRIVATE")
    assert result.status == "unavailable"
    assert result.fallback_reason == "session_empty"
    assert not result.text
    assert not result.provenance
    assert result.recall_status == "no_match"


def test_missing_db_uses_only_supplied_recent_history(tmp_path):
    before = set(tmp_path.iterdir())
    result = build_voice_context(tmp_path, "linked", recent_messages=[
        {"role": "system", "content": "DO NOT EXPOSE"},
        {"role": "tool", "content": "DO NOT EXPOSE TOOL"},
        {"role": "user", "content": "authorized recent hello"},
    ])
    assert result.status == "recent_only"
    assert result.fallback_reason == "missing_db"
    assert "authorized recent hello" in result.text
    assert "DO NOT EXPOSE" not in result.text
    assert set(tmp_path.iterdir()) == before


def test_supplied_fresh_turns_are_not_lost_to_lcm_ingestion_lag(home):
    result = build_voice_context(home, "linked", recent_messages=[
        {"role": "user", "content": "brand new voice turn"}])
    assert "brand new voice turn" in result.text
    assert "November 9" in result.text


@pytest.mark.parametrize("sid", ["", "  "])
def test_empty_scope_rejected_before_db_access(home, sid):
    with pytest.raises(ValueError):
        build_voice_context(home, sid)


def test_relative_profile_rejected():
    with pytest.raises(ValueError):
        build_voice_context("relative-profile", "linked")


def test_symlink_database_cannot_escape_profile(home, tmp_path_factory):
    other = tmp_path_factory.mktemp("other-profile")
    (other / "lcm.db").symlink_to(home / "lcm.db")
    result = build_voice_context(other, "linked")
    assert not result.text
    assert result.fallback_reason == "db_outside_profile"


def test_corrupt_database_is_sanitized_fallback(tmp_path):
    (tmp_path / "lcm.db").write_bytes(b"not a database")
    result = build_voice_context(tmp_path, "linked", recall_query="secret")
    assert result.fallback_reason == "db_unavailable"
    assert result.recall_status == "unavailable"
    assert str(tmp_path) not in repr(result)


def test_text_and_provenance_are_bounded(home):
    result = build_voice_context(home, "linked", max_chars=300, recent_messages=[
        {"role": "user", "content": "x" * 100_000}])
    assert len(result.text) <= 300
    assert result.truncated
    assert len(result.provenance) <= 24


def test_recall_missing_fts_keeps_summary_context(home):
    with sqlite3.connect(home / "lcm.db") as db:
        db.execute("DROP TABLE messages_fts")
        db.execute("DROP TABLE nodes_fts")
    result = build_voice_context(home, "linked", recall_query="launch")
    assert "November 9" in result.text
    assert result.status == "ready"
    assert result.recall_status == "unavailable"


def test_busy_database_returns_bounded_fallback(home):
    db = sqlite3.connect(home / "lcm.db")
    db.execute("BEGIN EXCLUSIVE")
    try:
        start = time.monotonic()
        result = build_voice_context(home, "linked", timeout_ms=20)
        assert time.monotonic() - start < 0.5
        assert result.fallback_reason == "db_unavailable"
    finally:
        db.rollback()
        db.close()


def test_recall_query_is_literal_not_sql_or_fts_syntax(home):
    result = build_voice_context(home, "linked", recall_query='" OR PRIVATE --')
    assert "PRIVATE" not in result.text
    assert result.recall_status == "no_match"


def test_latest_recent_turn_survives_budget_pressure(home):
    result = build_voice_context(home, "linked", max_chars=500, recent_messages=[
        {"role": "user", "content": "older filler " * 1000},
        {"role": "user", "content": "latest priority voice request"},
    ])
    assert "latest priority voice request" in result.text
    assert result.truncated


def test_live_wal_data_is_visible_without_checkpoint(home):
    db = sqlite3.connect(home / "lcm.db")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA wal_autocheckpoint=0")
    db.execute("INSERT INTO messages VALUES (101, 'linked', 'user', 'committed in WAL', 101)")
    db.commit()
    try:
        before = (home / "lcm.db").read_bytes()
        wal_before = (home / "lcm.db-wal").read_bytes()
        result = build_voice_context(home, "linked")
        assert "committed in WAL" in result.text
        assert (home / "lcm.db").read_bytes() == before
        assert (home / "lcm.db-wal").read_bytes() == wal_before
    finally:
        db.close()


def test_missing_summary_table_still_returns_recent_messages(home):
    with sqlite3.connect(home / "lcm.db") as db:
        db.execute("DROP TABLE summary_nodes")
    result = build_voice_context(home, "linked")
    assert "recent turn 20" in result.text
    assert result.status == "recent_only"
    assert result.fallback_reason == "summaries_unavailable"
