"""A live exact-owner registry is also provenance for future worker sessions."""
import importlib.util
from pathlib import Path
import sqlite3

spec = importlib.util.spec_from_file_location('observer_identity_test_server', Path(__file__).with_name('server.py'))
assert spec is not None and spec.loader is not None
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


def test_live_owner_scoped_session_admits_descendants_without_manual_allowlist(tmp_path, monkeypatch):
    db = tmp_path / 'state.db'
    with sqlite3.connect(db) as c:
        c.executescript('''
        CREATE TABLE sessions(id TEXT, parent_session_id TEXT, started_at REAL, ended_at REAL, end_reason TEXT,
          source TEXT, user_id TEXT, session_key TEXT, chat_id TEXT, thread_id TEXT, origin_json TEXT);
        CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT,role TEXT,content TEXT,timestamp REAL,
          tool_name TEXT,tool_calls TEXT,finish_reason TEXT,codex_message_items TEXT);
        INSERT INTO sessions VALUES ('voice_runtime',NULL,1,NULL,NULL,'discord',NULL,NULL,NULL,NULL,NULL);
        INSERT INTO sessions VALUES ('worker','voice_runtime',2,NULL,NULL,'subagent',NULL,NULL,NULL,NULL,NULL);
        INSERT INTO sessions VALUES ('unrelated',NULL,3,NULL,NULL,'discord',NULL,NULL,NULL,NULL,NULL);
        INSERT INTO messages VALUES (1,'worker','assistant','Checking the live worker.',4,NULL,NULL,NULL,NULL);
        ''')
    config = {'home':str(tmp_path), 'owner':{'profile':str(tmp_path),'platform':'discord','chat_id':'room','user_id':'user'}}
    live = {'mode':'live','updated_at':5,'jobs':[{'id':'registry-job','session_id':'voice_runtime','status':'running','updated_at':5}]}
    monkeypatch.setattr(server,'live_feed',lambda cfg:live)
    jobs = server.payload(config)['jobs']
    assert {j['id'] for j in jobs} == {'registry-job','worker'}
    assert next(j for j in jobs if j['id']=='worker')['parent_id'] == 'registry-job'


def test_saved_worker_log_includes_safe_tool_target_without_raw_arguments(tmp_path):
    import json
    db = tmp_path / 'state.db'
    with sqlite3.connect(db) as c:
        c.executescript('''
        CREATE TABLE sessions(id TEXT,parent_session_id TEXT,started_at REAL,ended_at REAL,end_reason TEXT);
        CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,role TEXT,content TEXT,timestamp REAL,
          tool_name TEXT,tool_calls TEXT,finish_reason TEXT,codex_message_items TEXT);
        INSERT INTO sessions VALUES ('worker',NULL,1,NULL,NULL);
        ''')
        calls = [{'function':{'name':'read_file','arguments':json.dumps({'path':'/workspace/src/app.py','secret':'DO_NOT_DISPLAY'})}}]
        c.execute('INSERT INTO messages VALUES (1,?,?,?,?,?,?,?,?)',
                  ('worker','assistant','',2,None,json.dumps(calls),None,None))
    jobs = server.saved_jobs(db, ['worker'])
    encoded = json.dumps(jobs)
    assert '/workspace/src/app.py' in encoded
    assert 'DO_NOT_DISPLAY' not in encoded


def test_offline_snapshot_does_not_grant_new_session_access(tmp_path, monkeypatch):
    # No broad discovery when the current owner cannot be established by a live feed.
    config = {'home':str(tmp_path), 'owner':{'profile':str(tmp_path),'platform':'discord','chat_id':'room','user_id':'user'}}
    monkeypatch.setattr(server,'live_feed',lambda cfg:{'mode':'offline','updated_at':5,'jobs':[]})
    assert server.payload(config)['jobs'] == []
