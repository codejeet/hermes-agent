"""Saved worker logs retain the same safe execution metadata as live jobs."""
import importlib.util
import json
import sqlite3
from pathlib import Path

spec = importlib.util.spec_from_file_location('observer_detail_fixture', Path(__file__).with_name('test_server.py'))
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_saved_tool_events_include_safe_paths_commands_but_never_bodies(tmp_path):
    db = module.fixture_db(tmp_path)
    calls = [
        {'function': {'name': 'read_file', 'arguments': json.dumps({'path': 'src/worker.py'})}},
        {'function': {'name': 'terminal', 'arguments': json.dumps({'command': 'pytest tests/worker -q'})}},
        {'function': {'name': 'write_file', 'arguments': {'path': 'src/fix.py', 'content': 'PRIVATE BODY'}}},
        {'function': {'name': 'read_file', 'arguments': json.dumps({'path': '/root/.hermes/config.yaml'})}},
    ]
    with sqlite3.connect(db) as c:
        c.execute('INSERT INTO messages VALUES (6,?,?,?,?,?,?,?,?,?)', ('child','assistant','',104,None,json.dumps(calls),'tool_calls',None,'HIDDEN'))
    jobs = module.server.saved_jobs(db, ['allowed'])
    child = next(j for j in jobs if j['id'] == 'child')
    text = json.dumps(child['events'])
    assert 'src/worker.py' in text
    assert 'pytest tests/worker -q' in text
    assert 'src/fix.py' in text
    assert 'PRIVATE BODY' not in text and '.hermes/config' not in text
