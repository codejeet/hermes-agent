import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('voice_observer_server', Path(__file__).with_name('server.py'))
assert SPEC is not None and SPEC.loader is not None
server = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = server
SPEC.loader.exec_module(server)


def fixture_db(tmp_path):
    path = tmp_path / 'state.db'
    c = sqlite3.connect(path)
    c.executescript('''
      CREATE TABLE sessions(id TEXT, parent_session_id TEXT, started_at REAL, ended_at REAL, end_reason TEXT);
      CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, timestamp REAL, tool_name TEXT, tool_calls TEXT, finish_reason TEXT, codex_message_items TEXT, reasoning TEXT);
      INSERT INTO sessions VALUES ('allowed',NULL,100,NULL,NULL),('private',NULL,100,NULL,NULL),('child','allowed',101,NULL,NULL);
    ''')
    c.execute('INSERT INTO messages VALUES (1,?,?,?,?,?,?,?,?,?)', ('allowed','user','Show voice threads',100,None,None,None,None,'HIDDEN'))
    items = json.dumps([{'type':'message','role':'assistant','phase':'commentary','content':[{'type':'output_text','text':'I found the registry.'}]},{'type':'reasoning','text':'SECRET REASONING'}])
    c.execute('INSERT INTO messages VALUES (2,?,?,?,?,?,?,?,?,?)', ('allowed','assistant','',101,None,None,'tool_calls',items,'HIDDEN'))
    c.execute('INSERT INTO messages VALUES (3,?,?,?,?,?,?,?,?,?)', ('allowed','tool','PRIVATE TOOL OUTPUT',102,'terminal',None,None,None,'HIDDEN'))
    c.execute('INSERT INTO messages VALUES (4,?,?,?,?,?,?,?,?,?)', ('private','user','OTHER PERSON PRIVATE',103,None,None,None,None,'HIDDEN'))
    c.execute('INSERT INTO messages VALUES (5,?,?,?,?,?,?,?,?,?)', ('child','user','PRIVATE WORKER INSTRUCTIONS',103,None,None,None,None,'HIDDEN'))
    c.commit(); c.close()
    return path


def test_saved_activity_is_scoped_and_does_not_expose_private_fields(tmp_path):
    jobs = server.saved_jobs(fixture_db(tmp_path), ['allowed'])
    encoded = json.dumps(jobs)
    assert {j['id'] for j in jobs} == {'allowed','child'}
    assert all(s not in encoded for s in ['HIDDEN','PRIVATE','SECRET REASONING'])
    root = next(j for j in jobs if j['id'] == 'allowed')
    assert root['status'] == 'observed'
    assert any(e['text'] == 'I found the registry.' for e in root['events'])
    assert any(e['text'] == 'terminal returned.' for e in root['events'])


def test_final_result_is_not_confused_with_running_activity(tmp_path):
    db = fixture_db(tmp_path)
    c = sqlite3.connect(db)
    c.execute('INSERT INTO messages VALUES (6,?,?,?,?,?,?,?,?,?)', ('allowed','assistant','Dashboard ready.',104,None,None,'stop',None,'HIDDEN'))
    c.commit(); c.close()
    root = next(j for j in server.saved_jobs(db, ['allowed']) if j['id'] == 'allowed')
    assert root['status'] == 'completed'
    assert root['result_summary'] == 'Dashboard ready.'


def test_final_looking_codex_message_with_pending_tools_is_not_a_result(tmp_path):
    db = fixture_db(tmp_path)
    c = sqlite3.connect(db)
    items = json.dumps([{'type':'message','role':'assistant','phase':'final_answer','content':[{'type':'output_text','text':'Premature answer'}]}])
    c.execute('INSERT INTO messages VALUES (6,?,?,?,?,?,?,?,?,?)', ('allowed','assistant','Premature answer',104,None,'[{"function":{"name":"terminal"}}]','tool_calls',items,None))
    c.commit(); c.close()
    root = next(j for j in server.saved_jobs(db, ['allowed']) if j['id'] == 'allowed')
    assert root['status'] == 'observed'
    assert root['result_summary'] == ''
    assert 'Premature answer' not in json.dumps(root)


def test_empty_allowlist_returns_nothing(tmp_path):
    assert server.saved_jobs(fixture_db(tmp_path), []) == []


def test_missing_database_is_an_error_not_an_empty_live_feed(tmp_path):
    import pytest
    with pytest.raises(sqlite3.OperationalError):
        server.saved_jobs(tmp_path/'missing.db', ['allowed'])


def test_safe_text_omits_reasoning_and_masks_credentials():
    assert 'secret thought' not in server.public_text('<think>secret thought</think>')
    token = 'sk-' + 'A'*48
    assert token not in server.public_text(token)
    assert len(server.public_text(token)) < len(token)


def test_feed_offline_is_not_shown_as_live(tmp_path, monkeypatch):
    cfg = {'home':str(tmp_path), 'owner':{'profile':str(tmp_path),'platform':'discord','chat_id':'channel','user_id':'user'}, 'saved_sessions':['allowed']}
    fixture_db(tmp_path)
    monkeypatch.setattr(server, 'live_feed', lambda cfg: {'mode':'awaiting_activation','jobs':[], 'updated_at':None})
    payload = server.payload(cfg)
    assert payload['mode'] == 'saved_activity'
    assert 'restart' in payload['notice'].lower()
    assert payload['jobs']


def test_saved_labels_name_children_without_loading_their_private_prompt(tmp_path, monkeypatch):
    fixture_db(tmp_path)
    cfg = {'home':str(tmp_path),'saved_sessions':['allowed'], 'saved_labels':{'child':'Live feed backend'}}
    monkeypatch.setattr(server, 'live_feed', lambda cfg: {'mode':'awaiting_activation','jobs':[], 'updated_at':None})
    result = server.payload(cfg)
    assert next(j for j in result['jobs'] if j['id']=='child')['request'] == 'Live feed backend'


def test_http_boundary_only_serves_scoped_feed_and_static_page(tmp_path, monkeypatch):
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer
    html = tmp_path/'index.html'
    html.write_text('<title>Live Threads</title>')
    monkeypatch.setattr(server, 'payload', lambda config: {'mode':'live','jobs':[]})
    handler = server.make_handler({'allowed_hosts':['127.0.0.1']}, html)
    http = ThreadingHTTPServer(('127.0.0.1',0), handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{http.server_port}'
    try:
        with urllib.request.urlopen(base+'/api/threads?session_id=private') as res:
            assert json.load(res) == {'mode':'live','jobs':[]}
            assert res.headers['Cache-Control'] == 'no-store'
            assert res.headers['X-Frame-Options'] == 'DENY'
        for path, headers, code in [('/../../state.db',{},404),('/api/threads',{'Host':'evil.invalid'},403)]:
            req = urllib.request.Request(base+path, headers=headers)
            try:
                urllib.request.urlopen(req)
                assert False, 'request must be refused'
            except urllib.error.HTTPError as e:
                assert e.code == code
    finally:
        http.shutdown(); http.server_close(); thread.join(2)
