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


def scoped_fixture(tmp_path):
    db = fixture_db(tmp_path)
    owner = {'profile': str(tmp_path), 'platform': 'discord', 'chat_id': 'channel', 'user_id': 'user'}
    c = sqlite3.connect(db)
    for name in ('source', 'user_id', 'session_key', 'chat_id', 'thread_id', 'origin_json'):
        c.execute(f'ALTER TABLE sessions ADD COLUMN {name} TEXT')
    origin = {'platform': 'discord', 'chat_id': 'channel', 'user_id': 'user'}
    c.execute('UPDATE sessions SET source=?,user_id=?,chat_id=?,origin_json=? WHERE id=?',
              ('discord', 'user', 'channel', json.dumps(origin), 'allowed'))
    c.execute("UPDATE sessions SET source='subagent' WHERE id='child'")
    c.execute("UPDATE sessions SET session_key='owner:voice-job:allowed' WHERE id='allowed'")
    c.commit(); c.close()
    return db, {'home':str(tmp_path), 'owner':owner}


def test_live_feed_includes_discovered_delegated_workers(tmp_path, monkeypatch):
    db, cfg = scoped_fixture(tmp_path)
    c = sqlite3.connect(db)
    c.execute('INSERT INTO messages VALUES (6,?,?,?,?,?,?,?,?,?)', ('child','assistant','Checking worker visibility.',104,None,None,None,None,'HIDDEN'))
    c.commit(); c.close()
    monkeypatch.setattr(server, 'live_feed', lambda cfg: {'mode':'live','jobs':[{'id':'live-job','session_id':'allowed','status':'running','updated_at':105}], 'updated_at':105})
    result = server.payload(cfg)
    assert result['mode'] == 'live'
    assert {j['id'] for j in result['jobs']} == {'live-job', 'child'}
    child = next(j for j in result['jobs'] if j['id'] == 'child')
    assert child['parent_id'] == 'live-job'
    assert child['session_parent_id'] == 'allowed'
    assert child['kind'] == 'delegated_worker'
    assert child['status'] == 'observed'
    assert child['request'] == 'Checking worker visibility.'
    assert child['source'] == 'saved'
    assert 'saved' in result['notice'].lower()
    assert all(secret not in json.dumps(result) for secret in ['PRIVATE', 'HIDDEN', 'SECRET REASONING'])


def test_owner_discovery_requires_all_fields_and_consistent_origin(tmp_path, monkeypatch):
    db, cfg = scoped_fixture(tmp_path)
    c = sqlite3.connect(db)
    for i, (field, value) in enumerate([
        ('platform','slack'), ('chat_id','other'), ('user_id','other'),
        ('thread_id','other'), ('scope_id','other'), ('guild_id','other'),
        ('parent_chat_id','other'), ('user_id_alt','other'), ('chat_id_alt','other'),
        ('profile','other'),
    ]):
        origin = {'platform':'discord','chat_id':'channel','user_id':'user',field:value}
        c.execute('INSERT INTO sessions(id,source,user_id,chat_id,origin_json,started_at) VALUES (?,?,?,?,?,?)',
                  (f'wrong-{i}','discord','user','channel',json.dumps(origin),200+i))
    c.execute("INSERT INTO sessions(id,source,user_id,chat_id,started_at) VALUES ('no-origin','discord','user','channel',300)")
    c.execute("UPDATE sessions SET session_key='owner:voice-job:' || id WHERE id LIKE 'wrong-%' OR id='no-origin'")
    c.commit(); c.close()
    monkeypatch.setattr(server, 'live_feed', lambda cfg: {'mode':'live','jobs':[], 'updated_at':400})
    assert {j['id'] for j in server.payload(cfg)['jobs']} == {'allowed','child'}
    cfg['owner']['profile'] = '/another/profile'
    assert server.payload(cfg)['jobs'] == []


def test_no_request_text_dedup_or_unverified_live_session_admission(tmp_path, monkeypatch):
    _, cfg = scoped_fixture(tmp_path)
    live = {'id':'live-job','session_id':'private','request':'Show voice threads','status':'running','updated_at':105}
    monkeypatch.setattr(server, 'live_feed', lambda cfg: {'mode':'live','jobs':[live], 'updated_at':105})
    jobs = server.payload(cfg)['jobs']
    assert {j['id'] for j in jobs} == {'live-job','allowed','child'}
    assert 'OTHER PERSON PRIVATE' not in json.dumps(jobs)
    assert next(j for j in jobs if j['id']=='child')['parent_id'] == 'allowed'


def test_conflicting_descendant_identity_is_not_traversed(tmp_path, monkeypatch):
    db, cfg = scoped_fixture(tmp_path)
    c = sqlite3.connect(db)
    c.execute("UPDATE sessions SET user_id='someone-else' WHERE id='child'")
    c.execute("INSERT INTO sessions(id,parent_session_id,source,started_at) VALUES ('grandchild','child','subagent',110)")
    c.commit(); c.close()
    monkeypatch.setattr(server, 'live_feed', lambda cfg: {'mode':'live','jobs':[], 'updated_at':105})
    assert {j['id'] for j in server.payload(cfg)['jobs']} == {'allowed'}


def test_saved_db_failure_preserves_live_jobs(tmp_path, monkeypatch):
    cfg = {'home':str(tmp_path),'owner':{'profile':str(tmp_path),'platform':'discord','chat_id':'channel','user_id':'user'},'saved_sessions':['allowed']}
    live = {'id':'live-job','status':'running','updated_at':105}
    monkeypatch.setattr(server, 'live_feed', lambda cfg: {'mode':'live','jobs':[live], 'updated_at':105})
    result = server.payload(cfg)
    assert result['jobs'][0]['id'] == 'live-job'
    assert result.get('saved_activity_error') == 'store_unavailable'


def test_public_saved_activity_does_not_select_worker_user_messages(tmp_path):
    db = fixture_db(tmp_path)
    # User instructions remain private even when a configured root is itself a worker.
    jobs = server.saved_jobs(db, ['child'])
    assert 'PRIVATE WORKER INSTRUCTIONS' not in json.dumps(jobs)


def test_invalid_owner_field_prevents_saved_access(tmp_path, monkeypatch):
    _, cfg = scoped_fixture(tmp_path)
    cfg['saved_sessions'] = ['allowed']
    cfg['owner']['unknown_scope'] = 'other'
    monkeypatch.setattr(server,'live_feed',lambda cfg:{'mode':'offline','jobs':[]})
    assert server.payload(cfg)['jobs'] == []


def test_exact_validated_session_key_finds_origin_only_rows(tmp_path, monkeypatch):
    db, cfg = scoped_fixture(tmp_path)
    cfg['saved_sessions'] = ['allowed']
    c = sqlite3.connect(db)
    key = 'agent:main:discord:group:channel:user'
    c.execute('UPDATE sessions SET session_key=? WHERE id=?', (key,'allowed'))
    origin = json.dumps({'platform':'discord','chat_id':'channel','user_id':'user'})
    c.execute('INSERT INTO sessions(id,source,session_key,origin_json,started_at) VALUES (?,?,?,?,?)',
              ('voice_new-root','discord',key,origin,120))
    c.execute('INSERT INTO sessions(id,source,session_key,origin_json,started_at) VALUES (?,?,?,?,?)',
              ('voice_wrong-origin','discord',key,json.dumps({'platform':'discord','chat_id':'channel','user_id':'other'}),130))
    c.execute('INSERT INTO sessions(id,source,session_key,started_at) VALUES (?,?,?,?)',
              ('voice_missing-origin','discord',key,140))
    c.commit(); c.close()
    monkeypatch.setattr(server, 'live_feed', lambda cfg: {'mode':'live','jobs':[], 'updated_at':400})
    assert {j['id'] for j in server.payload(cfg)['jobs']} == {'allowed','child','voice_new-root'}


def test_new_activity_after_old_final_is_observed_not_completed(tmp_path):
    db = fixture_db(tmp_path)
    c = sqlite3.connect(db)
    c.execute('INSERT INTO messages VALUES (6,?,?,?,?,?,?,?,?,?)', ('child','assistant','Old answer',104,None,None,'stop',None,None))
    c.execute('INSERT INTO messages VALUES (7,?,?,?,?,?,?,?,?,?)', ('child','assistant','Checking the new task.',105,None,None,None,None,None))
    c.commit(); c.close()
    child = next(j for j in server.saved_jobs(db, ['allowed']) if j['id']=='child')
    assert child['status'] == 'observed'
    assert child['result_summary'] == ''


def test_discovery_does_not_turn_regular_chat_history_into_voice_workers(tmp_path, monkeypatch):
    db, cfg = scoped_fixture(tmp_path)
    c = sqlite3.connect(db)
    c.execute('INSERT INTO sessions(id,source,user_id,chat_id,origin_json,started_at) VALUES (?,?,?,?,?,?)',
              ('ordinary-chat','discord','user','channel',json.dumps({'platform':'discord','chat_id':'channel','user_id':'user'}),120))
    c.commit(); c.close()
    monkeypatch.setattr(server, 'live_feed', lambda cfg: {'mode':'live','jobs':[], 'updated_at':400})
    assert {j['id'] for j in server.payload(cfg)['jobs']} == {'allowed','child'}


def test_saved_tool_activity_is_past_tense_and_keeps_private_bodies_out(tmp_path):
    db = fixture_db(tmp_path)
    c = sqlite3.connect(db)
    calls = json.dumps([{'function':{'name':'terminal','arguments':'PRIVATE TOOL ARGUMENTS'}}])
    c.execute('INSERT INTO messages VALUES (6,?,?,?,?,?,?,?,?,?)', ('child','system','PRIVATE SYSTEM PROMPT',104,None,None,None,None,None))
    c.execute('INSERT INTO messages VALUES (7,?,?,?,?,?,?,?,?,?)', ('child','assistant','',105,None,calls,'tool_calls',None,'PRIVATE REASONING'))
    c.execute('INSERT INTO messages VALUES (8,?,?,?,?,?,?,?,?,?)', ('child','tool','PRIVATE RAW OUTPUT',106,'terminal',None,None,None,None))
    c.commit(); c.close()
    child = next(j for j in server.saved_jobs(db, ['allowed']) if j['id']=='child')
    assert child['status'] == 'observed'
    assert 'PRIVATE' not in json.dumps(child)
    assert child['events'][0]['text'] == 'Called terminal.'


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
