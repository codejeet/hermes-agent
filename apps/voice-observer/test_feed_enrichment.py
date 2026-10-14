"""Regression: live presence must not discard richer public saved activity."""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location('enrichment_fixture', Path(__file__).with_name('test_server.py'))
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
server = module.server


def test_exact_link_enriches_live_tools_and_keeps_missing_commentary(tmp_path, monkeypatch):
    _, cfg = module.scoped_fixture(tmp_path)
    live_event = {'kind':'tool_started','at':102.1,'tool':'read_file','text':'Running read_file.'}
    saved = {'id':'allowed','parent_id':None,'updated_at':104,'events':[
        {'kind':'tool_started','at':102,'tool':'read_file','text':'Called read_file.\npath: src/widget.py'},
        {'kind':'commentary','at':103,'text':'Found the missing widget.'}]}
    monkeypatch.setattr(server,'saved_jobs',lambda *a: [saved])
    monkeypatch.setattr(server,'live_feed',lambda cfg: {'mode':'live','updated_at':105,'jobs':[
        {'id':'live','session_id':'allowed','status':'running','updated_at':105,'events':[live_event]}]})
    job = server.payload(cfg)['jobs'][0]
    assert job['status'] == 'running'
    assert len(job['events']) == 2
    assert 'src/widget.py' in job['events'][0]['text']
    assert job['events'][1]['text'] == 'Found the missing widget.'
    assert live_event['text'] == 'Running read_file.', 'never mutate registry snapshot'


def test_enrichment_preserves_event_id_across_delayed_persistence():
    live = [{'kind':'tool_started','at':20.1,'tool':'skill_view','text':'Running skill_view.'}]
    saved = [{'kind':'tool_started','at':20,'tool':'skill_view','text':'Called skill_view.\nname: hermes-agent'}]
    before = server.merge_events(live, [])
    after = server.merge_events(live, saved)
    assert len(after) == 1
    assert before[0]['id'] == after[0]['id']
    assert 'hermes-agent' in after[0]['text']


def test_merge_does_not_pair_different_calls_or_lose_errors():
    live = [
        {'kind':'tool_started','at':20.1,'tool':'read_file','text':'Running read_file.'},
        {'kind':'tool_started','at':20.2,'tool':'read_file','text':'Running read_file.'},
        {'kind':'tool_failed','at':21,'tool':'terminal','text':'terminal reported an error.','exit_code':1},
        {'kind':'commentary','at':22,'text':'Checking it.'}]
    saved = [
        {'kind':'tool_started','at':20,'tool':'read_file','text':'Called read_file.\npath: src/a.py'},
        {'kind':'tool_started','at':20,'tool':'read_file','text':'Called read_file.\npath: src/b.py'},
        {'kind':'tool_completed','at':21.1,'tool':'terminal','text':'terminal returned.'},
        {'kind':'commentary','at':22.1,'text':'Checking it.'},
        {'kind':'tool_started','at':30,'tool':'read_file','text':'Called read_file.\npath: src/c.py'}]
    result = server.merge_events(live, saved)
    assert len(result) == 5
    assert result[2]['kind'] == 'tool_failed' and result[2]['exit_code'] == 1
    assert 'reported an error' in result[2]['text']
    assert 'src/a.py' in result[0]['text'] and 'src/b.py' in result[1]['text']


def test_saved_details_cover_discord_preview_targets_not_arbitrary_bodies(tmp_path):
    import sqlite3
    db = module.fixture_db(tmp_path)
    calls = [{'function':{'name':name,'arguments':json.dumps(args)}} for name,args in [
        ('skill_view',{'name':'hermes-agent'}),
        ('web_extract',{'urls':['https://example.org/docs?token=PRIVATE']}),
        ('todo',{'todos':[{'content':'PRIVATE BODY','status':'in_progress'}]}),
        ('tool_call',{'name':'discord','arguments':{'action':'fetch_messages','channel_id':'PRIVATE'}}),
    ]]
    with sqlite3.connect(db) as c:
        c.execute('INSERT INTO messages VALUES (6,?,?,?,?,?,?,?,?,?)',('child','assistant','',104,None,json.dumps(calls),'tool_calls',None,None))
    job = next(j for j in server.saved_jobs(db,['allowed']) if j['id']=='child')
    text = json.dumps(job['events'])
    assert 'hermes-agent' in text
    assert 'https://example.org/docs' in text
    assert '1 task' in text
    assert 'discord' in text and 'fetch_messages' in text
    assert 'PRIVATE' not in text
