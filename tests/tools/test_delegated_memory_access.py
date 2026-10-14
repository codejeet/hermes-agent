"""Behavioral coverage for owner-bound child recall and durable writes."""
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from tools.memory_tool import MemoryStore, MEMORY_SCHEMA


def schema(name, properties=None):
    return {'type': 'function', 'function': {'name': name, 'description': name,
            'parameters': {'type': 'object', 'properties': properties or {}}}}


@pytest.fixture
def agents(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = MemoryStore(memory_char_limit=10000)
    store.load_from_disk()
    calls = []
    class Provider:
        def has_tool(self, name):
            return name.startswith('honcho_')
        def handle_tool_call(self, name, args):
            calls.append((name, args))
            return json.dumps({'peer': 'verified-owner', 'read': not args.get('card')})
        def notify_memory_tool_write(self, *args, **kwargs):
            pass
    class Engine:
        current_session_id = 'linked-parent'
        def get_tool_schemas(self, **kwargs):
            return [schema('lcm_grep')['function'], schema('lcm_expand')['function']]
        def handle_tool_call(self, name, args, **kwargs):
            assert not kwargs.get('messages'), 'child transcript must not enter parent memory'
            return json.dumps({'session_id': self.current_session_id, 'match': 'approved fixture fact'})
    tools = [{'type':'function','function': MEMORY_SCHEMA}, schema('session_search'),
             schema('honcho_profile', {'peer': {'type':'string'}, 'card': {'type':'array'}}),
             schema('honcho_conclude'), schema('lcm_grep'), schema('lcm_expand')]
    def agent(sid):
        return SimpleNamespace(session_id=sid, _memory_access_home=str(tmp_path.resolve()),
            _user_id='verified-owner', _user_id_alt=None, _chat_id='chat', _thread_id='thread',
            _gateway_session_key='exact-chat-key', _memory_manager=None, _memory_store=None,
            _context_engine_tool_names={'lcm_grep','lcm_expand'},
            enabled_toolsets=['hermes-discord'], disabled_toolsets=[],
            tools=list(tools), valid_tool_names={t['function']['name'] for t in tools})
    parent, child = agent('linked-parent'), agent('child')
    parent._memory_store, parent._memory_manager = store, Provider()
    parent.context_compressor = Engine()
    return parent, child, calls


def bind(parent, child, read_only=False):
    from agent.delegated_memory import bind_delegated_memory
    bind_delegated_memory(parent, child, read_only=read_only)
    return child._delegated_memory_access


def test_child_gets_source_bound_recall_without_parent_lifecycle(agents):
    parent, child, calls = agents
    access = bind(parent, child)
    assert {'memory','honcho_profile','honcho_conclude','lcm_grep','lcm_expand'} <= child.valid_tool_names
    assert child._memory_manager is None  # no child sync/shutdown of the parent's provider
    result = json.loads(access.call('lcm_grep', {'query':'approved'}))
    assert result['session_id'] == parent.session_id
    assert json.loads(access.call('honcho_profile', {}))['peer'] == parent._user_id
    assert calls == [('honcho_profile', {})]


def test_parallel_child_writes_merge_and_do_not_change_prompt(agents):
    parent, child, _ = agents
    access = bind(parent, child)
    before = parent._memory_store.format_for_system_prompt('memory')
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda i: json.loads(access.call('memory', {
            'action':'add', 'target':'memory', 'content':f'fixture preference {i}'})), range(16)))
    assert all(r['success'] for r in results)
    reloaded = MemoryStore(memory_char_limit=10000)
    reloaded.load_from_disk()
    assert set(reloaded.memory_entries) == {f'fixture preference {i}' for i in range(16)}
    assert parent._memory_store.format_for_system_prompt('memory') == before


@pytest.mark.parametrize('name,args', [('memory', {'action':'add','content':'bad'}),
    ('honcho_profile', {'card':['bad']}), ('honcho_conclude', {'conclusion':'bad'}),
    ('lcm_compile_evidence', {'persist_view':True})])
def test_read_only_child_rejects_writes_at_dispatch(agents, name, args):
    parent, child, calls = agents
    access = bind(parent, child, read_only=True)
    assert 'memory' not in child.valid_tool_names
    assert 'honcho_conclude' not in child.valid_tool_names
    assert 'card' not in next(t['function']['parameters']['properties'] for t in child.tools
        if t['function']['name']=='honcho_profile')
    assert 'error' in json.loads(access.call(name, args))
    assert calls == []
    assert parent._memory_store.memory_entries == []


@pytest.mark.parametrize('field,value', [('_user_id','different-owner'),
    ('_user_id_alt','different-alt'),('_chat_id','different-chat'),('_thread_id','different-thread'),
    ('_memory_access_platform','different-platform'),
    ('_gateway_session_key','different-scope'),('_memory_access_home','/other-profile')])
def test_changed_child_scope_cannot_read_parent(agents, field, value):
    parent, child, calls = agents
    access = bind(parent, child)
    setattr(child, field, value)
    assert 'error' in json.loads(access.call('honcho_profile', {}))
    assert calls == []


def test_profile_switch_and_parent_rollover_fail_closed(agents, monkeypatch):
    parent, child, calls = agents
    access = bind(parent, child)
    monkeypatch.setenv('HERMES_HOME', '/other-profile')
    assert 'error' in json.loads(access.call('honcho_profile', {}))
    monkeypatch.setenv('HERMES_HOME', parent._memory_access_home)
    parent.context_compressor.current_session_id = 'different-session'
    assert 'error' in json.loads(access.call('lcm_grep', {'query':'approved'}))


def test_no_parent_tool_grant_no_child_capability(agents):
    parent, child, calls = agents
    parent.valid_tool_names -= {'honcho_profile', 'memory'}
    access = bind(parent, child)
    assert 'honcho_profile' not in child.valid_tool_names
    assert 'memory' not in child.valid_tool_names
    assert 'error' in json.loads(access.call('honcho_profile', {}))
    assert calls == []


def test_requested_toolsets_do_not_gain_unrequested_memory(agents):
    parent, child, calls = agents
    child.enabled_toolsets = ['terminal']
    child.tools = []
    child.valid_tool_names = set()
    access = bind(parent, child)
    assert child.tools == []
    assert 'error' in json.loads(access.call('honcho_profile', {}))


def test_disabled_engine_cannot_be_readded_by_parent_binding(agents):
    parent, child, _ = agents
    child.enabled_toolsets = ['memory', 'context_engine']
    child.disabled_toolsets = ['context_engine']
    access = bind(parent, child)
    assert 'lcm_grep' not in child.valid_tool_names
    assert 'error' in json.loads(access.call('lcm_grep', {'query':'approved'}))


def test_engine_wrapped_schema_uses_host_normalization(agents):
    parent, child, _ = agents
    parent.context_compressor.get_tool_schemas = lambda: [schema('lcm_grep')]
    child.enabled_toolsets = ['context_engine']
    access = bind(parent, child)
    assert json.loads(access.call('lcm_grep', {'query':'approved'}))['session_id'] == parent.session_id


def test_real_child_construction_and_tool_dispatch(tmp_path, monkeypatch):
    from run_agent import AIAgent
    from tools.delegate_tool import _build_child_agent
    from agent.delegation_context import delegated_child_context
    from gateway.session_context import scoped_current_session_id, get_session_env
    from hermes_state import SessionDB

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    db = SessionDB(db_path=tmp_path / 'state.db')
    parent = AIAgent(model='test-model', provider='openrouter', api_key='test-key',
        base_url='https://example.invalid/v1', quiet_mode=True, skip_context_files=True,
        enabled_toolsets=['memory', 'session_search'], session_id='parent-memory-test',
        session_db=db, platform='telegram', user_id='verified-employee',
        user_id_alt='stable-alt', chat_id='business-chat', thread_id='business-topic',
        gateway_session_key='employee-business-key',
        ephemeral_system_prompt='Business work only. No owner private correspondence.')
    parent._memory_store = MemoryStore(memory_char_limit=10000)
    parent._memory_store.load_from_disk()
    parent._memory_enabled = True
    class Engine:
        current_session_id = parent.session_id
        def get_tool_schemas(self):
            return [schema('lcm_status')['function']]
        def handle_tool_call(self, name, args, **kwargs):
            return json.dumps({'source': self.current_session_id})
    parent.context_compressor = Engine()
    parent._context_engine_tool_names = {'lcm_status'}
    parent.tools.append(schema('lcm_status'))
    parent.valid_tool_names.add('lcm_status')
    parent.enabled_toolsets.append('context_engine')
    try:
        with scoped_current_session_id(parent.session_id):
            child = _build_child_agent(task_index=0, goal='Read business context', context=None,
                toolsets=None, model=None, max_iterations=2, task_count=1, parent_agent=parent)
            assert get_session_env('HERMES_SESSION_ID') == parent.session_id
        assert child.session_id != parent.session_id
        assert child._user_id == 'verified-employee'
        assert child._user_id_alt == 'stable-alt'
        assert child._chat_id == 'business-chat'
        assert child._thread_id == 'business-topic'
        assert child._gateway_session_key == parent._gateway_session_key
        assert 'No owner private correspondence.' in child.ephemeral_system_prompt
        assert '"user_id": "verified-employee"' in child.ephemeral_system_prompt
        assert '"platform": "telegram"' in child.ephemeral_system_prompt
        assert child.load_soul_identity
        assert child._memory_enabled
        assert 'lcm_status' in child.valid_tool_names
        assert json.loads(parent._invoke_tool('lcm_status', {}, 'test')) == {'source': parent.session_id}
        with delegated_child_context(child.session_id):
            assert json.loads(child._invoke_tool('lcm_status', {}, 'test')) == {'source': parent.session_id}
            result = child._invoke_tool('memory', {'action':'add', 'target':'memory',
                'content':'Fixture business preference'}, 'test')
        assert json.loads(result)['success']
        assert parent._memory_store.memory_entries == ['Fixture business preference']
        assert child._memory_store.memory_entries == []
        for mode in ('sequential', 'concurrent'):
            messages = []
            request = SimpleNamespace(content='', tool_calls=[SimpleNamespace(
                id='probe-'+mode, function=SimpleNamespace(name='lcm_status', arguments='{}'))])
            with delegated_child_context(child.session_id):
                getattr(child, '_execute_tool_calls_'+mode)(request, messages, 'test')
            assert json.loads(messages[-1]['content']) == {'source':parent.session_id}
    finally:
        db.close()
