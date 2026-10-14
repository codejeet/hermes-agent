"""Parent-bound memory tools for delegated workers, without parent lifecycle writes.

The child keeps its own session/compressor. Only explicit memory tool calls use
this binding; child transcripts never synchronize into the parent's memory peer.
This preserves the parent's policy, not an OS sandbox for arbitrary Python tools.
"""
from __future__ import annotations

import copy
import json
import threading

from hermes_constants import get_hermes_home

_SCOPE_FIELDS = ('_memory_access_home', '_memory_access_platform', '_user_id', '_user_id_alt', '_chat_id',
                 '_thread_id', '_gateway_session_key')
# Mixed read/write tools need argument-level checks as well as schema filtering.
_READ_TOOLS = frozenset({'session_search', 'honcho_profile', 'honcho_search',
    'honcho_context', 'honcho_reasoning', 'lcm_grep', 'lcm_recall', 'lcm_query_state',
    'lcm_compute', 'lcm_compile_evidence', 'lcm_evidence_pack', 'lcm_retrieve',
    'lcm_recent', 'lcm_load_session', 'lcm_describe', 'lcm_expand',
    'lcm_expand_query', 'lcm_status', 'lcm_inspect', 'lcm_doctor'})


def _scope(agent):
    return tuple(getattr(agent, field, None) for field in _SCOPE_FIELDS)


class DelegatedMemoryAccess:
    def __init__(self, parent, child, names, engine_names, *, read_only):
        self.parent, self.child = parent, child
        self.names = frozenset(names)
        self.engine_names = frozenset(engine_names)
        self.parent_engine_grant = frozenset(engine_names) & parent.valid_tool_names
        self.scope = _scope(parent)
        self.read_only = read_only
        self.engine = getattr(parent, 'context_compressor', None)
        self.source_session_id = getattr(self.engine, 'current_session_id', None)
        # One lock per root binding, shared by siblings and nested delegates.
        previous = getattr(parent, '_delegated_memory_access', None)
        if previous is not None:
            self.lock = previous.lock
        else:
            if not hasattr(parent, '_delegated_memory_lock'):
                parent._delegated_memory_lock = threading.RLock()
            self.lock = parent._delegated_memory_lock

    def handles(self, name):
        return name in self.names or name == 'memory' or name.startswith(('honcho_', 'lcm_'))

    def call(self, name, args):
        def denied(message):
            return json.dumps({'error': message})
        if (_scope(self.parent) != self.scope or _scope(self.child) != self.scope
                or str(get_hermes_home().resolve()) != self.scope[0]):
            return denied('Memory access scope changed; ask the parent to start a new worker.')
        engine_granted = name in self.engine_names and bool(self.parent_engine_grant & self.parent.valid_tool_names)
        if name not in self.names or (name not in self.parent.valid_tool_names and not engine_granted):
            return denied(f'{name} was not granted to this worker.')
        if self.read_only and (name not in _READ_TOOLS or 'card' in args
                               or args.get('persist_view')):
            return denied('This worker has read-only memory access.')
        if name == 'session_search' and args.get('profile'):
            return denied('Workers cannot switch memory profiles.')
        # Nested delegation keeps the original source and any read-only ceiling.
        previous = getattr(self.parent, '_delegated_memory_access', None)
        if previous is not None and previous.handles(name):
            return previous.call(name, args)
        if name in self.engine_names and self.engine is not None:
            if getattr(self.engine, 'current_session_id', None) != self.source_session_id:
                return denied('The parent recall session changed; start a new worker.')
            # Do not pass child messages or invoke on_session_start on the parent.
            return self.engine.handle_tool_call(name, args, is_subagent=True)
        if name == 'session_search':
            from tools.session_search_tool import session_search
            db = self.parent._get_session_db_for_recall()
            if db is None:
                return denied('The parent session database is unavailable.')
            return session_search(**{k: v for k, v in args.items() if k != 'profile'},
                                  db=db, current_session_id=self.parent.session_id)
        with self.lock:
            manager = getattr(self.parent, '_memory_manager', None)
            if name == 'memory':
                from tools.memory_tool import memory_tool
                result = memory_tool(**args, store=self.parent._memory_store)
                if manager:
                    manager.notify_memory_tool_write(result, args)
                return result
            if manager and manager.has_tool(name):
                return manager.handle_tool_call(name, args)
        return denied(f'{name} has no initialized parent memory backend.')


def bind_delegated_memory(parent, child, *, read_only=False):
    """Install only tools the parent actually owns, before the child's first turn."""
    if parent is None or not isinstance(getattr(child, 'tools', None), list):
        return
    from agent.memory_manager import memory_provider_tools_enabled, normalize_tool_schema
    manager = getattr(parent, '_memory_manager', None)
    previous = getattr(parent, '_delegated_memory_access', None)
    engine_names = set(getattr(parent, '_context_engine_tool_names', ()))
    # Some plugins also register their schemas globally, so the init deduper
    # may not have recorded the name as engine-owned.
    engine = getattr(parent, 'context_compressor', None)
    engine_schemas = []
    if engine is not None:
        engine_schemas = [schema for raw in engine.get_tool_schemas()
                          if (schema := normalize_tool_schema(raw)) is not None]
        engine_names.update(s.get('name') for s in engine_schemas)
    disabled = getattr(child, 'disabled_toolsets', None)
    if read_only and disabled:
        disabled = [name for name in disabled if name != 'memory']
    memory_enabled = memory_provider_tools_enabled(
        getattr(child, 'enabled_toolsets', None), disabled)
    candidates = {}
    for tool in getattr(parent, 'tools', ()):
        name = tool.get('function', {}).get('name')
        if (name in {'memory', 'session_search'} or name in engine_names
                or manager and manager.has_tool(name)
                or previous and previous.handles(name)):
            candidates[name] = tool
    allowed = set(candidates) & set(parent.valid_tool_names)
    engine_enabled = (getattr(child, 'enabled_toolsets', None) is None
                      or 'context_engine' in child.enabled_toolsets)
    engine_enabled = engine_enabled and 'context_engine' not in (disabled or [])
    if engine_enabled and engine_names & parent.valid_tool_names:
        # Engines may intentionally expose expansion only to delegated readers.
        for raw in engine_schemas:
            candidates[raw['name']] = {'type': 'function', 'function': raw}
            allowed.add(raw['name'])
    for name in list(allowed):
        if name in engine_names:
            enabled = (engine_enabled or name in child.valid_tool_names)
            enabled = enabled and 'context_engine' not in (disabled or [])
        elif name == 'session_search':
            enabled = name in child.valid_tool_names
        else:
            enabled = memory_enabled
        if not enabled:
            allowed.remove(name)
    if read_only:
        allowed &= _READ_TOOLS
    access = DelegatedMemoryAccess(parent, child, allowed, engine_names, read_only=read_only)
    child._delegated_memory_access = access
    # Remove auto-registered unbound memory schemas, then install bound copies.
    child.tools = [t for t in child.tools if not access.handles(t['function']['name'])]
    child.valid_tool_names = {t['function']['name'] for t in child.tools}
    for name in sorted(allowed):
        tool = copy.deepcopy(candidates[name])
        if read_only:
            props = tool['function'].get('parameters', {}).get('properties', {})
            props.pop('card', None)
            props.pop('persist_view', None)
        child.tools.append(tool)
        child.valid_tool_names.add(name)
    if memory_enabled and _scope(child) == access.scope:
        # Frozen prompt snapshot only; durable writes go through call(), not this copy.
        child._memory_store = copy.deepcopy(getattr(parent, '_memory_store', None))
        child._memory_enabled = getattr(parent, '_memory_enabled', False)
        child._user_profile_enabled = getattr(parent, '_user_profile_enabled', False)
