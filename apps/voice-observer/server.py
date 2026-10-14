"""Read-only, source-scoped voice work observer. Loopback + private Tailscale Serve.

The saved bridge reads explicit verified roots, exact-owner voice sessions and
bounded descendants. It projects public assistant updates and structural tool names,
never user/system worker prompts, reasoning, tool arguments or raw output bodies.
Live snapshots and saved worker activity coexist; only live status proves liveness.
"""
from __future__ import annotations
import argparse
import json
import re
import sqlite3
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agent.redact import redact_sensitive_text


def public_text(value, limit=6000):
    if not isinstance(value, str):
        return ''
    if any(marker in value.lower() for marker in ('<think', '<reasoning', 'reasoning_content', 'reasoning_delta')):
        return '[Non-public detail omitted]'
    return redact_sensitive_text(value[:32768], force=True, redact_url_credentials=True).strip()[:limit]


def unpack(value):
    try:
        return json.loads(value or 'null')
    except (TypeError, ValueError):
        return None


OWNER_FIELDS = ('profile', 'platform', 'chat_id', 'user_id', 'thread_id',
                'scope_id', 'parent_chat_id', 'user_id_alt', 'chat_id_alt')
SESSION_FIELDS = 'id,parent_session_id,started_at,ended_at,end_reason'
SOURCE_FIELDS = ('source', 'user_id', 'session_key', 'chat_id', 'thread_id', 'origin_json')


def owner_values(owner):
    if not isinstance(owner, dict) or set(owner) - set(OWNER_FIELDS):
        return None
    values = {key: owner.get(key, '') for key in OWNER_FIELDS}
    if not all(isinstance(v, str) for v in values.values()):
        return None
    return values if all(values[k] for k in OWNER_FIELDS[:4]) else None


def source_matches(row, owner, *, inherited=False):
    """A lineage edge can inherit missing identity, but never override a conflict."""
    data = dict(row)
    for column, field in (('source','platform'), ('user_id','user_id'),
                          ('chat_id','chat_id'), ('thread_id','thread_id')):
        value = data.get(column)
        if inherited and column == 'source' and value == 'subagent':
            continue
        if value not in (None, '') and value != owner[field]:
            return False
    origin = unpack(data.get('origin_json'))
    if origin is None:
        return inherited and data.get('origin_json') in (None, '')
    if not isinstance(origin, dict):
        return False
    # Optional scope fields must match too, including independently present guild IDs.
    for key in OWNER_FIELDS:
        expected = owner[key]
        if key == 'profile' and key not in origin:
            continue  # Profile is established by the exact database path.
        actual = origin.get(key) or ''
        if key == 'scope_id' and not actual:
            actual = origin.get('guild_id') or ''
        if actual != expected:
            return False
    if origin.get('guild_id') and origin['guild_id'] != owner['scope_id']:
        return False
    return True


def session_rows(c, allowed, owner, live_roots):
    columns = {r['name'] for r in c.execute('PRAGMA table_info(sessions)')}
    scoped = set(SOURCE_FIELDS) <= columns
    selected = SESSION_FIELDS + (',' + ','.join(SOURCE_FIELDS) if scoped else '')
    roots = {}
    # A fresh exact-owner feed can explicitly authorize its own worker session.
    # Never grant this from offline snapshots, guesses, or unscoped HTTP input.
    candidates = list(dict.fromkeys([*live_roots, *allowed]))[:32]
    if candidates:
        marks = ','.join('?' for _ in candidates)
        for row in c.execute(f'SELECT {selected} FROM sessions WHERE id IN ({marks}) LIMIT 32', candidates):
            if row['id'] not in allowed and (not scoped or not owner or row['source'] != owner['platform']):
                continue
            # Explicit server-configured roots are source-verified legacy grants.
            if owner is None or not scoped or source_matches(row, owner, inherited=True):
                roots[row['id']] = row
    if owner and scoped:
        # Indexed/exact source query first, never a global voice-session scan.
        rows = c.execute(f'''SELECT {selected} FROM sessions
            WHERE source=? AND user_id=? AND chat_id=? AND COALESCE(thread_id,'')=?
              AND (id GLOB 'voice_*' OR instr(session_key, ':voice-job:') > 0)
            ORDER BY started_at DESC LIMIT 128''',
            (owner['platform'], owner['user_id'], owner['chat_id'], owner['thread_id']))
        for row in rows:
            if source_matches(row, owner):
                roots[row['id']] = row
                if len(roots) >= 32:
                    break
    if owner and scoped:
        # Exact routing keys are learned only from independently verified origins.
        keys = list({r['session_key'] for r in roots.values()
                     if r['session_key'] and source_matches(r, owner)})[:32]
        if keys:
            marks = ','.join('?' for _ in keys)
            rows = c.execute(f'''SELECT {selected} FROM sessions
                WHERE source=? AND session_key IN ({marks})
                  AND (id GLOB 'voice_*' OR instr(session_key, ':voice-job:') > 0)
                ORDER BY started_at DESC LIMIT 128''', [owner['platform'], *keys])
            for row in rows:
                if source_matches(row, owner):
                    roots[row['id']] = row
                    if len(roots) >= 32:
                        break
    sessions = dict(roots)
    frontier = list(roots)
    # Bound depth, breadth, rows and wall-clock time, preserving parents before children.
    for _ in range(8):
        if not frontier or len(sessions) >= 128:
            break
        marks = ','.join('?' for _ in frontier)
        rows = c.execute(f'''SELECT {selected} FROM sessions
            WHERE parent_session_id IN ({marks}) ORDER BY started_at DESC LIMIT ?''',
            [*frontier, 128 - len(sessions)]).fetchall()
        frontier = []
        for row in rows:
            if row['id'] in sessions:
                continue
            if owner and scoped and not source_matches(row, owner, inherited=True):
                continue
            sessions[row['id']] = row
            frontier.append(row['id'])
    return list(sessions.values())


def tool_detail(name, args):
    """Safe display targets, including the wrappers seen in Discord progress."""
    from gateway.voice_jobs import _tool_detail, _activity_text
    detail = _tool_detail(name, args)
    if detail or not isinstance(args, dict):
        return detail
    if name in ('skill_view', 'tool_describe'):
        return _activity_text(args.get('name'))
    if name == 'tool_call':
        target = _activity_text(args.get('name'))
        inner = args.get('arguments')
        action = _activity_text(inner.get('action')) if isinstance(inner, dict) else ''
        return ' · '.join(p for p in (target, action) if p)
    if name == 'web_extract' and isinstance(args.get('urls'), list):
        return ' · '.join(filter(None, (_activity_text(u.split('?', 1)[0].split('#', 1)[0])
            for u in args['urls'][:5] if isinstance(u, str))))[:400]
    if name == 'todo' and isinstance(args.get('todos'), list):
        return f"Updating {len(args['todos'])} task(s)"
    return ''


def merge_events(live, saved):
    """Enrich one EXACT-session pair; never use content/timing to authorize a job.

    Old callbacks lack call IDs, so adjacent same-tool events pair one-to-one.
    Keep live times/identity/status and metadata, then add missing saved history.
    No raw tool bodies enter either input.
    """
    def identity(event, source):
        return event.get('id') or source + ':' + json.dumps([
            event.get('at'), event.get('kind'), event.get('tool'), event.get('text')], ensure_ascii=True)

    def family(event):
        kind = event.get('kind')
        return 'tool_completed' if kind == 'tool_failed' else kind

    merged = [dict(e, id=identity(e, 'live')) for e in live]
    used = set()
    for event in saved:
        candidates = []
        for i, original in enumerate(live):
            if i in used or family(original) != family(event):
                continue
            if not isinstance(original.get('at'), (int, float)) or not isinstance(event.get('at'), (int, float)):
                continue
            distance = abs(original['at'] - event['at'])
            if family(event) in ('tool_started', 'tool_completed'):
                match = original.get('tool') == event.get('tool') and distance < 2
            else:
                match = original.get('text') == event.get('text') and distance < 10
            if match:
                candidates.append((distance, i))
        if candidates:
            _, i = min(candidates)
            used.add(i)
            # Only enrich a generic start line. Never overwrite live errors/results.
            tool = live[i].get('tool')
            if event.get('kind') == 'tool_started' and live[i].get('text') in (f'Running {tool}.', f'Called {tool}.'):
                merged[i]['text'] = event.get('text', merged[i]['text'])
        else:
            merged.append(dict(event, id=identity(event, 'saved')))
    return sorted(merged, key=lambda e: e.get('at') or 0)[-512:]


def saved_jobs(db_path, allowed, owner=None, live_roots=()):
    allowed = list(dict.fromkeys(s for s in allowed if isinstance(s, str)))[:32]
    if not allowed and not owner:
        return []
    with sqlite3.connect(f'file:{Path(db_path)}?mode=ro', uri=True, timeout=1) as c:
        c.row_factory = sqlite3.Row
        c.execute('PRAGMA query_only=ON')
        deadline = time.monotonic() + 0.5
        c.set_progress_handler(lambda: int(time.monotonic() > deadline), 5000)
        sessions = session_rows(c, allowed, owner, live_roots)
        jobs = []
        for s in sessions:
            # No reasoning / system prompt / raw tool output columns are selected.
            rows = c.execute('''SELECT id,role,
                CASE WHEN role='assistant' THEN content ELSE NULL END AS content,
                timestamp,tool_name,tool_calls,finish_reason,codex_message_items
                FROM messages WHERE session_id=? AND role IN ('assistant','tool')
                ORDER BY id DESC LIMIT 160''', (s['id'],)).fetchall()[::-1]
            root = not s['parent_session_id']
            request = 'Voice worker' if root else 'Delegated worker'
            events, result = [], ''
            for row in rows:
                # A past final response does not prove a resumed worker is finished.
                result = ''
                if row['role'] == 'assistant':
                    items = unpack(row['codex_message_items'])
                    visible = []
                    if isinstance(items, list):
                        for item in items:
                            if not isinstance(item, dict) or item.get('type') != 'message' or item.get('role') != 'assistant':
                                continue
                            phase = item.get('phase')
                            if phase not in ('commentary', 'final_answer'):
                                continue
                            if phase == 'final_answer' and row['tool_calls']:
                                continue
                            parts = item.get('content')
                            if not isinstance(parts, list):
                                continue
                            text = '\n'.join(public_text(p.get('text')) for p in parts if isinstance(p, dict) and p.get('type') == 'output_text')
                            if text:
                                visible.append((phase, text))
                    if not visible and row['content'] and not isinstance(items, list):
                        # Standard provider assistant content is public; private fields are excluded above.
                        phase = 'final_answer' if row['finish_reason'] == 'stop' and not row['tool_calls'] else 'commentary'
                        visible = [(phase, public_text(row['content']))]
                    for phase, text in visible:
                        if phase == 'final_answer':
                            result = text
                        events.append({'kind':'completed' if phase == 'final_answer' else 'commentary', 'at':row['timestamp'],'text':text})
                    calls = unpack(row['tool_calls'])
                    if isinstance(calls, list):
                        for call in calls[:50]:
                            fn = call.get('function', {}) if isinstance(call, dict) else {}
                            name = fn.get('name') if isinstance(fn, dict) else None
                            if isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,100}', name):
                                args = fn.get('arguments')
                                if isinstance(args, str):
                                    args = unpack(args)
                                detail = tool_detail(name, args)
                                text = f'Called {name}.' + ('\n' + detail if detail else '')
                                events.append({'kind':'tool_started','at':row['timestamp'],'text':text,'tool':name})
                elif row['role'] == 'tool':
                    name = row['tool_name']
                    if isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,100}', name):
                        events.append({'kind':'tool_completed','at':row['timestamp'],'text':f'{name} returned.','tool':name})
            status = 'completed' if result else 'observed'
            if s['end_reason'] in ('error', 'failed', 'cancelled', 'interrupted'):
                status = 'cancelled' if s['end_reason'] in ('cancelled','interrupted') else 'failed'
            public_goal = next((e['text'] for e in events if e['kind'] == 'commentary'), '')
            if public_goal:
                request = public_text(public_goal, 180)
            jobs.append({'id':s['id'],'session_id':s['id'],
                'parent_id':s['parent_session_id'], 'session_parent_id':s['parent_session_id'],
                'kind':'voice_worker' if root else 'delegated_worker',
                'request':request,'status':status,
                'created_at':s['started_at'],'updated_at':events[-1]['at'] if events else s['started_at'],
                'current_action':events[-1]['text'] if events and not result else '',
                'finding':'','approach':'','blocker':'','result_summary':result,'events':events[-120:], 'source':'saved'})
        return jobs


def live_feed(config):
    from gateway.voice_jobs import VoiceJobOwner
    from gateway.voice_job_feed import read_feed
    return read_feed(Path(config['home']), VoiceJobOwner(**config['owner']))


def payload(config):
    try:
        live = live_feed(config)
    except (ImportError, OSError, ValueError):
        live = {'mode':'awaiting_activation','updated_at':None,'jobs':[]}
    owner = owner_values(config.get('owner'))
    # An exact profile home is part of authorization, not a display preference.
    if 'owner' in config and (owner is None or owner['profile'] != str(config['home'])):
        return {**live, 'notice':'Saved activity scope could not be verified.'}
    try:
        allowed = list(config.get('saved_sessions', []))
        live_roots = []
        if owner is not None and live.get('mode') == 'live':
            # The feed reader has already verified every owner field. Its actual
            # runtime session IDs are provenance; request text never grants access.
            live_roots = [j['session_id'] for j in live.get('jobs', [])
                          if isinstance(j.get('session_id'), str)
                          and re.fullmatch(r'[A-Za-z0-9_-]{1,160}', j['session_id'])][:32]
        saved = saved_jobs(Path(config['home'])/'state.db', allowed, owner, live_roots)
    except sqlite3.Error:
        return {**live, 'saved_activity_error':'store_unavailable',
            'notice':'Saved worker activity is unavailable. Live feedback is unchanged; retrying automatically.'}
    labels = config.get('saved_labels', {})
    for job in saved:
        if job['id'] in labels:
            job['request'] = public_text(labels[job['id']], 1200)
    jobs: list[dict] = [dict(j, source='live') for j in live.get('jobs', [])]
    saved_ids = {j['id'] for j in saved}
    # Only explicit, independently authorized session identity can coalesce rows.
    # Duplicate/ambiguous links fail closed; request text and timestamps are not IDs.
    links = {}
    for job in jobs:
        sid = job.get('session_id')
        if isinstance(sid, str) and sid in saved_ids:
            links.setdefault(sid, []).append(job['id'])
    linked = {sid: ids[0] for sid, ids in links.items() if len(ids) == 1}
    by_id = {j['id']: j for j in jobs}
    for job in jobs:
        job['events'] = merge_events(job.get('events', []), [])
    for job in saved:
        if job['id'] in linked:
            target = by_id[linked[job['id']]]
            target['events'] = merge_events(target.get('events', []), job.get('events', []))
            continue
        job['parent_id'] = linked.get(job['parent_id'], job['parent_id'])
        jobs.append(job)
    updated = [j['updated_at'] for j in jobs if isinstance(j.get('updated_at'), (int,float))]
    if live.get('mode') == 'live':
        return {**live, 'jobs':jobs, 'updated_at':max([live.get('updated_at') or 0, *updated]),
            'notice':'Live voice feedback plus public saved worker updates. Observed workers are not verified running.'}
    if saved:
        return {**live, 'mode':'saved_activity', 'updated_at':max(updated, default=None), 'jobs':jobs,
            'notice':'Public saved worker updates. Observed does not mean running; full live feedback may need a gateway restart.'}
    return {**live, 'notice':'Waiting for voice work. Saved worker updates appear when their source can be verified.'}


def make_handler(config, html_path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # Do not turn user queries, headers, or identifiers into access logs.

        def send_body(self, status, body, content_type):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            host = self.headers.get('Host','').split(':')[0].lower()
            if host not in config.get('allowed_hosts', ['127.0.0.1','localhost']):
                self.send_body(403,b'Forbidden host','text/plain'); return
            path = urlsplit(self.path).path
            if path == '/health':
                self.send_body(200,b'{"ok":true}', 'application/json'); return
            if path == '/api/threads':
                try:
                    data = payload(config)
                except Exception:
                    self.send_body(503,b'{"error":"Activity feed unavailable"}', 'application/json'); return
                self.send_body(200,json.dumps(data,allow_nan=False).encode(),'application/json; charset=utf-8'); return
            if path == '/':
                self.send_body(200,html_path.read_bytes(),'text/html; charset=utf-8'); return
            self.send_body(404,b'Not found','text/plain')
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18192)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(config, Path(__file__).with_name('index.html')))
    print(f'Voice observer ready on loopback port {args.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
