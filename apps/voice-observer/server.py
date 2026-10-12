"""Read-only, source-scoped voice work observer. Loopback + private Tailscale Serve.

The saved-activity bridge reads ONLY explicit session IDs and their descendants.
It never projects reasoning, system prompts, tool arguments or tool output bodies.
Live registry snapshots supersede the saved bridge after gateway activation.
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


def saved_jobs(db_path, allowed):
    allowed = [s for s in allowed if isinstance(s, str)][:32]
    if not allowed:
        return []
    with sqlite3.connect(f'file:{Path(db_path)}?mode=ro', uri=True, timeout=1) as c:
        c.row_factory = sqlite3.Row
        c.execute('PRAGMA query_only=ON')
        deadline = time.monotonic() + 0.5
        c.set_progress_handler(lambda: int(time.monotonic() > deadline), 5000)
        placeholders = ','.join('?' for _ in allowed)
        # Explicit lineage, not a global voice_* scan or prompt text matching.
        sessions = c.execute(f'''WITH RECURSIVE permitted(id) AS (
          SELECT id FROM sessions WHERE id IN ({placeholders})
          UNION SELECT s.id FROM sessions s JOIN permitted p ON s.parent_session_id=p.id
        ) SELECT s.id,s.parent_session_id,s.started_at,s.ended_at,s.end_reason
          FROM sessions s JOIN permitted p ON s.id=p.id ORDER BY s.started_at DESC LIMIT 32''', allowed).fetchall()
        jobs = []
        for s in sessions:
            # No reasoning / system prompt / raw tool output columns are selected.
            rows = c.execute('''SELECT id,role,
                CASE WHEN role IN ('user','assistant') THEN content ELSE NULL END AS content,
                timestamp,tool_name,tool_calls,finish_reason,codex_message_items
                FROM messages WHERE session_id=? ORDER BY id DESC LIMIT 160''', (s['id'],)).fetchall()[::-1]
            root = s['id'] in allowed
            request = 'Delegated thread'
            if root:
                first = c.execute("SELECT content FROM messages WHERE session_id=? AND role='user' ORDER BY id LIMIT 1", (s['id'],)).fetchone()
                request = public_text(first[0], 1200) if first else 'Voice thread'
            events, result = [], ''
            for row in rows:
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
                                events.append({'kind':'tool_started','at':row['timestamp'],'text':f'Running {name}.','tool':name})
                elif row['role'] == 'tool':
                    name = row['tool_name']
                    if isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,100}', name):
                        events.append({'kind':'tool_completed','at':row['timestamp'],'text':f'{name} returned.','tool':name})
            status = 'completed' if result else 'observed'
            if s['end_reason'] in ('error', 'failed', 'cancelled', 'interrupted'):
                status = 'cancelled' if s['end_reason'] in ('cancelled','interrupted') else 'failed'
            jobs.append({'id':s['id'],'parent_id':s['parent_session_id'], 'request':request,'status':status,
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
    if live.get('mode') == 'live':
        return {**live, 'notice':'Live voice thread feedback. Updates every second.'}
    try:
        saved = saved_jobs(Path(config['home'])/'state.db', config.get('saved_sessions', []))
    except sqlite3.Error:
        return {'mode':'offline','updated_at':None,'jobs':[], 'notice':'The activity store is unavailable. Retrying automatically.'}
    if saved:
        labels = config.get('saved_labels', {})
        for job in saved:
            if job['id'] in labels:
                job['request'] = public_text(labels[job['id']], 1200)
        return {'mode':'saved_activity','updated_at':max(j['updated_at'] for j in saved),'jobs':saved,
            'notice':'Saved activity is updating. The full live feed needs a gateway restart; older threads may not have a recorded final status.'}
    return {**live,'notice':'Waiting for the live voice feed. Restart the gateway once, then start a voice task.'}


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
