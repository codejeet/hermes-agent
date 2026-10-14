"""One owner-scoped durable Astra conversation, independent of the audio lane.

The identity is an internal writer key, never a synthetic platform/user identity.
Transcripts stay in the normal SessionDB; compression continuations are resolved
by SessionStore. Only writer leases live here, not a second conversation cache.
"""
from contextlib import asynccontextmanager
from dataclasses import asdict
import asyncio
import hashlib
import json
import sqlite3
import time
from pathlib import Path


def read_public_history(owner, session_id):
    """Read only the exact main's bounded public dialogue, never repair/write."""
    path = Path(owner.profile).resolve() / 'state.db'
    try:
        with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=.075) as db:
            deadline = time.monotonic() + .075
            db.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
            rows = db.execute('''SELECT role, substr(content,1,1000) FROM messages
                WHERE session_id=? AND role IN ('user','assistant')
                AND (tool_calls IS NULL OR tool_calls IN ('','[]','null'))
                AND content IS NOT NULL AND active=1 ORDER BY id DESC LIMIT 8''', (session_id,)).fetchall()
            return [{'role': role, 'content': text} for role, text in rows[::-1]]
    except (sqlite3.Error, OSError):
        return []



def main_identity(owner):
    digest = hashlib.sha256(json.dumps(asdict(owner), sort_keys=True).encode()).hexdigest()[:32]
    return 'voice_main_' + digest, 'voice:voice-job:main:' + digest


class MainWriters:
    def __init__(self):
        self.lanes = {}

    @asynccontextmanager
    async def hold(self, owner):
        if owner not in self.lanes:
            if len(self.lanes) >= 128:
                raise ValueError('Voice main writer capacity reached')
            self.lanes[owner] = [asyncio.Lock(), 0]
        lane = self.lanes[owner]
        lane[1] += 1
        try:
            async with lane[0]:
                yield main_identity(owner)
        finally:
            lane[1] -= 1
            if not lane[1]:
                self.lanes.pop(owner, None)
