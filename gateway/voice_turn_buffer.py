"""Bounded, single-flight voice turns; controls bypass this buffer entirely."""
from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass, field
import logging
import time

logger = logging.getLogger(__name__)


@dataclass
class _Lane:
    pending: list = field(default_factory=list)
    first_at: float = 0
    last_at: float = 0
    task: asyncio.Task | None = None
    overflow: bool = False


class VoiceTurnBuffer:
    def __init__(self, *, quiet_seconds=0.0, max_wait_seconds=1.5, max_items=24,
                 max_chars=12000, max_lanes=64, max_age_seconds=30):
        self.quiet_seconds = quiet_seconds
        self.max_wait_seconds = max_wait_seconds
        self.max_items = max_items
        self.max_chars = max_chars
        self.max_lanes = max_lanes
        self.max_age_seconds = max_age_seconds
        self.lanes = {}

    def clear(self, matches):
        """Discard pending speech, never cancel accepted thinking/work."""
        for key, lane in self.lanes.items():
            if matches(key):
                lane.pending.clear()
                lane.overflow = False

    async def submit(self, key, event, handle, *, is_current=lambda: True, spawn=asyncio.create_task):
        lane = self.lanes.get(key)
        if lane is None:
            if len(self.lanes) >= self.max_lanes:
                logger.warning('Voice turn buffer at speaker capacity')
                return
            lane = self.lanes[key] = _Lane()
        now = time.monotonic()
        event = copy.copy(event)
        if lane.overflow:
            return
        if lane.pending and lane.pending[-1][0].text == event.text:
            return
        if not lane.pending:
            lane.first_at = now
        lane.last_at = now
        lane.pending.append((event, is_current, now))
        size = sum(len(e.text) for e, _, _ in lane.pending) + len(lane.pending) - 1
        if len(lane.pending) > self.max_items or size > self.max_chars:
            # Never remove qualifiers then execute the remaining command.
            lane.pending.clear()
            lane.overflow = True
            logger.warning('Voice pending batch overflow; discarded without execution')
            if lane.task is None:
                self.lanes.pop(key, None)
            return
        if lane.task is not None:
            return  # Receiver stays free: one bounded next batch, not N waiters.
        lane.task = spawn(self._drain(key, lane, handle))
        await asyncio.shield(lane.task)

    async def _drain(self, key, lane, handle):
        try:
            while lane.pending:
                while True:
                    delay = min(lane.last_at + self.quiet_seconds,
                                lane.first_at + self.max_wait_seconds) - time.monotonic()
                    if delay <= 0:
                        break
                    await asyncio.sleep(delay)
                batch, lane.pending = lane.pending, []
                now = time.monotonic()
                live = [e for e, current, at in batch if now - at <= self.max_age_seconds and current()]
                if not live:
                    continue
                merged = copy.copy(live[0])
                merged.text = '\n'.join(e.text for e in live)
                merged._hermes_voice_batch_count = len(live)
                logger.info('Voice input batch fragments=%d chars=%d wait_ms=%d',
                            len(live), len(merged.text), (now - batch[0][2]) * 1000)
                await handle(merged)
        finally:
            if self.lanes.get(key) is lane:
                self.lanes.pop(key, None)
