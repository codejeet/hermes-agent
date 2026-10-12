"""Bounded decoded-PCM activity gate. No transcripts, models or audio retention."""
from collections import OrderedDict
import struct
import threading
import time


class PCMVoiceActivity:
    """160ms of energetic 48k stereo s16le PCM, with a 500ms cooldown.

    This is an energy gate, not semantic speech recognition. SocketReader may
    feed it from another thread. At most one loop callback and 64 identities
    are retained, regardless of packet rate or event-loop stalls.
    """
    def __init__(self, loop, on_activity):
        self._loop = loop
        self._on_activity = on_activity
        self._lock = threading.Lock()
        self._states = OrderedDict()
        self._pending = {}
        self._scheduled = False
        self._closed = False

    def feed(self, user_id, pcm, *, now=None):
        now = time.monotonic() if now is None else now
        # Opus frames are at most 120ms. Reject malformed/non-PCM input and
        # bound work even if a caller accidentally passes a whole recording.
        if not pcm or len(pcm) % 4 or len(pcm) > 23040:
            return
        with self._lock:
            if self._closed:
                return
            duration, last, notified = self._states.pop(user_id, (0, now, -float('inf')))
            if now - last > .1:
                duration = 0
            # Evaluate short subframes; a click within a large frame cannot
            # borrow that entire frame's duration to cross the threshold.
            for offset in range(0, len(pcm), 3840):
                chunk = pcm[offset:offset + 3840]
                samples = struct.iter_unpack('<h', chunk)
                energy = sum(sample[0] * sample[0] for sample in samples)
                if energy >= (len(chunk) // 2) * 300 ** 2:
                    duration += len(chunk) / 192000
                else:
                    duration = 0
            if duration >= .16 - 1e-9 and now - notified >= .5:
                notified = now
                if len(self._pending) < 64:
                    self._pending[user_id] = time.monotonic()
                if not self._scheduled:
                    self._scheduled = True
                    try:
                        self._loop.call_soon_threadsafe(self._dispatch)
                    except RuntimeError:  # loop already closed
                        self._scheduled = False
                        self._pending.clear()
            self._states[user_id] = (min(duration, .16), now, notified)
            while len(self._states) > 64:
                self._states.popitem(last=False)

    def _dispatch(self):
        with self._lock:
            # An event-loop stall must not turn old room noise into a stop of
            # speech that began much later. Store timestamps, never raw PCM.
            now = time.monotonic()
            users = [uid for uid, at in self._pending.items() if now - at <= .25] if not self._closed else []
            self._pending.clear()
            self._scheduled = False
        for user_id in users:
            self._on_activity(user_id)

    def close(self):
        with self._lock:
            self._closed = True
            self._states.clear()
            self._pending.clear()
