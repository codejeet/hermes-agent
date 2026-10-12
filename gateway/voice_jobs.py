"""Bounded, owner-scoped evidence for live voice jobs.

This is not a transcript or thinking-log store. Only intentionally public text
and structural tool status may enter it. Authorization remains at the gateway;
keys/owners must be built from the verified source, never from model output.
"""
from __future__ import annotations

import copy
import json
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from agent.redact import redact_sensitive_text
from hermes_constants import get_hermes_home
from gateway.voice_job_feed import VoiceJobFeedPublisher

_TERMINAL = frozenset({"completed", "failed", "cancelled"})
_SUMMARY_FIELDS = frozenset({"finding", "current_action", "approach", "blocker"})


def _public_text(value: Any, limit: int = 600) -> str:
    # No repr/str on arbitrary objects: they can contain private provider data.
    if not isinstance(value, str):
        return ""
    if len(value) > 8192 or "```" in value or any(
        marker in value.lower() for marker in
        ("<think", "<reasoning", "reasoning_content", "reasoning_delta")
    ):
        return "[Long or non-public detail omitted]"
    return redact_sensitive_text(value, force=True, redact_url_credentials=True).strip()[:limit]


@dataclass(frozen=True)
class VoiceJobOwner:
    profile: str
    platform: str
    chat_id: str
    user_id: str
    thread_id: str = ""
    scope_id: str = ""
    parent_chat_id: str = ""
    user_id_alt: str = ""
    chat_id_alt: str = ""

    def __post_init__(self):
        if not all(isinstance(v, str) and v.strip() for v in
                   (self.profile, self.platform, self.chat_id, self.user_id)):
            raise ValueError("voice job requires verified requester, source and profile")

    @classmethod
    def from_source(cls, source, *, profile: str) -> VoiceJobOwner:
        platform = getattr(source, "platform", "")
        platform = getattr(platform, "value", platform)
        def value(name):
            return str(getattr(source, name, None) or "")
        return cls(str(profile or ""), str(platform), value("chat_id"), value("user_id"),
                   value("thread_id"), value("scope_id") or value("guild_id"),
                   value("parent_chat_id"), value("user_id_alt"), value("chat_id_alt"))


@dataclass
class _Job:
    owner: VoiceJobOwner
    data: dict
    events: deque
    key: str = ""
    agent: Any = None
    pending: list[str] = field(default_factory=list)
    lock: Any = field(default_factory=threading.RLock)


class VoiceJobRegistry:
    """Short map lock + per-job locks; never holds a gateway/agent-wide lock.

    Live records are never evicted. Capacity rejects new work; terminal records
    expire on access and may be evicted first for space. A lazy, best-effort
    exporter publishes only public snapshots off-thread; no model call, disk
    read, hidden log hook or cancellation mechanism is used.
    """

    def __init__(self, *, max_jobs_per_owner=12, max_jobs=128, max_events=32,
                 retention_seconds=1800, clock: Callable[[], float] = time.time):
        if min(max_jobs_per_owner, max_jobs, max_events, retention_seconds) <= 0:
            raise ValueError("voice job bounds must be positive")
        self._per_owner = max_jobs_per_owner
        self._max_jobs = max_jobs
        self._max_events = max_events
        self._retention = retention_seconds
        self._clock = clock
        self._lock = threading.RLock()
        self._jobs: dict[str, _Job] = {}
        self._keys: dict[str, str] = {}
        # Capture the profile home now, never from a background thread's later
        # environment (particularly important for isolated tests/profiles).
        self._feed = VoiceJobFeedPublisher(self, get_hermes_home())

    def close_feed(self):
        """Stop the optional dashboard exporter; does not stop any real jobs."""
        self._feed.close()

    def _remove(self, job_id):
        job = self._jobs.pop(job_id)
        if job.key:
            self._keys.pop(job.key, None)

    def _prune(self):
        now = self._clock()
        for job_id, job in list(self._jobs.items()):
            if job.data["status"] in _TERMINAL and now - job.data["updated_at"] >= self._retention:
                self._remove(job_id)

    def _get(self, owner, job_id):
        with self._lock:
            self._prune()
            job = self._jobs.get(job_id)
            return job if job is not None and job.owner == owner else None

    def _event(self, job, kind, text="", **fields):
        now = self._clock()
        job.data["updated_at"] = now
        job.events.append({"kind": kind, "at": now, "text": text, **fields})
        self._feed.mark_dirty()

    @staticmethod
    def _snapshot(job):
        with job.lock:
            return copy.deepcopy({**job.data, "events": list(job.events)})

    def create(self, owner: VoiceJobOwner, request: str) -> dict:
        if not isinstance(owner, VoiceJobOwner):
            raise ValueError("verified voice owner required")
        with self._lock:
            self._prune()
            own = [j for j in self._jobs.values() if j.owner == owner]
            while len(own) >= self._per_owner or len(self._jobs) >= self._max_jobs:
                candidates = own if len(own) >= self._per_owner else list(self._jobs.values())
                terminal = [j for j in candidates if j.data["status"] in _TERMINAL]
                if not terminal:
                    raise ValueError("voice job capacity reached")
                victim = min(terminal, key=lambda j: j.data["updated_at"])
                self._remove(victim.data["id"])
                own = [j for j in self._jobs.values() if j.owner == owner]
            job_id, now = uuid.uuid4().hex[:16], self._clock()
            data = dict(id=job_id, request=_public_text(request), status="queued",
                        created_at=now, updated_at=now, finding="", current_action="",
                        approach="", blocker="", result_summary="")
            job = _Job(owner, data, deque(maxlen=self._max_events))
            self._event(job, "queued", "Waiting for worker.")
            self._jobs[job_id] = job
        self._feed.start()
        return self._snapshot(job)

    def attach_key(self, owner, job_id, key: str) -> bool:
        # Internal execution key, never returned in public snapshots.
        if not isinstance(key, str) or not key:
            return False
        with self._lock:
            job = self._get(owner, job_id)
            if job is None or job.key or key in self._keys or job.data["status"] != "queued":
                return False
            job.key = key
            self._keys[key] = job_id
            return True

    def snapshot(self, owner) -> list[dict]:
        with self._lock:
            self._prune()
            jobs = [j for j in reversed(list(self._jobs.values())) if j.owner == owner]
        return [self._snapshot(j) for j in jobs]

    def checkin(self, owner, job_id) -> dict | None:
        job = self._get(owner, job_id)
        return self._snapshot(job) if job else None

    def update_summary(self, owner, job_id, **summaries) -> bool:
        """Explicit PUBLIC summaries only. Unknown/private fields are refused."""
        if not summaries or not set(summaries).issubset(_SUMMARY_FIELDS):
            return False
        job = self._get(owner, job_id)
        if job is None:
            return False
        with job.lock:
            if job.data["status"] in _TERMINAL:
                return False
            safe = {k: _public_text(v) for k, v in summaries.items()}
            job.data.update(safe)
            self._event(job, "summary", **safe)
            return True

    def finish(self, owner, job_id, status, *, summary="") -> bool:
        if status not in _TERMINAL:
            raise ValueError("finish requires a terminal status")
        job = self._get(owner, job_id)
        if job is None:
            return False
        with job.lock:
            if job.data["status"] in _TERMINAL:
                return False
            if job.agent is not None and getattr(job.agent, "_pending_steer", None):
                self._event(job, "steer_unconsumed", "Worker finished before consuming pending steering.")
            job.data["result_summary"] = _public_text(summary)
            job.data["current_action"] = ""
            job.agent = None
            job.pending.clear()
            self._event(job, status, job.data["result_summary"])
            # Publish terminal only AFTER its timestamp/details. Pruning reads
            # this flag without the job lock, so a long-lived worker must not
            # look like a terminal record with an old running timestamp.
            job.data["status"] = status
            return True

    def steer(self, owner, job_id, text) -> dict:
        job = self._get(owner, job_id)
        if job is None:
            return {"status": "not_found", "job_id": job_id, "message": "Job not found."}
        with job.lock:
            if job.data["status"] in _TERMINAL:
                return {"status": "finished", "job_id": job_id, "message": "Job has already finished; steering was not sent."}
            if not isinstance(text, str) or not text.strip() or len(text) > 4000:
                return {"status": "rejected", "job_id": job_id, "message": "Steering must be 1–4000 characters."}
            if job.agent is None:
                if len(job.pending) >= 8:
                    return {"status": "rejected", "job_id": job_id, "message": "Steering queue is full."}
                job.pending.append(text.strip())
                self._event(job, "steer_queued", "Steering queued until the worker starts.")
                return {"status": "queued", "job_id": job_id, "message": "Queued until the worker starts."}
            return self._deliver_steer(job, text.strip())

    def _deliver_steer(self, job, text):
        job_id = job.data["id"]
        pending = getattr(job.agent, "_pending_steer", None)
        if isinstance(pending, str) and len(pending) + len(text) + 1 > 32007:
            return {"status": "rejected", "job_id": job_id, "message": "Worker steering buffer is full."}
        try:
            accepted = job.agent.steer(text)
        except Exception:
            accepted = False
        if job.data["status"] in _TERMINAL:
            return {"status": "finished", "job_id": job_id,
                    "message": "Job finished during steering; application is not confirmed."}
        status = "delivered" if accepted else "rejected"
        message = ("Delivered to worker for its next tool boundary; not yet confirmed consumed."
                   if accepted else "Worker did not accept steering.")
        self._event(job, "steer_" + status, message)
        return {"status": status, "job_id": job_id, "message": message}

    def run_conversation(self, owner, key, agent, message, **kwargs):
        """Internal gateway seam around the REAL synchronous worker lifetime.

        Does not construct an agent or alter prompts, policy, approvals, model,
        session writer or tool permissions. Unattached keys pass through.
        """
        with self._lock:
            job_id = self._keys.get(key)
        job = self._get(owner, job_id)
        if job is None:
            return agent.run_conversation(message, **kwargs)
        with job.lock:
            if job.data["status"] != "queued":
                raise ValueError("voice job worker was already started or finished")
            job.agent = agent
            job.data["status"] = "running"
            self._event(job, "running", "Worker started.")
            pending, job.pending = job.pending, []
            for text in pending:
                self._deliver_steer(job, text)

        callbacks = ("tool_start_callback", "tool_complete_callback", "interim_assistant_callback")
        originals = {name: getattr(agent, name, None) for name in callbacks}

        def record(kind, text, **fields):
            with job.lock:
                if job.data["status"] == "running":
                    if kind in {"commentary", "tool_started", "tool_completed", "tool_failed"}:
                        job.data["current_action"] = text
                    self._event(job, kind, text, **fields)

        def tool_name(name):
            return name if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", name) else "tool"

        def started(call_id, name, args, *extra, **kw):
            name = tool_name(name)
            record("tool_started", f"Running {name}.", tool=name)

        def completed(call_id, name, args, result, *extra, **kw):
            # Never retain args, snippets, stdout, content, error strings or
            # arbitrary result fields. A bounded JSON parse yields ONLY scalars
            # from an explicit structural allowlist; unknown outputs mean returned,
            # NOT succeeded. This also covers private file/read/terminal tools.
            name = tool_name(name)
            data = result if type(result) is dict else {}
            if isinstance(result, str) and len(result) <= 16384:
                try:
                    parsed = json.loads(result)
                    data = parsed if type(parsed) is dict else {}
                except (ValueError, TypeError):
                    pass
            metadata = {}
            if type(data.get("exit_code")) is int:
                metadata["exit_code"] = data["exit_code"]
            if type(data.get("success")) is bool:
                metadata["success"] = data["success"]
            failed = (data.get("success") is False or bool(data.get("error"))
                      or data.get("is_error") is True or metadata.get("exit_code", 0) != 0)
            record("tool_failed" if failed else "tool_completed",
                   f"{name} reported an error." if failed else f"{name} returned.",
                   tool=name, **metadata)

        def commentary(text, *extra, **kw):
            safe = _public_text(text)
            if safe:
                record("commentary", safe)

        def chain(name, observe):
            previous = originals[name]
            def callback(*args, **kw):
                observe(*args, **kw)
                if previous is not None:
                    return previous(*args, **kw)
            return callback

        try:
            for name, observer in zip(callbacks, (started, completed, commentary)):
                setattr(agent, name, chain(name, observer))
            result = agent.run_conversation(message, **kwargs)
            if not isinstance(result, dict):
                self.finish(owner, job_id, "failed", summary="Worker returned no result.")
            else:
                failed = (result.get("error") or result.get("failed") or
                          result.get("partial") or result.get("completed") is False)
                status = "cancelled" if result.get("interrupted") else "failed" if failed else "completed"
                summary = result.get("final_response") or ("Worker failed." if status == "failed" else "")
                with job.lock:
                    # AIAgent's finalizer drains late user steering out of its
                    # buffer into this result field. Observe only its presence,
                    # never retain/replay the returned instruction here.
                    if result.get("pending_steer") and job.data["status"] == "running":
                        self._event(job, "steer_unconsumed", "Worker finished before consuming pending steering.")
                    self.finish(owner, job_id, status, summary=summary)
            return result
        except BaseException:
            self.finish(owner, job_id, "failed", summary="Worker failed; no public result is available.")
            raise
        finally:
            for name, original in originals.items():
                setattr(agent, name, original)
