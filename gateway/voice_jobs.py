"""Bounded, owner-scoped evidence for live voice jobs.

This is not a transcript or thinking-log store. Only intentionally public text,
allowlisted execution details and structural tool status may enter it.
Authorization remains at the gateway;
keys/owners must be built from the verified source, never from model output.
"""
from __future__ import annotations

import copy
import json
import re
import shlex
import threading
import time
import uuid
from collections import deque
from contextvars import ContextVar

# Inherited only across actual delegated execution, never recovered by a global
# session search. Each nesting level replaces this exact-parent capability.
_VOICE_PARENT = ContextVar('voice_public_parent', default=None)


def run_observed_voice_child(parent, child, **kwargs):
    binding = _VOICE_PARENT.get()
    if binding is None:
        return child.run_conversation(**kwargs)
    registry, owner, job_id, bound_agent = binding
    parent_id = getattr(parent, 'session_id', None)
    if (parent is not bound_agent or not isinstance(parent_id, str)
            or getattr(child, '_parent_session_id', None) != parent_id):
        return child.run_conversation(**kwargs)
    # Capacity affects observability only: it must not cancel authorized work.
    try:
        record = registry.create(owner, 'Delegated work')
    except ValueError:
        return child.run_conversation(**kwargs)
    key = 'voice-child:' + record['id']
    registry.attach_key(owner, record['id'], key)
    job = registry._get(owner, record['id'])
    with job.lock:
        job.data.update(parent_id=job_id, session_parent_id=parent_id,
                        kind='delegated_worker')
    return registry.run_conversation(owner, key, child, **kwargs)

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


# These are display projections, not permission checks. Unknown tools/fields and
# private sources stay structural-only. Never serialize arbitrary arguments.
_PRIVATE_DETAIL = re.compile(
    r"(?i)(?:\.hermes\b|\.env\b|\.ssh\b|\.aws\b|\.kube\b|"
    r"\b(?:private|secrets?|credentials?|memories|sessions|system_prompt|"
    r"reasoning_content|reasoning_delta)\b|\b(?:SOUL|MEMORY|USER)\.md\b|"
    r"\b(?:config|auth)\.(?:yaml|yml|json|toml)\b|<think|<reasoning)"
)
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
_DETAIL_FIELDS = {
    "read_file": ("path",), "write_file": ("path",), "patch": ("path", "mode"),
    "search_files": ("path", "pattern", "target"), "web_search": ("query",),
    "browser_navigate": ("url",), "browser_click": ("ref",),
    "browser_scroll": ("direction",), "browser_press": ("key",),
    "process": ("action", "session_id"),
}
# Only complete numeric test/build summary lines may leave stdout. Even a test
# runner can print private file contents, assertions, prompts or credentials.
_OPERATIONAL_LINE = re.compile(
    r"(?:[= ]*)?(?:\d+ (?:passed|failed|skipped|deselected|xfailed|xpassed|errors?|warnings?)"
    r"(?:, \d+ (?:passed|failed|skipped|deselected|xfailed|xpassed|errors?|warnings?))*"
    r" in \d+(?:\.\d+)?s(?: \([\d:]+\))?|"
    r"Tests:\s+(?:\d+ (?:passed|failed|skipped|total)[, ]*)+|"
    r"Test Suites:\s+(?:\d+ (?:passed|failed|skipped|total)[, ]*)+|"
    r"Time:\s+\d+(?:\.\d+)?\s*s|"
    r"(?:Build|Compilation) (?:succeeded|failed)\.?)(?:[= ]*)?"
)


def _activity_text(value, limit=400):
    if not isinstance(value, str) or len(value) > 8192:
        return ""
    value = _ANSI.sub("", value)
    value = "".join(c for c in value if c.isprintable() or c in "\n\t")
    value = re.sub(
        r"(?i)(--[\w-]*(?:key|token|password|passwd|secret|auth|cookie|credential)[\w-]*)(?:=|\s+)(?:'[^']*'|\"[^\"]*\"|\S+)",
        r"\1=[redacted]", value,
    )
    # Redact before clipping so a cut token cannot escape recognition.
    safe = _public_text(value, limit=8192)
    if _PRIVATE_DETAIL.search(safe) or safe == "[Long or non-public detail omitted]":
        return ""
    return safe[:limit]


def _terminal_detail(args):
    command = args.get("command")
    if not isinstance(command, str) or len(command) > 8192:
        return "", False
    if _PRIVATE_DETAIL.search(_public_text(command, limit=8192)):
        return "", False
    try:
        words = shlex.split(command)
    except ValueError:
        return "", False
    if not words:
        return "", False
    executable = words[0].rsplit("/", 1)[-1]
    # Shell scripts, inline interpreter programs, payloads and free text are
    # bodies, not activity metadata. Show only a known executable in that case.
    known = {"python", "python3", "pytest", "git", "npm", "pnpm", "yarn",
             "node", "curl", "make", "ruff", "tsc", "cargo", "go"}
    if executable not in known:
        return "", False
    if executable == "curl":
        # Headers, request bodies, cookies and opaque option values are never
        # shown. Endpoint URLs alone are enough to identify the network action.
        urls = [w.split("?", 1)[0].split("#", 1)[0] for w in words[1:]
                if w.startswith(("https://", "http://"))]
        return _activity_text("curl " + " ".join(urls)), False
    actions = {
        "git": {"status", "diff", "log", "show", "branch", "rev-parse", "fetch", "pull", "push", "add"},
        "npm": {"test", "run", "install", "ci"}, "pnpm": {"test", "run", "install", "build"},
        "yarn": {"test", "run", "install", "build"}, "cargo": {"test", "build", "check", "fmt"},
        "go": {"test", "build", "vet", "fmt"},
    }
    if executable in actions and (len(words) < 2 or words[1] not in actions[executable]):
        return f"{executable} (arguments omitted)", False
    unsafe = (any(c in command for c in "\n\r;|&<>`$") or
              any(w in {"-c", "-e", "--eval", "-d", "--data", "--data-raw",
                        "--data-binary", "--json", "-m", "--message", "-b",
                        "--cookie", "-u", "--user"} or w.startswith(("--data=", "--json=", "--eval="))
                  for w in words[1:]))
    is_test = executable == "pytest" or (
        executable in {"python", "python3"} and words[1:3] == ["-m", "pytest"])
    # Python -m pytest is a module invocation, not an inline program.
    if is_test and words[1:3] == ["-m", "pytest"]:
        unsafe = any(c in command for c in "\n\r;|&<>`$") or any(
            w in {"-c", "-e", "--eval"} for w in words[3:])
    if unsafe or (executable in {"python", "python3", "node"} and not is_test):
        return f"{executable} (arguments omitted)", False
    is_build = (executable in {"npm", "pnpm", "yarn", "cargo", "go", "make", "tsc"}
                and any(w in {"test", "build", "check"} for w in words[1:3]))
    safe = _activity_text(command, 300)
    workdir = _activity_text(args.get("workdir"), 80)
    return (safe + (f" (cwd: {workdir})" if safe and workdir else "")), bool(safe and (is_test or is_build))


def _tool_detail(name, args):
    if type(args) is not dict:
        return ""
    if name == "terminal":
        return _terminal_detail(args)[0]
    # If a file lookup is private, don't leak its search pattern either.
    path = args.get("path")
    if isinstance(path, str) and _PRIVATE_DETAIL.search(path):
        return ""
    parts = []
    for field in _DETAIL_FIELDS.get(name, ()):
        value = _activity_text(args.get(field), 300)
        if value:
            parts.append(f"{field}: {value}")
    return " · ".join(parts)[:400]


def _output_excerpt(name, args, data):
    if name != "terminal" or type(args) is not dict or not _terminal_detail(args)[1]:
        return ""
    output = data.get("output")
    if not isinstance(output, str) or len(output) > 65536:
        return ""
    lines = []
    for line in _ANSI.sub("", output).splitlines():
        line = line.strip()
        if len(line) <= 300 and _OPERATIONAL_LINE.fullmatch(line):
            safe = _activity_text(line, 300)
            if safe and safe not in lines:
                lines.append(safe)
            if len(lines) >= 8:
                break
    return "\n".join(lines)[:600]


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

    def __init__(self, *, max_jobs_per_owner=12, max_jobs=128, max_events=256,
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

    def _live_ancestors(self):
        # Called under the map lock. Keep exact-owner ancestry while any child
        # is live, even if the main turn has already returned to the listener.
        protected = set()
        for job in self._jobs.values():
            if job.data['status'] in _TERMINAL:
                continue
            parent_id = job.data.get('parent_id')
            while parent_id and parent_id not in protected:
                parent = self._jobs.get(parent_id)
                if parent is None or parent.owner != job.owner:
                    break
                protected.add(parent_id)
                parent_id = parent.data.get('parent_id')
        return protected

    def _prune(self):
        now = self._clock()
        protected = self._live_ancestors()
        for job_id, job in list(self._jobs.items()):
            if (job_id not in protected and job.data["status"] in _TERMINAL
                    and now - job.data["updated_at"] >= self._retention):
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

    def create(self, owner: VoiceJobOwner, request: str, *, kind='voice_worker') -> dict:
        if kind not in {'main', 'voice_worker'}:
            raise ValueError('Unknown voice execution kind')
        if not isinstance(owner, VoiceJobOwner):
            raise ValueError("verified voice owner required")
        with self._lock:
            self._prune()
            own = [j for j in self._jobs.values() if j.owner == owner]
            while len(own) >= self._per_owner or len(self._jobs) >= self._max_jobs:
                candidates = own if len(own) >= self._per_owner else list(self._jobs.values())
                protected = self._live_ancestors()
                terminal = [j for j in candidates if j.data["status"] in _TERMINAL
                            and j.data['id'] not in protected]
                if not terminal:
                    raise ValueError("voice job capacity reached")
                victim = min(terminal, key=lambda j: j.data["updated_at"])
                self._remove(victim.data["id"])
                own = [j for j in self._jobs.values() if j.owner == owner]
            job_id, now = uuid.uuid4().hex[:16], self._clock()
            data = dict(id=job_id, request=_public_text(request), status="queued", kind=kind,
                        created_at=now, updated_at=now, finding="", current_action="",
                        approach="", blocker="", result_summary="",
                        result_context="", latest_public_update="")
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
            # Display summaries are deliberately short, but the fast lane needs
            # outcomes/next steps near the END too, not only the first 600 chars.
            context = _public_text(summary, limit=8192)
            if len(context) > 4000:
                context = context[:1900] + "\n[Middle omitted]\n" + context[-2000:]
            job.data["result_context"] = context
            job.data["narration_status"] = "pending" if context else "quiet"
            job.data["current_action"] = ""
            job.agent = None
            job.pending.clear()
            self._event(job, status, job.data["result_summary"])
            # Publish terminal only AFTER its timestamp/details. Pruning reads
            # this flag without the job lock, so a long-lived worker must not
            # look like a terminal record with an old running timestamp.
            job.data["status"] = status
            return True

    def record_narration(self, owner, job_id, status) -> bool:
        """Playback receipts, not guesses based on text delivery or synthesis."""
        if status not in {"spoken", "quiet", "interrupted", "unavailable", "suppressed"}:
            return False
        job = self._get(owner, job_id)
        if job is None:
            return False
        with job.lock:
            if job.data["status"] not in _TERMINAL:
                return False
            job.data["narration_status"] = status
            self._event(job, "narration", status)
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

    def run_conversation(self, owner, key, agent, message=None, **kwargs):
        """Internal gateway seam around the REAL synchronous worker lifetime.

        Does not construct an agent or alter prompts, policy, approvals, model,
        session writer or tool permissions. Unattached keys pass through.
        """
        with self._lock:
            job_id = self._keys.get(key)
        job = self._get(owner, job_id)
        if job is None:
            return agent.run_conversation(*(() if message is None else (message,)), **kwargs)
        with job.lock:
            if job.data["status"] != "queued":
                raise ValueError("voice job worker was already started or finished")
            job.agent = agent
            # Runtime identity, never prompt-derived; the exact-owner feed uses
            # it to connect persisted descendant workers without text matching.
            session_id = getattr(agent, 'session_id', None)
            if isinstance(session_id, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,160}', session_id):
                job.data['session_id'] = session_id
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
                    if kind == "commentary":
                        job.data["latest_public_update"] = text
                    if kind in {"commentary", "tool_started", "tool_completed", "tool_failed"}:
                        job.data["current_action"] = text
                    self._event(job, kind, text, **fields)

        def tool_name(name):
            return name if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", name) else "tool"

        def started(call_id, name, args, *extra, **kw):
            name = tool_name(name)
            detail = _tool_detail(name, args)
            record("tool_started", f"Running {name}: {detail}" if detail else f"Running {name}.", tool=name)

        def completed(call_id, name, args, result, *extra, **kw):
            # Unknown outputs mean returned, NOT succeeded. No error strings,
            # file contents, session/skill bodies or arbitrary output fields.
            name = tool_name(name)
            data = result if type(result) is dict else {}
            if isinstance(result, str) and len(result) <= 65536:
                try:
                    parsed = json.loads(result)
                    data = parsed if type(parsed) is dict else {}
                except (ValueError, TypeError, RecursionError):
                    pass
            if name == 'delegate_task' and isinstance(data.get('delegation_id'), str):
                ident = data['delegation_id']
                if re.fullmatch(r'deleg_[A-Za-z0-9_-]{1,100}', ident):
                    with job.lock:
                        ids = job.data.setdefault('delegation_ids', [])
                        if ident not in ids and len(ids) < 32:
                            ids.append(ident)
            metadata = {}
            if type(data.get("exit_code")) is int:
                metadata["exit_code"] = data["exit_code"]
            if type(data.get("success")) is bool:
                metadata["success"] = data["success"]
            failed = (data.get("success") is False or bool(data.get("error"))
                      or data.get("is_error") is True or metadata.get("exit_code", 0) != 0)
            excerpt = _output_excerpt(name, args, data)
            if excerpt:
                metadata["output_excerpt"] = excerpt
            record("tool_failed" if failed else "tool_completed",
                   f"{name} reported an error." if failed else f"{name} returned.",
                   tool=name, **metadata)

        def commentary(text, *extra, **kw):
            safe = _public_text(text, limit=1200)
            if safe:
                record("commentary", safe)

        def chain(name, observe):
            previous = originals[name]
            def callback(*args, **kw):
                observe(*args, **kw)
                if previous is not None:
                    return previous(*args, **kw)
            return callback

        parent_token = _VOICE_PARENT.set((self, owner, job_id, agent))
        try:
            for name, observer in zip(callbacks, (started, completed, commentary)):
                setattr(agent, name, chain(name, observer))
            result = agent.run_conversation(*(() if message is None else (message,)), **kwargs)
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
            _VOICE_PARENT.reset(parent_token)
            for name, original in originals.items():
                setattr(agent, name, original)
            with self._lock:
                if self._keys.get(key) == job_id:
                    self._keys.pop(key, None)
                job.key = ""
