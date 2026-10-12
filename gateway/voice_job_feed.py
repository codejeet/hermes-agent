"""Private, best-effort disk bridge for VoiceJobRegistry public snapshots only.

No session DB, transcripts, prompts, tool arguments or raw agent results are read.
The HTTP consumer must construct VoiceJobOwner from its trusted authorization
configuration, not from arbitrary request parameters. Reading does not activate
or restart a gateway. Files are internal implementation details; use read_feed.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import uuid
import weakref
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gateway.voice_jobs import VoiceJobOwner, VoiceJobRegistry

_TERMINAL = frozenset({"completed", "failed", "cancelled"})
_HEARTBEAT_SECONDS = 5.0
_STALE_SECONDS = 15.0
_PUBLISH_INTERVAL = .25
_MAX_FILE_BYTES = 4 * 1024 * 1024


def owner_scope_hash(owner: VoiceJobOwner) -> str:
    """Hash every exact owner field; no normalization or cross-channel fallback."""
    from gateway.voice_jobs import VoiceJobOwner
    if not isinstance(owner, VoiceJobOwner):
        raise ValueError("verified voice owner required")
    encoded = json.dumps(asdict(owner), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _process_identity(pid: int) -> str | None:
    # Linux boot ID + start ticks prevent PID reuse (including across reboot).
    # On unsupported/unreadable hosts the reader conservatively reports offline.
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] == "Z":
            return None
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return f"{boot}:{stat[19]}"
    except (OSError, IndexError):
        return None


def _atomic_write(path: Path, data: dict) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".feed-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump(data, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


class VoiceJobFeedPublisher:
    """One lazy daemon per registry, constant-size dirty flag, max four batches/s.

    Callbacks only set an Event. Snapshotting, locking and all filesystem IO
    happen on the exporter thread. Weak ownership lets discarded registries
    release their exporters without holding jobs/agents alive indefinitely.
    """

    def __init__(self, registry: VoiceJobRegistry, home: Path):
        self._registry = weakref.ref(registry)
        self._directory = Path(home) / "voice-job-feed"
        self._instance = uuid.uuid4().hex
        self._pid = os.getpid()
        self._identity = _process_identity(self._pid)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._start_lock = threading.Lock()
        self._thread = None
        self._previous_owners = set()

    def mark_dirty(self):
        self._wake.set()

    def start(self):
        with self._start_lock:
            if self._thread is not None or self._stop.is_set():
                return
            thread = threading.Thread(target=self._run, name="voice-job-feed", daemon=True)
            try:
                thread.start()
            except RuntimeError:
                return  # Dashboard failure must not reject real work.
            self._thread = thread

    def close(self):
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _metadata(self):
        return {"schema_version": 1, "registry_instance_id": self._instance,
                "pid": self._pid, "process_identity": self._identity,
                "generated_at": time.time()}

    def _publish(self):
        registry = self._registry()
        if registry is None:
            return False
        # Never hold the map lock while acquiring any per-job lock. _event can
        # run inside either lock; it must never synchronously enter this path.
        with registry._lock:
            registry._prune()
            owners = {job.owner for job in registry._jobs.values()}
        directory = self._directory
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.is_symlink():
            raise OSError("feed directory must not be a symlink")
        directory.chmod(0o700)
        metadata = self._metadata()
        for owner in owners | self._previous_owners:
            scope = owner_scope_hash(owner)
            _atomic_write(directory / f"{scope}.json", {
                **metadata, "owner_scope_hash": scope,
                "retention_seconds": registry._retention,
                "jobs": registry.snapshot(owner),
            })
        # A manifest is committed only after all corresponding snapshots.
        _atomic_write(directory / "publisher.json", {**metadata, "active": True})
        self._previous_owners = owners
        return True

    def _run(self):
        try:
            while not self._stop.is_set():
                self._wake.wait(_HEARTBEAT_SECONDS)
                self._wake.clear()
                if self._stop.is_set():
                    break
                try:
                    if not self._publish():
                        break
                except Exception:
                    # No exception text: a path/error could itself be private.
                    # Retry on the next event/heartbeat, never in the job thread.
                    pass
                self._stop.wait(_PUBLISH_INTERVAL)
        finally:
            try:
                _atomic_write(self._directory / "publisher.json", {**self._metadata(), "active": False})
            except Exception:
                pass


def _read_json(path: Path) -> dict:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "r", encoding="utf-8") as stream:
        text = stream.read(_MAX_FILE_BYTES + 1)
    if len(text) > _MAX_FILE_BYTES:
        raise ValueError("oversized feed")
    data = json.loads(text)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("invalid feed")
    return data


def read_feed(home: Path, owner: VoiceJobOwner) -> dict:
    """Read an exact-owner snapshot, without activating anything.

    Returns {mode: 'live'|'offline'|'awaiting_activation', updated_at: epoch
    seconds|null, jobs: [public registry snapshots], error?: stable safe code}.
    A fresh heartbeat AND matching registry/PID/process-start identity are
    required for live. Offline active jobs become status='offline', preserve
    previous_status, and clear current_action; terminal history keeps its status.
    Terminal records expire after registry retention (default 30 minutes).
    Missing files mean awaiting_activation; unreadable/invalid files fail closed.
    """
    scope = owner_scope_hash(owner)
    directory = Path(home) / "voice-job-feed"
    empty = {"mode": "awaiting_activation", "updated_at": None, "jobs": []}
    try:
        data = _read_json(directory / f"{scope}.json")
    except FileNotFoundError:
        return empty
    except (OSError, ValueError, UnicodeError):
        return {**empty, "mode": "offline", "error": "feed_unavailable"}
    try:
        if data["owner_scope_hash"] != scope:
            raise ValueError("scope mismatch")
        now = time.time()
        updated = float(data["generated_at"])
        retention = min(1800.0, float(data["retention_seconds"]))
        jobs = data["jobs"]
        if not isinstance(jobs, list) or retention <= 0:
            raise ValueError("invalid jobs")
        jobs = [job for job in jobs if job["status"] not in _TERMINAL
                or now - float(job["updated_at"]) < retention]
        live = False
        try:
            publisher = _read_json(directory / "publisher.json")
            identity = publisher.get("process_identity")
            live = (publisher.get("active") is True
                    and isinstance(publisher.get("pid"), int) and publisher["pid"] > 0
                    and bool(identity) and identity == _process_identity(publisher["pid"])
                    and all(data.get(key) == publisher.get(key) for key in
                            ("registry_instance_id", "pid", "process_identity"))
                    and 0 <= now - float(publisher["generated_at"]) < _STALE_SECONDS
                    and 0 <= now - updated < _STALE_SECONDS)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if not live:
            for job in jobs:
                if job["status"] not in _TERMINAL:
                    job["previous_status"] = job["status"]
                    job["status"] = "offline"
                    job["current_action"] = ""
        return {"mode": "live" if live else "offline", "updated_at": updated, "jobs": jobs}
    except (ValueError, KeyError, TypeError):
        return {**empty, "mode": "offline", "error": "feed_unavailable"}
