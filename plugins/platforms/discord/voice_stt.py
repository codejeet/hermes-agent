"""ElevenLabs Scribe v2 Realtime: one persistent PCM websocket per speaker.

No files, utterance batching, or local transcription fallback. Call feed/start/close
on the event loop; the Discord receiver provides its own bounded thread handoff.
"""
from __future__ import annotations

import asyncio
import base64
import json
import struct
from urllib.parse import urlencode


class ScribeRealtimeStream:
    def __init__(self, *, api_key, on_commit, on_error, model_id="scribe_v2_realtime",
                 language_code=None, keyterms=None, queue_size=100, reconnect_delay=1.0, connect=None):
        if not api_key:
            raise ValueError("ELEVENLABS_API_KEY is required for Discord realtime transcription")
        if model_id != "scribe_v2_realtime":
            raise ValueError("Discord realtime transcription requires scribe_v2_realtime")
        if connect is None:
            from websockets.asyncio.client import connect
        self._connect = connect
        self._api_key = api_key
        self._on_commit = on_commit
        self._on_error = on_error
        params: dict[str, str | int | list[str]] = dict(model_id=model_id, audio_format="pcm_48000", commit_strategy="vad",
                      vad_silence_threshold_secs="0.5", min_speech_duration_ms=100,
                      min_silence_duration_ms=100, include_timestamps="false")
        if language_code:
            params["language_code"] = language_code
        if keyterms is not None:
            # Keep vocabulary bounded and use repeated query keys, not a Python
            # list literal. Never inject dictionary words into transcript text.
            if (not isinstance(keyterms, (list, tuple)) or len(keyterms) > 100
                    or any(not isinstance(term, str) or len(term.strip()) > 50 for term in keyterms)):
                raise ValueError("keyterms must be a list of at most 100 strings, each at most 50 characters")
            terms = list(dict.fromkeys(term.strip() for term in keyterms if term.strip()))
            if terms:
                params["keyterms"] = terms
        self.url = "wss://api.elevenlabs.io/v1/speech-to-text/realtime?" + urlencode(params, doseq=True)
        self.queue = asyncio.Queue(maxsize=queue_size)
        self.dropped_chunks = 0
        self.task = None
        self._closed = False
        self._epoch = None
        self._has_epoch = False
        self._reconnect_delay = reconnect_delay

    def start(self):
        if self.task is None and not self._closed:
            self.task = asyncio.create_task(self._run())

    def feed(self, pcm_stereo: bytes, *, epoch=None):
        if self._closed or not pcm_stereo:
            return False
        if self.queue.full():
            self.queue.get_nowait()
            self.dropped_chunks += 1
        self.queue.put_nowait((pcm_stereo, epoch))
        return True

    async def close(self):
        self._closed = True
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        self._discard()

    def _discard(self):
        while not self.queue.empty():
            self.queue.get_nowait()
        self._epoch = None
        self._has_epoch = False

    async def _send(self, ws):
        while True:
            try:
                async with asyncio.timeout(.1):
                    pcm, epoch = await self.queue.get()
                # Signed little-endian stereo -> mono, retaining the native rate.
                mono = b"".join(struct.pack("<h", (left + right) // 2)
                                for left, right in struct.iter_unpack("<hh", pcm))
                if not self._has_epoch:
                    self._epoch, self._has_epoch = epoch, True
            except asyncio.TimeoutError:
                # Discord suppresses silent RTP. Feed 100ms silence so Scribe's
                # VAD (not the legacy completed-utterance poll) ends the turn.
                mono = bytes(9600)
            await ws.send(json.dumps({"message_type": "input_audio_chunk",
                                      "audio_base_64": base64.b64encode(mono).decode("ascii"),
                                      "sample_rate": 48000, "commit": False}))

    async def _receive(self, ws):
        while True:
            event = json.loads(await ws.recv())
            kind = event.get("message_type", "")
            if kind == "committed_transcript":
                text = event.get("text", "").strip()
                epoch, has_epoch = self._epoch, self._has_epoch
                self._epoch, self._has_epoch = None, False
                if text and has_epoch:
                    # Intentionally synchronous scheduling callback. Routing must
                    # never block receipt of the next partial/final/control.
                    self._on_commit(text, epoch)
            elif "error" in event or kind == "error" or kind.endswith("_error") or kind in {
                "quota_exceeded", "rate_limited", "queue_overflow", "session_time_limit_exceeded",
            }:
                # Neither provider error text nor exception repr is safe to log.
                raise RuntimeError("Scribe provider rejected stream")
            # Partials and timestamp variants do not dispatch work.

    async def _run(self):
        failures = 0
        while not self._closed:
            ws = None
            children = []
            try:
                ws = await self._connect(self.url, additional_headers={"xi-api-key": self._api_key},
                                         open_timeout=10, close_timeout=2, max_size=1_048_576,
                                         max_queue=16)
                # timeout() avoids wait_for's completed-future cancellation race
                # during a disconnect at exactly the session-start boundary.
                async with asyncio.timeout(10):
                    event = json.loads(await ws.recv())
                if event.get("message_type") != "session_started":
                    raise RuntimeError("Scribe session not started")
                children = [asyncio.create_task(self._send(ws)), asyncio.create_task(self._receive(ws))]
                done, _ = await asyncio.wait(children, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            except asyncio.CancelledError:
                raise
            except Exception:
                failures += 1
                self._on_error("ElevenLabs realtime transcription interrupted; reconnecting. No local fallback.")
            finally:
                for task in children:
                    task.cancel()
                if children:
                    await asyncio.gather(*children, return_exceptions=True)
                if ws is not None:
                    try:
                        async with asyncio.timeout(2):
                            await ws.close()
                    except Exception:
                        pass  # Transport teardown must not defeat reconnect.
                # Never replay old/unacknowledged audio into another session.
                self._discard()
            await asyncio.sleep(min(30, self._reconnect_delay * (2 ** min(failures - 1, 5))))
