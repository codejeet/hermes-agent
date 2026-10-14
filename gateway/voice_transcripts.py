"""Bounded, same-speaker pre-wake transcripts; never reads unrelated history."""
from collections import deque
import re
import time

_ACTIVATION = re.compile(r"(?<!\w)(?:(?:hey|okay|ok)\s+)?(?:computer|a[. ]*i\.?|thrembo|thrombo|trembo|trimbo|trombo|thrembow|thrombow|frog|pepe|peppy)(?!\w)", re.I)


def extract_activation(text):
    match = _ACTIVATION.search(text)
    if not match:
        return False, text.strip()
    before = text[:match.start()].strip(' ,.:!?-')
    after = text[match.end():].strip(' ,.:!?-')
    return True, ' '.join(part for part in (before, after) if part)


def gap_only_context(context, transcript, history):
    """Project transcript candidates against THIS call's visible input only.

    No global seen/consumed flag: another model or a clipped history may lack a
    line. Match complete user lines, not substrings, summaries or assistant
    paraphrases. Wake normalization mirrors admission; never change the request.
    The caller supplies already-bounded history and the actually packed brief.
    """
    if not isinstance(context, dict):
        return context
    result = dict(context)
    extra = result.pop("recent_voice_transcripts", None)
    if not isinstance(extra, dict):
        return result

    def normalized(line):
        return " ".join(extract_activation(line)[1].split())

    visible = set()
    texts = [transcript] + [row.get("content", "") for row in history
                            if row.get("role") == "user" and not row.get("tool_calls")]
    # Only verbatim user records in the bounded bridge text establish coverage.
    # A summary containing similar words does not replace the user's exact line.
    brief = result.get("text", "")
    if isinstance(brief, str):
        texts.extend(re.findall(
            r"^\[(?:recent_supplied|message|recall_message):[^\]\n]+\] user: (.*?)"
            r"(?=^\[(?:recent_supplied|message|recall_message|summary|recall_summary):"
            r"|^(?:Recall|LCM summaries|Recent dialogue \(newest first\)):\n|\Z)",
            brief, flags=re.M | re.S))
    for text in texts:
        if isinstance(text, str):
            visible.update(normalized(line) for line in text.splitlines() if line.strip())
    missing = [line for line in extra.get("lines", [])
               if isinstance(line, str) and normalized(line) not in visible]
    if missing:
        result["recent_voice_transcripts"] = {**extra, "lines": missing}
    return result


class TranscriptWindow:
    def __init__(self, seconds=60, max_chars=12000):
        self.seconds = max(0, min(float(seconds), 120))
        self.max_chars = max(1, min(int(max_chars), 12000))
        self._rows = {}

    def _prune(self, now):
        for key in list(self._rows):
            rows = self._rows[key]
            while rows and now - rows[0][0] > self.seconds:
                rows.popleft()
            if not rows:
                del self._rows[key]

    def record(self, key, text, *, now=None):
        now = time.monotonic() if now is None else now
        self._prune(now)
        rows = self._rows.setdefault(key, deque(maxlen=24))
        # Keep complete utterances, never truncate qualifiers into a new command.
        if len(text) > self.max_chars:
            self.clear(key)
            return
        rows.append((now, text))
        while rows and sum(len(row[1]) + 1 for row in rows) > self.max_chars:
            rows.popleft()
        if len(self._rows) > 128:
            oldest = min(self._rows, key=lambda k: self._rows[k][-1][0] if self._rows[k] else -1)
            self._rows.pop(oldest, None)

    def clear(self, key):
        self._rows.pop(key, None)

    def recent(self, key, *, now=None):
        """Last five transcript lines as history, without consuming requests."""
        now = time.monotonic() if now is None else now
        self._prune(now)
        lines = [line for _, text in self._rows.get(key, ())
                 for line in text.splitlines() if line.strip()]
        return lines[-5:]

    def request(self, key, text, *, now=None):
        now = time.monotonic() if now is None else now
        self._prune(now)
        wake, current = extract_activation(text)
        if not wake:
            return False, current
        rows = self._rows.pop(key, ())
        pieces = [row[1] for row in rows]
        if current:
            pieces.append(current)
        # Drop complete oldest chunks if combining with the new request exceeds
        # the bound. Never silently shorten the current request itself.
        while len(pieces) > 1 and len('\n'.join(pieces)) > self.max_chars:
            pieces.pop(0)
        return True, '\n'.join(pieces)
