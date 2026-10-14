"""Small read-only control-plane replies, independent of model availability.

Caller must provide ONLY its verified owner's current registry snapshot. This
is not a general intent router: full-utterance templates exclude commands,
named targets, mixed requests and questions about nested child delegation.
"""
import re

from gateway.voice_jobs import _public_text

_WORKER = (r"(?:(?:a|the) )?(?:sub agent|subagent|background (?:worker|agent)|"
           r"separate (?:thread|session|worker)|live voice (?:thread|session|conversation))")
_EXECUTION = re.compile(
    rf"(?:(?:are you|you are) (?:using|running|working in|doing (?:this|that|it) in) {_WORKER}"
    r"(?: to (?:do|handle|work on) (?:this|that|it))?"
    rf"|is (?:this|that|it|the task|the work|the job) (?:running|being done|happening) "
    rf"(?:in|on) (?:{_WORKER}|the background))"
    rf"(?: (?:right|correct))?(?: not {_WORKER})?"
)
_STATUS = frozenset({
    'status', 'status update', 'any progress', 'any update', 'any updates',
    'what is the status', 'what s the status', 'how is it going', 'how s it going',
    'are you still working', 'are you still working on it',
    'are you still working on that', 'what are you working on',
})


def local_job_checkin(text: str, jobs: list[dict]) -> str | None:
    if not isinstance(text, str) or len(text) > 400:
        return None
    normalized = text.lower().replace('’', "'").replace("you're", 'you are')
    normalized = re.sub(r'\b(?:uh|um)\b', ' ', normalized)
    normalized = ' '.join(re.sub(r'[^a-z0-9]+', ' ', normalized).split())
    execution = _EXECUTION.fullmatch(normalized) is not None
    if not execution and normalized not in _STATUS:
        return None
    active = [j for j in jobs if j.get('status') in {'queued', 'running'}]
    running = sum(j.get('status') == 'running' for j in active)
    queued = len(active) - running
    if execution:
        main = next((j for j in active if j.get('kind') == 'main'), None)
        if main:
            if main.get('status') == 'queued':
                return "That request is queued in my main conversation. You can keep talking to me."
            children = any(j.get('kind') == 'delegated_worker' for j in active)
            return ("I'm working in my persistent main conversation"
                    + (" with delegated work in progress." if children else ".")
                    + " You can keep talking to me while I work.")
        if not active:
            return "There is no active background task recorded for this call right now."
        if not running:
            return "The work is queued for a separate background worker, not started yet. The live voice conversation stays available."
        # Registered voice workers have separate writers/sessions. This does NOT
        # claim they called delegate_task or launched additional nested children.
        return "The work is running in a separate background session, not in the live voice conversation. You can keep talking to me here."
    if len(active) > 1:
        return f"I have {len(active)} tasks active: {running} running and {queued} queued. Which one do you want an update on?"
    job = active[0] if active else (jobs[0] if jobs else None)
    if job is None:
        return "There is no active work recorded for this call right now."
    status = job.get('status')
    lead = {'queued': "That task is queued; it hasn't started yet.",
            'running': "I'm still working on it.", 'completed': "That task is completed.",
            'failed': "That task failed.", 'cancelled': "That task was cancelled."}.get(status)
    if lead is None:
        return "I don't have a confirmed task state to report."
    fields = ('blocker', 'finding', 'latest_public_update', 'current_action') if active else ('result_summary',)
    detail = next((_public_text(job.get(k), limit=500) for k in fields if job.get(k)), '')
    return lead + (' ' + detail if detail else '')
