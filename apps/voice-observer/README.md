# Live Threads

Private, read-only UI for voice work: public progress, findings, tool status and results. No extra provider calls. A pannable, zoomable tree canvas is the main view: **Main live thread** is the conversation-level root, **Task branches** are independent jobs, and delegated **Worker branches / Worker leaves** connect to their exact parents. The root aggregates the already-authorized worker feed; it does not retrieve additional conversation history. Missing-parent nodes are labeled **Parent outside view**, never silently attached to a guessed worker. Search and filters retain ancestor context. Completed task cards stay full-size and gradually fade over four minutes, then the entire card disappears from the canvas. A recently completed worker keeps its older parent visible for its own four-minute window. Hover or focus restores readability; reduced-motion users keep full brightness until removal. Completion clocks do not restart during polling or event enrichment; resumed work resets its clock. On first load, the saved update timestamp supplies the completion age (unknown timestamps get a fresh grace period). The **Show completed** switch is off by default; turn it on to restore full cards at full brightness, or off to resume age-based hiding. The Finished tab enables this switch. Running/queued workers or a failed descendant keep their parent context visible; resumed work restores its ancestors automatically. This only filters the canvas: history is retained and the selected terminal does not change. Branch folding and canvas position survive polling; mobile uses a vertical indented tree with the root visible on opening. `autofold-smoke.cjs` checks completion transitions and reopen behavior against the served page with isolated browser fixtures.

Selecting the root shows all activity. Selecting a task shows its own activity and its descendant workers in the adjoining scrolling terminal (below the tree on small screens). New top-level tasks select automatically; newly delegated workers do not steal the parent selection. Branch labels come only from public request text. Thread summaries are collapsed above the terminal. Tool activity is shown by default; **Hide tool activity** simplifies the log. **Following live** keeps the log at its newest entry. Scrolling up preserves your reading position; **Latest ↓** resumes following. Each open browser retains up to 2,000 entries per thread across server-window rollover (not persistent across reloads).

## Run

```sh
venv/bin/python apps/voice-observer/server.py --config /path/to/config.json --port 18192
```

Check that the selected loopback port is free **before** starting. The included systemd unit is the local deployment template, not a general-purpose portable configuration.

Configuration (server-side only):

```json
{
  "home": "/path/to/profile-home",
  "owner": {
    "profile": "/path/to/profile-home",
    "platform": "discord",
    "chat_id": "verified-channel-id",
    "user_id": "verified-requester-id"
  },
  "saved_sessions": ["explicitly-authorized-session-id"],
  "saved_labels": {},
  "allowed_hosts": ["127.0.0.1", "localhost", "node.tailnet.ts.net"]
}
```

`owner` must match all fields of the gateway's `VoiceJobOwner`, including thread/scope/parent/alternate IDs when present. Derive it from trusted source metadata, not display names or model output. The HTTP API has no scope selector. Never use guessed IDs or a global voice-session scan to broaden access.

## Sources and activation

- **Live:** `VoiceJobRegistry` exports sanitized owner-scoped snapshots through `gateway.voice_job_feed`, with atomic mode-0600 files under the profile's mode-0700 `voice-job-feed` directory. Exporting runs off the worker thread. Reader checks process identity and heartbeat; a stale file cannot prove a job is running.
- **Saved worker activity:** the read-only SQLite projection stays alongside the live registry so delegated workers do not disappear when the exporter connects. Roots come from exact verified owner metadata or explicit server-side session grants; descendants inherit that scope but cannot override conflicting identity. Public assistant commentary/finals and structural tool activity are shown; private prompts/reasoning and arbitrary tool bodies are not. Saved activity is not proof a worker remains running. An explicit runtime `session_id` joins live/persisted copies and parent links without guessing from request text.
- New gateway callbacks include bounded command/path/query/action details, safe test/build result excerpts, and 256 events per job. A gateway already running older code needs the supported `/restart` before **new** voice jobs use those callbacks. Do not hot-inject modules or restart a live call behind the user's back. The dashboard service itself is independent of the gateway; its page and saved-worker view can be updated without dropping voice.
- Exact `session_id` matches enrich the live event list with safe persisted details instead of discarding the saved copy. Named skills, wrapped tool actions, public URL targets and task counts survive the merge. Live status/errors remain authoritative; older callbacks are paired one-to-one by adjacent same-tool events within the already-authorized session only. Stable event IDs let delayed detail replace a generic line without duplicating browser history. No raw stdout, worker instructions or private reasoning is added. `test_feed_enrichment.py` covers the merge/privacy boundary; `enrichment-smoke.cjs` verifies real live named details plus fixture-only delayed enrichment.
- Registry terminal history expires after its retention window (currently 30 minutes). The saved-session allowlist is an explicit transitional scope, not a discovery mechanism.

## Private deployment

Bind the backend to loopback. Publish using a dedicated **Tailscale Serve** port; confirm the exact port has no `AllowFunnel` grant. Do not expose this to the public internet: the app relies on the tailnet boundary, not a built-in login. Use a separately authorized identity/auth layer before sharing across users or networks. Verify the final HTTPS URL as well as the local health endpoint. `/api/threads` is read-only; no job controls or arbitrary filesystem routes exist.

## Checks

```sh
HERMES_HOME=$(mktemp -d) venv/bin/python -m pytest \
  apps/voice-observer/test_server.py \
  apps/voice-observer/test_activity_details.py \
  tests/gateway/test_voice_jobs_activity.py \
  tests/gateway/test_voice_job_feed.py \
  tests/gateway/test_voice_jobs.py \
  tests/gateway/test_voice_jobs_hooks.py \
  tests/gateway/test_voice_job_director.py -q -o addopts=''
node --test apps/voice-observer/frontend.test.cjs apps/voice-observer/tree.test.cjs
# Tree browser checks use the same environment overrides as terminal-smoke.cjs:
# node apps/voice-observer/tree-smoke.cjs
# Requires Playwright + Chromium. Override paths when not installed normally.
PLAYWRIGHT_MODULE=/path/to/playwright \
VOICE_OBSERVER_URL=https://your-private-host:9453/ \
node apps/voice-observer/terminal-smoke.cjs
```

Browser smoke: real API load, desktop/mobile layout, search, Active/Finished filters, combined activity, tool-activity toggle, pause/resume, preserved selection and scroll through polling, no JavaScript errors. Fixture-only simulations belong in tests, never in the live feed.
