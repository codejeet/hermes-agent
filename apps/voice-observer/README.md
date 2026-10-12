# Live Threads

Private, read-only UI for voice work: public progress, findings, tool status and results. No extra provider calls. The default activity view emphasizes updates and results; **Show tool activity** expands the operational timeline.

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
- **Saved activity:** until that exporter activates, explicitly allowed sessions and their descendants are read from SQLite in read-only mode. Public assistant commentary/finals and tool names only; no reasoning, system prompts, tool arguments, or tool output bodies are served. This is saved activity, not proof a worker remains running.
- A gateway already running older code needs the supported `/restart` before **new** voice jobs publish registry snapshots. Do not hot-inject modules or restart a live call behind the user's back. The dashboard service itself is independent of the gateway.
- Registry terminal history expires after its retention window (currently 30 minutes). The saved-session allowlist is an explicit transitional scope, not a discovery mechanism.

## Private deployment

Bind the backend to loopback. Publish using a dedicated **Tailscale Serve** port; confirm the exact port has no `AllowFunnel` grant. Do not expose this to the public internet: the app relies on the tailnet boundary, not a built-in login. Use a separately authorized identity/auth layer before sharing across users or networks. Verify the final HTTPS URL as well as the local health endpoint. `/api/threads` is read-only; no job controls or arbitrary filesystem routes exist.

## Checks

```sh
HERMES_HOME=$(mktemp -d) venv/bin/python -m pytest \
  apps/voice-observer/test_server.py \
  tests/gateway/test_voice_job_feed.py \
  tests/gateway/test_voice_jobs.py \
  tests/gateway/test_voice_jobs_hooks.py \
  tests/gateway/test_voice_job_director.py -q -o addopts=''
node --test apps/voice-observer/frontend.test.cjs
```

Browser smoke: real API load, desktop/mobile layout, search, Active/Finished filters, combined activity, tool-activity toggle, pause/resume, preserved selection and scroll through polling, no JavaScript errors. Fixture-only simulations belong in tests, never in the live feed.
