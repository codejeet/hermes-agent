# Interruptible Discord voice and audio

The Discord voice-channel fast lane is separate from the normal agent turn queue.
Enable `voice.fast_ack.enabled` and configure its fast model; `voice.job_model`
selects the full tool-using worker. Existing voice-message attachments retain the
normal gateway turn path. The continuous Discord mixer should be enabled, with
ambient/ack effects disabled if not wanted.

## Persistent main conversation and active progress

Opt in with the supported CLI (model IDs must exist in the authenticated catalog):

```bash
hermes config set voice.main_thread.enabled true
hermes config set voice.job_model.provider openai-codex
hermes config set voice.job_model.model gpt-6-astra
hermes config set voice.fast_ack.provider openai-codex
hermes config set voice.fast_ack.model gpt-6-luna
hermes config set voice.fast_ack.reasoning_effort medium
hermes config set voice.active_progress.enabled true
hermes config set voice.active_progress.interval_seconds 12
```

The full agent owns one durable conversation per exact verified voice owner
(profile, platform, channel/thread, requester, scope and alternate IDs). Its
normal tool/approval and context-engine path remains in use. Main turns share a
single writer lease and follow compression continuations. The fast model handles
immediate conversation and public progress; it does not execute tools or plan
substantive work. Quick exchanges persist under the same writer lease without
blocking speech. A new fast-lane process reads at most eight public dialogue
messages from that exact main, not arbitrary sessions or private reasoning.

With this option, main turns are serialized; independent tool work can still be
delegated by the main agent. Without it, the older independent-job mode remains.
The fast model retains its configured reasoning effort even during busy recovery.

The optional progress pump checks for changed public evidence every 12 seconds
(configurable from 8 to 120). It includes actual exact-parent descendants, keeps
observing them after the parent turn returns, and stays quiet when evidence is
unchanged or the model chooses silence. It avoids interrupting existing speech.
Child completion notifications return through the main writer rather than a
competing text-chat writer. Audio eligibility remains tied to the dispatching
request, never a later question's fresh output permission. Stop/mute and receiver
lifetime still fence late speech without cancelling work.

This is not durable execution across gateway shutdown. Live task observations
and audio leases are process-local; main dialogue is persisted. Python changes
need a supported gateway restart and a live-call check. Do not restart an active
call merely to activate this feature. Saving settings or passing source/provider
tests is not proof that an existing gateway loaded the new code.

## Invited voice rooms

Only approved users may summon a join. A successful `/voice join` opens listening
and conversation to everyone in that call; typed chat and slash commands retain
the existing allowlist. Every participant's finalized speech is posted in the
linked chat. The join confirmation announces this behavior.

Speaker identification starts before the Discord connection handshake, so the
initial SPEAKING announcement is not lost. Unmapped audio in an invited room is
accepted under a connection-local guest identifier, never attributed to the host.
Encrypted audio still requires the provider's real identity/key information to
decode; relaxing the allowlist cannot manufacture missing encryption metadata.

Guests get fast, tool-free conversation with isolated in-call history and stop /
mute controls. They do not inherit the host's private history, accounts, jobs or
tool permissions. Approved speakers retain their normal work capabilities.
Disconnect/reconnect revokes the previous room grant and guest context.
Programmatic joins without an explicit approved inviter retain restricted intake.

## Talking to Hermes

Basic execution-location and generic status questions are answered directly from
this speaker's current task records, before memory lookup or model routing. This
includes “Are you using a background worker?” and “Any updates?” Queued work is
not reported as running, and a background session is not proof of an additional
nested sub-agent. Commands, mixed requests, named targets and more detailed
questions still use normal routing. This local path does not remove provider
latency from arbitrary conversation or from speech synthesis.

- When you are the **only human in the connected call**, you can speak normally
  without a wake word. Bots do not count. This is checked against current Discord
  voice states for each turn; missing member identity or stale connections keep
  the normal gate. Solo conversation does not leave a group follow-up grant when
  someone else joins. Stop/mute and existing authorization still apply.
- Activate with **computer**, **AI**, **thrembo**, **thrombo**, **frog**, or **pepe**.
  Common variants (`trembo`, `trimbo`, `trombo`, `thrembow`, `thrombow`, `peppy`) also match.
  A leading "hey", "ok", or "okay" is allowed. Matching is word-boundary aware.
- Once engaged, a short same-speaker follow-up window allows ordinary conversation
  without repeating the wake word. `voice.followup_window_seconds` defaults to 20.
  A successfully delivered job result in text renews that window even when its
  audio was interrupted by a newer utterance. It does not resume old audio, and
  explicit stop/mute prevents an old result from reopening the conversation.
- Every authorized speaker's finalized transcript appears in the linked text
  channel, even before activation or while output is muted. Mentions cannot ping.
- Activation works before, within, or after the request: "Find vegan restaurants,
  computer, near the beach." A standalone "computer" can recover the previous
  unaddressed request. The same-speaker/channel/profile buffer keeps at most 60
  seconds (`voice.prewake_history_seconds`), 24 utterances, and 12,000 characters.
  Consumed requests and cleared/stopped requests are not replayed. Follow-up
  speech after activation uses the ordinary same-speaker follow-up window.
- Every admitted turn—explicit activation, follow-up, or wake-free solo speech—
  checks the speaker's **last five transcript lines** from the preceding two
  minutes (up to 4,000 characters) for gaps in the receiving model's context.
  Only lines absent from that call's current request, bounded user history and
  verbatim user records in its memory brief are added. Filtering runs separately
  for fast replies, guest replies and work handoffs; it never marks a line
  globally "seen." A line omitted or clipped in one call can still be supplied
  there. Matching ignores wake-word/whitespace differences, not qualifiers;
  summaries and assistant paraphrases do not establish verbatim coverage.
  The memory brief also omits exact dialogue already sent as conversation history.
  Added lines are historical context, not new commands: they do not replace the
  current request or replay completed actions. This in-memory window is isolated by speaker, linked
  channel/thread, profile, live connection and stop/mute epoch; guests get only
  their own in-call lines. Stale-input echoes and speech while muted are excluded.
- Unaddressed speech uses the selected STT provider but does not go to a general
  LLM. During playback, a small control-only classification can identify indirect
  requests to stop. This is transcript gating, not acoustic wake-word detection.
- Say **stop**, **be quiet**, **shut up**, **stop talking**, or **stop the audio**
  to stop output. These obvious commands do not need the model or a wake word.
- **Mute** is persistent; **unmute** restores output. Stopping/muting sound does
  not cancel accepted work. Pre-interruption jobs cannot start late audio.
- Quick replies and independent investigations can run while another job is busy.
  If the full router times out while busy, complete requests get one small,
  tool-free independence check (up to three seconds, configured reasoning effort). Only a
  strict positive result starts a separate job. Short fragments, ambiguous or
  dependent requests do not fail open into more work; narrow corrections still
  steer the existing task. Normal router reasoning settings stay unchanged.
  Dependent requests wait on their prerequisites without holding the listener.
  Voice workers retain the real user's identity, source, permissions, and normal
  tool approvals; only their internal session/writer identity is separate.

Explicit stop-command latency still includes transcript completion. Acoustic
barge-in is separate: 160 ms of sustained energetic decoded PCM interrupts active
assistant speech without waiting for STT. It does not cancel thinking or accepted
work, and it preserves music/media. Silence and brief clicks do not trigger it.
This is an energy gate, not semantic speech recognition; loud sustained room noise
can still resemble speech. Receiver/admission checks, a 500 ms cooldown, bounded
handoff, and stale-event expiry prevent old activity from cutting later playback.

## Transcript bursts and historical context

Only one fast turn per speaker/source/connection is processed at a time. Speech
arriving while it is thinking joins one bounded next batch; it does not cancel or
restart the active turn or create a parallel router call. Other speakers and
independent background jobs remain free to progress. Stop/mute bypass the batch
and clear pending speech immediately, without cancelling accepted work.

`voice.transcript_batch_window_ms` optionally collects initial fragments across a
short silence window (0–1000 ms, default 0: no added delay). Debouncing has a 1.5 s
maximum wait once the prior fast turn finishes. Pending input is bounded to 24
fragments / 12,000 characters per lane, 64 lanes, and 30 s age. Overflow is discarded
without execution rather than executing a command with missing qualifiers. Input
batch metrics log counts/timing, not transcript contents.

Approved speakers receive a read-only LCM brief from the actual linked chat session
and resolved profile: up to six uncondensed summaries, recent dialogue, and bounded
keyword recall within a 6,000-character prompt budget. Reads run off the event loop
with a 75 ms SQLite deadline. Missing history falls back explicitly; it never starts
an LCM engine/migration or widens into unrelated sessions. Guests retain their
existing in-call conversation path.

Luna may answer directly from supplied historical evidence. Astra work receives
the same brief plus the linked session ID for deeper `lcm_grep` / `lcm_load_session`
retrieval while keeping its own independent execution session. This is bounded
context, not exhaustive recall or a new persistence pipeline for every voice turn.

## ElevenLabs Scribe v2 Realtime

```yaml
discord:
  voice_stt:
    provider: elevenlabs_realtime
    model_id: scribe_v2_realtime
    language_code: en
```

Uses `ELEVENLABS_API_KEY` internally and a persistent provider WebSocket for each
verified speaker. Discord's 48 kHz stereo PCM is downmixed into streaming 48 kHz
mono chunks. Provider VAD commits trigger transcripts; partial hypotheses do not
start repeated work. Streaming stays active during outgoing audio. Missing keys
or provider errors are reported, not silently switched to local batch Whisper.
This config applies to live Discord calls; ordinary uploaded voice attachments
still use the global `stt` settings. Listening sends authorized audio to ElevenLabs
and incurs that provider's transcription usage; wake gating only saves LLM calls.

## Check-ins and steering

Ask "What have you learned so far?", "What are you working on?", or "Any blockers?"
The fast loop receives bounded public commentary, current tool activity, explicit
findings, blockers and results for work belonging to the same verified requester,
channel/thread and profile. It does not start another research job just to check
progress. Completed work is retained for a bounded recent-check-in window.

Say "For the pricing comparison, focus on annual plans instead" to steer that
existing work. If multiple requests could match, Hermes asks by task name. An
accepted correction is queued for the next safe step, not a claim that an in-flight
operation has already changed course. Finished work cannot receive new steering.
The same normal agent, permissions, approvals and writer isolation remain in use.

All narration uses **one first-person voice**: "I've checked monthly prices; I'm
checking annual plans next." Public progress updates and findings are collected;
private reasoning fields and arbitrary raw tool/file logs are not copied to the
fast model. Lack of a published finding is reported honestly, never inferred.

## First-class `voice_audio` tool

Available in the `discord` and `hermes-discord` toolsets:

```json
{"action":"play","source":"/absolute/path/generated.wav"}
{"action":"play","source":"https://example.org/audio.mp3"}
{"action":"status"}
{"action":"stop"}
```

The caller and bot must already share a voice channel. Calls are scoped to the
current bound Discord text chat/thread, or the requesting user's DM. There is no
model-supplied arbitrary guild destination. Use `/voice join` if disconnected.

Workflows:

1. **Web audio:** find a direct downloadable media URL through web/browser tools,
   then call `voice_audio`. A web/YouTube page is not itself an audio file. Use an
   authorized download/extraction to obtain a playable file when necessary.
2. **Generated speech:** `text_to_speech(...)`, then pass its `file_path`.
3. **Generated music/effects:** use a configured generator or create a WAV with
   a script, then pass the path. The playback tool does not invent an audio
   generation backend or silently purchase music-generation services.

The tool downloads/probes off the voice event loop, schedules playback, and
returns without waiting for the recording to finish. With the continuous mixer,
media plays in its own finite lane alongside spoken replies. Media keeps advancing
at 20% volume during speech, then returns smoothly to full volume over 400 ms.
Ordinary addressed questions preserve the media; speech replies remain serialized.
Explicit stop/mute clears both lanes and invalidates queued or decoding clips.
Ambient audio remains a separate loop. Without the mixer, playback stays serial.
"Queued" is not proof someone heard it. `status` observes the media lane/task;
a failed/interrupted file is not reported as finished. Temporary web downloads
are removed when playback ends or is rejected.

Accepted media must contain a real audio stream and have a known duration. The
initial file limits are 100 MB and 20 minutes to bound whole-PCM mixer memory;
trim longer files. Self-contained common audio/video containers are supported,
not live streams or playlists. Public HTTP(S) requests have connect-time SSRF
protection and bounded redirects/size/time. Playback into a shared call still
requires authorization to share the recording.

## Verification and activation

Run focused voice-director, Discord voice/mixer, and `test_voice_audio_tool.py`
tests. In addition to mocks, probe real local/generated/downloaded audio through
ffprobe and Discord PCM decoding, test real fast-model routing/classification,
and test local STT on a spoken stop command. Socket-free mixer tests prove the
playback/control path, not a human hearing it over Discord.

Use `/restart` or the supported `hermes gateway restart` lifecycle from an external
shell. The in-gateway terminal guard can block self-restart; do not bypass it with
signals or detached service commands. Do not claim the new code is loaded until
the gateway PID/start time changes. Rejoin the voice channel after
restart. Live acceptance: start an audio file, tell Hermes to stop mid-file,
start a research request, then ask an unrelated question before research ends.


## Live-call timeout and media-replacement recovery

A fast-router failure is not a classification that a follow-up needs a new
executor. While work is active, timed-out explicit continuation forms target
only a single unambiguous active job; ambiguous failures ask for a retry rather
than creating dependent work. Exact repeats of an active request report its
existing status. Brief social replies do not need a heavy fallback. Valid
`work` routes still run independent tasks, and valid `queue` routes still express
real dependencies. The initial transcript delay remains zero by default.

Match the fast deadline to the selected reasoning level: real Medium probes
can exceed four seconds. The operator configuration now allows eight seconds;
that is a maximum, not an added sleep. Stop/mute bypass this wait.

`voice_audio` checks the inherited output guard and both all-audio and media
preparation generations BEFORE changing shared state or reporting queued.
A live-job tool stop uses `stop_voice_media`: it preserves speech and does not
invalidate the job's own output guard. Explicit spoken stop/mute retains the
all-audio path. Non-live tool callers preserve all-audio stop compatibility.
Prepare and verify a replacement before stopping a working file.

Job admission time travels through a ContextVar across dependency waits and
worker/tool threads. A delayed job cannot mutate another job's media that was
scheduled after that request arrived. It can still replace its own media; a new
request after playback began can explicitly replace the track. Media stop fences
queued/decoding media, and tool stop awaits old playback cleanup before returning.
These checks do not cancel accepted research or suppress its authorized final
text. They do not prove real microphone/speaker acceptance until restart/rejoin.
