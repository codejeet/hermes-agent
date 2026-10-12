# Interruptible Discord voice and audio

The Discord voice-channel fast lane is separate from the normal agent turn queue.
Enable `voice.fast_ack.enabled` and configure its fast model; `voice.job_model`
selects the full tool-using worker. Existing voice-message attachments retain the
normal gateway turn path. The continuous Discord mixer should be enabled, with
ambient/ack effects disabled if not wanted.

## Talking to Hermes

- Start with **computer**, **AI**, **thrembo**, **thrombo**, **frog**, or **pepe**.
  Common variants (`trembo`, `trombo`, `thrembow`, `thrombow`, `peppy`) also match.
  A leading "hey", "ok", or "okay" is allowed. Matching is word-boundary aware.
- Once engaged, a short same-speaker follow-up window allows ordinary conversation
  without repeating the wake word. `voice.followup_window_seconds` defaults to 20.
- Unaddressed room speech is transcribed locally but does not go to an LLM. During
  playback, a small control-only classification can identify indirect requests
  to stop. This is transcript keyword gating, not a hardware wake-word detector.
- Say **stop**, **be quiet**, **shut up**, **stop talking**, or **stop the audio**
  to stop output. These obvious commands do not need the model or a wake word.
- **Mute** is persistent; **unmute** restores output. Stopping/muting sound does
  not cancel accepted work. Pre-interruption jobs cannot start late audio.
- Quick replies and independent investigations can run while another job is busy.
  Dependent requests wait on their prerequisites without holding the listener.
  Voice workers retain the real user's identity, source, permissions, and normal
  tool approvals; only their internal session/writer identity is separate.

Stop latency includes end-of-utterance detection and STT; this does not promise
sample-level acoustic barge-in. Ordinary background speech must not continually
cut off the assistant or launch expensive work.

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
returns without waiting for the recording to finish. Speech and media use the
same interruptible foreground output path. "Queued" is not proof someone heard
it. `status` observes the media task; a failed/interrupted file is not reported as
finished. Temporary web downloads are removed when playback ends or is rejected.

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

Use the supported `hermes gateway restart` lifecycle. From within an active
chat this can queue a graceful after-turn restart; do not claim the new code is
loaded until the gateway PID/start time changes. Rejoin the voice channel after
restart. Live acceptance: start an audio file, tell Hermes to stop mid-file,
start a research request, then ask an unrelated question before research ends.
