"""Non-blocking, context-scoped audio playback in an existing Discord call."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.parse import urlsplit

from gateway.session_context import get_session_env
from tools.registry import registry, tool_error

MAX_BYTES = 100 * 1024 * 1024
MAX_SECONDS = 20 * 60


@dataclass(frozen=True)
class AudioFile:
    path: str
    duration: float
    temporary: bool = False


def resolve_target(adapter, context):
    """No model-supplied destination: the verified caller must be in the call."""
    if context.get('platform') != 'discord':
        raise ValueError('Voice audio requires an active Discord conversation.')
    user = context.get('user_id', '')
    if not user or not str(user).isdigit():
        raise ValueError('No verified speaker identity is available.')
    candidates = []
    for gid, vc in adapter._voice_clients.items():
        if not vc.is_connected() or not vc.channel:
            continue
        if not any(str(m.id) == str(user) for m in vc.channel.members):
            continue
        destinations = {str(adapter._voice_text_channels.get(gid)), str(vc.channel.id)}
        if context.get('chat_type') != 'dm' and not destinations.intersection({context.get('chat_id'), context.get('thread_id')}):
            continue
        candidates.append(gid)
    if len(candidates) != 1:
        raise ValueError('Join the bot\'s voice channel and use its bound chat (or a DM); no unique authorized voice channel found.')
    return candidates[0]


def _download(url):
    from hermes_constants import get_hermes_home
    from tools.url_safety import create_ssrf_safe_client, is_safe_url
    parts = urlsplit(url)
    if parts.scheme not in ('http', 'https') or parts.username or parts.password or not is_safe_url(url):
        raise ValueError('Audio URL must be a public HTTP(S) URL without credentials.')
    cache = get_hermes_home() / 'audio_cache'
    cache.mkdir(parents=True, exist_ok=True)
    path = None
    try:
        # Connect-time DNS checks also cover redirects and DNS rebinding.
        with create_ssrf_safe_client(timeout=20, follow_redirects=True, max_redirects=5, trust_env=False) as client:
            with client.stream('GET', url) as response:
                response.raise_for_status()
                if int(response.headers.get('content-length', '0')) > MAX_BYTES:
                    raise ValueError('Audio download exceeds 100 MB.')
                with tempfile.NamedTemporaryFile(dir=cache, suffix='.media', delete=False) as out:
                    path = Path(out.name)
                    size, started = 0, time.monotonic()
                    for chunk in response.iter_bytes(65536):
                        size += len(chunk)
                        if size > MAX_BYTES or time.monotonic() - started > 60:
                            raise ValueError('Audio download exceeds size/time limit.')
                        out.write(chunk)
        return path
    except Exception:
        if path:
            path.unlink(missing_ok=True)
        raise


def prepare_audio(source):
    """Download a direct URL if needed; probe actual audio, never just suffixes."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError('Provide an audio file path or direct public audio URL.')
    remote = urlsplit(source).scheme in ('http', 'https')
    if '://' in source and not remote:
        raise ValueError('Only HTTP(S) URLs or local file paths are supported.')
    path = _download(source) if remote else Path(source).expanduser().resolve()
    try:
        if not path.is_file() or not 0 < path.stat().st_size <= MAX_BYTES:
            raise ValueError('Audio must be a nonempty file of at most 100 MB.')
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-protocol_whitelist', 'file,pipe',
             '-show_entries', 'format=duration,format_name:stream=codec_type', '-of', 'json', str(path)],
            capture_output=True, text=True, timeout=15, check=False,
        )
        if result.returncode:
            raise ValueError('The source could not be decoded as audio.')
        probe = json.loads(result.stdout)
        formats = set(probe.get('format', {}).get('format_name', '').split(','))
        if not formats.intersection({'wav', 'mp3', 'ogg', 'flac', 'aac', 'aiff', 'mov', 'mp4', 'matroska', 'webm'}):
            raise ValueError('Use a self-contained audio file, not a playlist or live stream.')
        if not any(s.get('codec_type') == 'audio' for s in probe.get('streams', [])):
            raise ValueError('The file has no audio stream.')
        duration = float(probe.get('format', {}).get('duration', 0))
        if not math.isfinite(duration) or not 0 < duration <= MAX_SECONDS:
            raise ValueError('Audio clips must have a known duration of at most 20 minutes; trim longer files first.')
        return AudioFile(str(path), duration, remote)
    except Exception:
        if remote:
            path.unlink(missing_ok=True)
        raise


def _dispose(media):
    if media is not None and media.temporary:
        Path(media.path).unlink(missing_ok=True)


async def control(adapter, guild_id, action, *, media=None, epoch=None, media_epoch=None, context=None):
    # Revalidate membership after downloads and before any playback side effect.
    if context is not None:
        try:
            if resolve_target(adapter, context) != guild_id:
                raise ValueError('Voice destination changed while preparing audio.')
        except ValueError:
            _dispose(media)
            raise
    # Output ownership applies to destructive controls as well as playback.
    # Read the inherited worker guard on the gateway loop, immediately before
    # touching shared state: a stale job must not stop newer media or speech.
    guard = None
    if action in {'play', 'stop'}:
        from gateway.voice_director import current_voice_output_guard
        guard = current_voice_output_guard()
        if ((guard is not None and not guard())
                or (epoch is not None and adapter.voice_audio_generation(guild_id) != epoch)
                or (media_epoch is not None and adapter.voice_media_generation(guild_id) != media_epoch)):
            _dispose(media)
            return {'success': False, 'status': 'interrupted'}
    states = getattr(adapter, '_voice_audio_tool_states', None)
    if states is None:
        states = adapter._voice_audio_tool_states = {}
    current = states.get(guild_id)
    if action in {'play', 'stop'} and current is not None:
        from gateway.voice_director import current_voice_request_time
        requested_at = current_voice_request_time()
        if (requested_at is not None and current.get('owner_guard') is not guard
                and current.get('started_at', 0) > requested_at):
            _dispose(media)
            return {'success': False, 'status': 'interrupted'}
    if action == 'status':
        status = current['status'] if current else 'idle'
        if current and status in {'queued', 'playing'}:
            if adapter.voice_audio_generation(guild_id) != current['epoch']:
                status = 'interrupted'
            elif callable(getattr(type(adapter), 'voice_mixer_active', None)) and adapter.voice_mixer_active(guild_id):
                status = 'playing' if adapter.is_voice_media_active(guild_id) else 'queued'
        return {'success': True, 'status': status,
                'duration_seconds': current.get('duration') if current else None}
    if action == 'stop':
        # Live jobs replace a file, not the entire conversation. Explicit
        # spoken stop/mute still use the director's all-audio control.
        stop_media = getattr(type(adapter), 'stop_voice_media', None)
        result = (adapter.stop_voice_media(guild_id) if guard is not None and callable(stop_media)
                  else adapter.stop_voice_audio(guild_id))
        if inspect.isawaitable(result):
            await result
        if current:
            current['status'] = 'stopped'
            if current.get('task'):
                current['task'].cancel()
                await asyncio.gather(current['task'], return_exceptions=True)
        return {'success': True, 'status': 'stopped'}
    if action != 'play' or media is None:
        raise ValueError('Use play with an audio source, stop, or status.')
    if adapter.voice_audio_generation(guild_id) != epoch:
        _dispose(media)
        return {'success': False, 'status': 'interrupted'}
    # One tool media request at a time; it can overlap TTS on the mixer.
    # A spoken stop invalidates both lanes through the shared epoch.
    if current and current.get('task') and not current['task'].done():
        _dispose(media)
        return {'success': False, 'status': current['status'], 'error': 'An audio file is already active. Stop it before playing another.'}
    record = {'status': 'queued', 'duration': media.duration, 'epoch': epoch, 'media_epoch': media_epoch,
              'started_at': time.monotonic(), 'owner_guard': guard}
    states[guild_id] = record

    async def playback():
        try:
            record['status'] = 'playing'
            ok = await adapter.play_voice_audio(
                guild_id, media.path,
                is_current=lambda: (adapter.voice_audio_generation(guild_id) == epoch
                                    and (media_epoch is None or adapter.voice_media_generation(guild_id) == media_epoch)),
            )
            record['status'] = 'finished' if ok else 'interrupted'
        except asyncio.CancelledError:
            record['status'] = 'stopped'
        except Exception as exc:
            record['status'] = 'failed'
            record['error_type'] = type(exc).__name__
        finally:
            _dispose(media)
    record['task'] = asyncio.create_task(playback(), name=f'voice-audio-{guild_id}')
    return {'success': True, 'status': 'queued', 'duration_seconds': media.duration,
            'note': 'Playback scheduled in the current call, not completed. Say stop/be quiet to interrupt, or use status.'}


def _live_gateway():
    from gateway.run import _gateway_runner_ref
    from gateway.config import Platform
    runner = _gateway_runner_ref()
    if runner is None or not runner._gateway_loop or not runner._gateway_loop.is_running():
        raise ValueError('Voice playback needs the live Hermes gateway; it is unavailable in this process.')
    adapter = runner.adapters.get(Platform.DISCORD)
    if adapter is None:
        raise ValueError('Discord is not connected.')
    return runner, adapter


def voice_audio_tool(action, source=None):
    """Called on the agent tool thread; only bounded control runs on the VC loop."""
    media = None
    try:
        if action not in ('play', 'stop', 'status'):
            raise ValueError('Unknown audio action.')
        runner, adapter = _live_gateway()
        try:
            if asyncio.get_running_loop() is runner._gateway_loop:
                raise ValueError('Voice tool must run on the agent worker, not block the gateway loop.')
        except RuntimeError:
            pass
        context = {key: get_session_env('HERMES_SESSION_' + key.upper(), '')
                   for key in ('platform', 'chat_id', 'thread_id', 'chat_type', 'user_id')}
        async def target():
            gid = resolve_target(adapter, context)
            media_generation = (adapter.voice_media_generation(gid)
                                if callable(getattr(type(adapter), 'voice_media_generation', None)) else None)
            return gid, adapter.voice_audio_generation(gid), media_generation
        guild, epoch, media_epoch = asyncio.run_coroutine_threadsafe(target(), runner._gateway_loop).result(timeout=5)
        # Download/probe stays off the gateway event loop. Epoch was captured
        # first, so stop during this preparation cannot start a stale clip.
        if action == 'play':
            media = prepare_audio(source)
        future = asyncio.run_coroutine_threadsafe(
            control(adapter, guild, action, media=media, epoch=epoch, media_epoch=media_epoch, context=context), runner._gateway_loop)
        try:
            result = future.result(timeout=5)
        except Exception:
            future.cancel()
            raise
        return json.dumps(result)
    except ValueError as exc:
        _dispose(media)
        return tool_error(str(exc))
    except Exception as exc:
        _dispose(media)
        # Avoid exposing signed download URLs/provider details in error strings.
        return tool_error(f'Voice audio failed ({type(exc).__name__}).')


def check_voice_audio_requirements():
    from tools.discord_tool import _get_bot_token
    return bool(_get_bot_token())


VOICE_AUDIO_SCHEMA = {
    'name': 'voice_audio',
    'description': (
        'Play an audio file aloud in the Discord voice call you share with the requesting user, '
        'or stop/check playback. Supports local files and direct public HTTP(S) audio URLs. '
        'For web audio, find a downloadable audio URL with web/browser tools, then play it; '
        'HTML pages/YouTube pages/playlists are not audio files: use an authorized download/extraction first. '
        'To generate audio on the fly, use text_to_speech (speech), a music/sound-generation tool, '
        'or create a WAV with terminal, then pass its file path here. '
        'Playback runs in the background so conversation continues; with the voice mixer, media lowers '
        'under spoken replies and returns to full volume afterwards. Spoken stop/be quiet/shut up interrupts '
        'both audio and speech. Only report scheduled/playing/finished as returned, never claim the user heard it. '
        'Do not play private recordings into a shared call without authorization. '
        'Bot and requesting user must already share the voice channel (/voice join). '
        'Max 100 MB / 20 minutes per file; trim longer sources. Prepare and verify the replacement '
        'file first, then use stop before playing it. During live voice work, tool stop stops the '
        'media file only, preserving speech; explicit spoken stop/mute still silences all audio.'
    ),
    'parameters': {'type': 'object', 'properties': {
        'action': {'type': 'string', 'enum': ['play', 'stop', 'status']},
        'source': {'type': 'string', 'description': 'For play: absolute local audio path or direct public audio URL. Omit for stop/status.'},
    }, 'required': ['action']},
}

registry.register(name='voice_audio', toolset='discord', schema=VOICE_AUDIO_SCHEMA,
                  handler=lambda args, **kw: voice_audio_tool(args.get('action'), args.get('source')),
                  check_fn=check_voice_audio_requirements, emoji='🔊')
