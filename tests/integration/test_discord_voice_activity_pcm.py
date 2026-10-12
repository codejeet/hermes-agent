"""Actual encrypted RTP/Opus intake: activity uses decoded PCM in BOTH modes."""
import asyncio
import math
import struct
import threading

import pytest

from plugins.platforms.discord.adapter import VoiceReceiver
from tests.integration.test_voice_channel_flow import (
    discord, OPUS_AVAILABLE, _make_secret_key, _make_voice_receiver,
    _build_encrypted_rtp_packet,
)

pytestmark = pytest.mark.skipif(not OPUS_AVAILABLE, reason='real libopus required')


@pytest.mark.asyncio
@pytest.mark.parametrize('streaming', [False, True])
async def test_real_opus_silence_does_not_interrupt_but_sustained_pcm_does(streaming):
    key = _make_secret_key()
    initial = _make_voice_receiver(key)
    initial.stop()
    events = []
    main_thread = threading.get_ident()
    receiver = VoiceReceiver(initial._vc, streaming=streaming,
                             authorize_user=lambda uid: uid == 42,
                             on_voice_activity=lambda uid: events.append((uid, threading.get_ident())))
    receiver.start()
    receiver.map_ssrc(100, 42)
    try:
        for seq in range(1, 30):
            receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', seq=seq))
        await asyncio.sleep(0)
        assert not events
        encoder = discord.opus.Encoder()
        frame = b''.join(struct.pack('<hh', value, value) for value in (
            int(5000 * math.sin(2 * math.pi * 440 * sample / 48000)) for sample in range(960)))
        packets = [_build_encrypted_rtp_packet(key, encoder.encode(frame, 960), seq=seq)
                   for seq in range(30, 41)]
        # Exercise the actual foreign-thread to asyncio boundary.
        await asyncio.to_thread(lambda: [receiver._on_packet(packet) for packet in packets])
        await asyncio.sleep(0)
        assert events == [(42, main_thread)]
        assert receiver.pcm_queue.qsize() > 0 if streaming else receiver._buffers[100]
    finally:
        receiver.stop()
    assert not receiver._activity._states and receiver.pcm_queue.empty()


@pytest.mark.asyncio
async def test_revoked_speaker_never_decodes_or_schedules_activity():
    key = _make_secret_key()
    initial = _make_voice_receiver(key)
    initial.stop()
    events = []
    receiver = VoiceReceiver(initial._vc, authorize_user=lambda uid: False,
                             on_voice_activity=events.append)
    receiver.start()
    receiver.map_ssrc(100, 42)
    try:
        for seq in range(1, 30):
            receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', seq=seq))
        await asyncio.sleep(0)
        assert not events and not receiver._activity._states and not receiver._decoders
    finally:
        receiver.stop()
