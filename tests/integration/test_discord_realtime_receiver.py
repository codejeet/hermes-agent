"""Real NaCl/Opus streaming handoff; run separately from mocked Discord tests."""
import queue
from unittest.mock import MagicMock

import pytest

from plugins.platforms.discord.adapter import VoiceReceiver
from tests.integration.test_voice_channel_flow import _make_secret_key, _build_encrypted_rtp_packet, _make_voice_receiver


def make_stream_receiver():
    key = _make_secret_key()
    old = _make_voice_receiver(key)
    old.stop()
    receiver = VoiceReceiver(old._vc, authorize_user=lambda uid: uid == 42, streaming=True)
    receiver.start()
    receiver.map_ssrc(100, 42)
    return key, receiver


def test_real_decoded_pcm_streams_before_silence_without_utterance_buffer():
    key, receiver = make_stream_receiver()
    receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=100))
    uid, pcm = receiver.pcm_queue.get_nowait()
    assert uid == 42 and len(pcm) == 3840
    assert not receiver._buffers
    assert receiver.check_silence() == []
    receiver.stop()


@pytest.mark.parametrize('mapped_uid', [None, 999])
def test_unknown_or_unauthorized_audio_never_decoded_or_recorded(mapped_uid):
    key, receiver = make_stream_receiver()
    if mapped_uid:
        receiver.map_ssrc(200, mapped_uid)
    receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=200))
    assert not receiver._decoders and not receiver._buffers
    assert receiver.pcm_queue.empty()
    receiver.stop()


def test_packet_thread_handoff_is_bounded_and_stop_discards_audio():
    key, receiver = make_stream_receiver()
    for seq in range(1, 400):
        receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', seq=seq))
    assert receiver.pcm_queue.qsize() == 250
    receiver.stop()
    assert receiver.pcm_queue.empty()
