"""A natural one-word 'stop' must reach STT instead of being discarded."""
from unittest.mock import MagicMock
import time
from plugins.platforms.discord.adapter import VoiceReceiver


def test_quarter_second_stop_is_not_discarded():
    receiver = VoiceReceiver(MagicMock())
    receiver.map_ssrc(100, 42)
    # A short spoken stop: 250 ms of 48 kHz stereo PCM.
    pcm = bytearray(b'\x01\x00' * 24000)
    receiver._buffers[100] = pcm
    receiver._last_packet_time[100] = time.monotonic() - 2
    assert receiver.check_silence() == [(42, bytes(pcm))]


def test_tiny_click_still_discarded():
    receiver = VoiceReceiver(MagicMock())
    receiver.map_ssrc(100, 42)
    receiver._buffers[100] = bytearray(b'\x01\x00' * 960)
    receiver._last_packet_time[100] = time.monotonic() - 4
    assert receiver.check_silence() == []
