"""Invited-room unknown speakers with real NaCl/Opus; isolate from Discord stubs."""
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from plugins.platforms.discord.adapter import VoiceReceiver
from tests.integration.test_voice_channel_flow import (
    _make_secret_key, _build_encrypted_rtp_packet, _make_voice_receiver,
)


def receiver_for_room(*, streaming=True, dave=None, allowed=True):
    key = _make_secret_key()
    old = _make_voice_receiver(key, dave_session=dave, members=[SimpleNamespace(id=42)])
    old.stop()
    receiver = VoiceReceiver(old._vc, allowed_user_ids={'42'},
                             authorize_user=lambda uid: allowed,
                             streaming=streaming, allow_unknown_speakers=True)
    receiver.start()
    return key, receiver


@pytest.mark.parametrize('ssrc', [0, 200, 4294967295])
def test_unknown_invited_speaker_is_negative_not_owner_and_never_mapped(ssrc):
    key, receiver = receiver_for_room()
    try:
        packet = _build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=ssrc)
        receiver._on_packet(packet)
        uid, pcm = receiver.pcm_queue.get_nowait()
        assert isinstance(uid, int) and uid < 0
        assert len(pcm) == 3840
        assert not receiver._ssrc_to_user
        receiver._on_packet(packet)
        assert receiver.pcm_queue.get_nowait()[0] == uid
        receiver.map_ssrc(ssrc, 77)
        receiver._on_packet(packet)
        assert receiver.pcm_queue.get_nowait()[0] == 77
    finally:
        receiver.stop()


def test_anonymous_ids_are_distinct_across_ssrcs_and_connections():
    ids = []
    for _ in range(2):
        key, receiver = receiver_for_room()
        try:
            for ssrc in (100, 200):
                receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=ssrc))
                ids.append(receiver.pcm_queue.get_nowait()[0])
        finally:
            receiver.stop()
    assert len(set(ids)) == 4
    assert all(uid < 0 for uid in ids)


def test_room_flag_cannot_override_revoked_voice_authorizer():
    key, receiver = receiver_for_room(allowed=False)
    try:
        receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=200))
        assert not receiver._decoders
        assert receiver.pcm_queue.empty()
    finally:
        receiver.stop()


@pytest.mark.parametrize('flush', [False, True])
def test_non_invited_batch_never_fabricates_sole_owners_identity(flush):
    key = _make_secret_key()
    receiver = _make_voice_receiver(key, allowed_user_ids={'42'}, members=[SimpleNamespace(id=42)])
    try:
        for seq in range(1, 12):
            receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=200, seq=seq))
        receiver._last_packet_time[200] = time.monotonic() - 4
        completed = receiver.flush_pending() if flush else receiver.check_silence()
        assert completed == []
        assert not receiver._ssrc_to_user
    finally:
        receiver.stop()


@pytest.mark.parametrize('flush', [False, True])
def test_batch_unknown_speaker_never_inherits_sole_allowed_member(flush):
    key, receiver = receiver_for_room(streaming=False)
    try:
        for seq in range(1, 12):
            receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=200, seq=seq))
        receiver._last_packet_time[200] = time.monotonic() - 4
        completed = receiver.flush_pending() if flush else receiver.check_silence()
        assert len(completed) == 1 and completed[0][0] < 0
        assert not receiver._ssrc_to_user
    finally:
        receiver.stop()


def test_dave_unknown_passthrough_keeps_anonymous_id_and_never_forges_decryption_identity():
    dave = MagicMock()
    key, receiver = receiver_for_room(dave=dave)
    try:
        receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=200))
        uid, pcm = receiver.pcm_queue.get_nowait()
        assert uid < 0 and len(pcm) == 3840
        dave.decrypt.assert_not_called()
        # An actual mapped identity is passed to DAVE; real crypto errors drop.
        receiver.map_ssrc(200, 77)
        dave.decrypt.side_effect = RuntimeError('encrypted authentication failure')
        receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=200))
        assert receiver.pcm_queue.empty()
        assert dave.decrypt.call_args.args[0] == 77
    finally:
        receiver.stop()


def test_stop_restores_handshake_hook_without_retaining_old_receiver():
    key = _make_secret_key()
    old = _make_voice_receiver(key)
    conn = old._vc._connection
    old.stop()
    original_hook = conn.hook
    receiver = VoiceReceiver(old._vc, allow_unknown_speakers=True)
    receiver.start()
    installed_hook = conn.hook
    assert installed_hook is not original_hook
    receiver.stop()
    assert conn.hook is original_hook
    assert conn.ws._hook is original_hook


def test_unknown_queue_is_bounded_and_stop_clears_it_without_raw_audio_logs(caplog):
    key, receiver = receiver_for_room()
    try:
        caplog.set_level('DEBUG', logger='plugins.platforms.discord.adapter')
        for seq in range(1, 400):
            receiver._on_packet(_build_encrypted_rtp_packet(key, b'\xf8\xff\xfe', ssrc=200, seq=seq))
        assert receiver.pcm_queue.qsize() == 250
        assert not receiver._buffers
        assert 'first_bytes' not in caplog.text
    finally:
        receiver.stop()
    assert receiver.pcm_queue.empty()
