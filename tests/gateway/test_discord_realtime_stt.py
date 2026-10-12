"""Scribe websocket contract tested at the network boundary, without provider calls."""
import asyncio
import base64
import json
import struct
from urllib.parse import parse_qs, urlparse

import pytest

from plugins.platforms.discord.voice_stt import ScribeRealtimeStream


class Socket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.sent = []
        self.closed = False

    async def recv(self):
        item = await self.incoming.get()
        if isinstance(item, Exception):
            raise item
        return json.dumps(item)

    async def send(self, data):
        self.sent.append(json.loads(data))

    async def close(self):
        self.closed = True


async def until(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(.005)


def stream_factory(sockets, commits, errors, **kwargs):
    calls = []
    async def connect(url, **kw):
        calls.append((url, kw))
        socket = sockets.pop(0)
        await socket.incoming.put({'message_type': 'session_started', 'config': {'model_id': 'scribe_v2_realtime'}})
        return socket
    stream = ScribeRealtimeStream(api_key='secret-test-key', on_commit=lambda text, epoch: commits.append((text, epoch)), on_error=errors.append, connect=connect, **kwargs)
    return stream, calls


@pytest.mark.asyncio
async def test_continuous_pcm_wire_and_only_committed_text():
    socket = Socket()
    commits, errors = [], []
    stream, calls = stream_factory([socket], commits, errors)
    stream.start()
    try:
        stream.feed(struct.pack('<hh', 1000, 3000) * 960, epoch=7)
        await until(lambda: socket.sent)
        query = parse_qs(urlparse(calls[0][0]).query)
        assert query['model_id'] == ['scribe_v2_realtime']
        assert query['audio_format'] == ['pcm_48000']
        assert query['commit_strategy'] == ['vad']
        assert calls[0][1]['additional_headers'] == {'xi-api-key': 'secret-test-key'}
        msg = socket.sent[0]
        assert msg['message_type'] == 'input_audio_chunk'
        assert msg['sample_rate'] == 48000 and msg['commit'] is False
        assert base64.b64decode(msg['audio_base_64']) == struct.pack('<h', 2000) * 960
        await socket.incoming.put({'message_type': 'partial_transcript', 'text': 'stop'})
        await socket.incoming.put({'message_type': 'committed_transcript', 'text': 'Do not stop.'})
        await socket.incoming.put({'message_type': 'committed_transcript_with_timestamps', 'text': 'Do not stop.'})
        await until(lambda: commits)
        assert commits == [('Do not stop.', 7)]
        # Discord stops sending RTP during silence; provider VAD still gets PCM.
        await until(lambda: len(socket.sent) > 1)
        assert base64.b64decode(socket.sent[-1]['audio_base_64']) == bytes(9600)
        assert not errors
    finally:
        await stream.close()
    assert socket.closed and stream.task.done()


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['auth_error', 'quota_exceeded', 'commit_throttled'])
async def test_reconnect_drops_old_audio_and_never_leaks_provider_error(kind):
    first, second = Socket(), Socket()
    commits, errors = [], []
    stream, calls = stream_factory([first, second], commits, errors, reconnect_delay=.01)
    stream.start()
    try:
        stream.feed(bytes(3840), epoch=1)
        await until(lambda: first.sent)
        await first.incoming.put({'message_type': kind, 'error': 'secret-test-key PRIVATE'})
        await until(lambda: len(calls) == 2)
        assert errors and all('secret-test-key' not in error and 'PRIVATE' not in error for error in errors)
        assert first.closed
        stream.feed(bytes(3840), epoch=2)
        await until(lambda: second.sent)
        await second.incoming.put({'message_type': 'committed_transcript', 'text': 'Hello'})
        await until(lambda: commits)
        assert commits == [('Hello', 2)]
    finally:
        await stream.close()


@pytest.mark.asyncio
async def test_queue_is_bounded_and_close_discards_unsent_audio():
    stream, _ = stream_factory([], [], [], queue_size=2)
    for _ in range(100):
        stream.feed(bytes(3840), epoch=1)
    assert stream.queue.qsize() == 2
    assert stream.dropped_chunks == 98
    await stream.close()
    assert stream.queue.empty()
    assert stream.feed(bytes(3840), epoch=1) is False


@pytest.mark.asyncio
async def test_close_transport_error_does_not_kill_reconnect():
    class BadClose(Socket):
        async def close(self):
            raise OSError('sensitive transport error')
    first, second = BadClose(), Socket()
    stream, calls = stream_factory([first, second], [], [], reconnect_delay=.01)
    stream.start()
    try:
        stream.feed(bytes(3840), epoch=1)
        await until(lambda: first.sent)
        await first.incoming.put(OSError('connection dropped'))
        await until(lambda: len(calls) == 2)
        assert not stream.task.done()
    finally:
        await asyncio.wait_for(stream.close(), .5)


def test_keyterms_encoded_as_repeated_query_parameters():
    stream, _ = stream_factory([], [], [], keyterms=['thrembo', 'Hermes', 'thrembo', '  ', ' A&B '])
    query = parse_qs(urlparse(stream.url).query)
    assert query['keyterms'] == ['thrembo', 'Hermes', 'A&B']


def test_no_dictionary_leaves_wire_unchanged():
    stream, _ = stream_factory([], [], [])
    assert 'keyterms' not in parse_qs(urlparse(stream.url).query)


@pytest.mark.parametrize('terms', ['thrembo', [7], ['x' * 51], ['x'] * 101])
def test_invalid_keyterms_rejected(terms):
    with pytest.raises(ValueError, match='keyterms'):
        stream_factory([], [], [], keyterms=terms)


def test_missing_key_fails_without_local_fallback():
    with pytest.raises(ValueError, match='ELEVENLABS_API_KEY'):
        ScribeRealtimeStream(api_key='', on_commit=lambda *args: None, on_error=lambda *args: None)
