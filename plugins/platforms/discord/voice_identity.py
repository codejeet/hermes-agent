"""Retain server-verified speaker identities throughout voice connection setup."""
import logging
import discord

logger = logging.getLogger(__name__)


class IdentityVoiceClient(discord.VoiceClient):
    """Install the hook before the first voice websocket handshake, not after."""

    def create_connection_state(self):
        conn = super().create_connection_state()
        conn._hermes_speaker_map = {}
        original = conn.hook

        async def capture(ws, message):
            if isinstance(message, dict):
                op, data = message.get('op'), message.get('d') or {}
                mapping = conn._hermes_speaker_map
                if op == 2:  # READY: new transport; old SSRCs no longer valid.
                    mapping.clear()
                elif op == 5 and isinstance(data, dict):
                    try:
                        ssrc, uid = int(data['ssrc']), int(data['user_id'])
                    except (KeyError, ValueError, TypeError):
                        pass
                    else:
                        if ssrc > 0 and uid > 0:
                            for old in [s for s, u in mapping.items() if u == uid]:
                                mapping.pop(old, None)
                            if ssrc not in mapping and len(mapping) >= 256:
                                mapping.pop(next(iter(mapping)))
                            mapping[ssrc] = uid
                            logger.info('Voice identity captured ssrc=%d user=%d', ssrc, uid)
                elif op == 13 and isinstance(data, dict):  # CLIENT_DISCONNECT
                    for ssrc in [s for s, uid in mapping.items() if str(uid) == str(data.get('user_id'))]:
                        mapping.pop(ssrc, None)
            if original:
                await original(ws, message)

        conn.hook = capture
        return conn
