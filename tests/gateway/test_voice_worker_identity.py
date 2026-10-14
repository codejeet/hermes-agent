from gateway.voice_jobs import VoiceJobOwner, VoiceJobRegistry


def test_scoped_snapshot_binds_the_real_worker_session(tmp_path):
    owner = VoiceJobOwner(str(tmp_path), 'discord', 'room', 'user')
    registry = VoiceJobRegistry()
    job = registry.create(owner, 'Test visible worker')
    registry.attach_key(owner, job['id'], 'execution-key')

    class Agent:
        session_id = 'voice_verified_worker'
        def run_conversation(self, *args, **kwargs):
            snapshot = registry.checkin(owner, job['id'])
            assert snapshot is not None
            assert snapshot.get('session_id') == self.session_id
            return {'final_response': 'Finished.'}

    try:
        registry.run_conversation(owner, 'execution-key', Agent(), 'do work')
        snapshot = registry.checkin(owner, job['id'])
        assert snapshot is not None
        assert snapshot['session_id'] == 'voice_verified_worker'
        stranger = VoiceJobOwner(str(tmp_path), 'discord', 'room', 'someone-else')
        assert registry.snapshot(stranger) == []
    finally:
        registry._feed.close()
