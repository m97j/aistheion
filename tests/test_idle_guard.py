import importlib.util
import copy
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location('idle_guard', Path(__file__).resolve().parents[1] / 'scripts/colab_idle_guard.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_only_recent_matching_gpu_activity_extends_idle_clock():
    value = {'session': 'owned', 'observed_unix': 200, 'last_active_unix': 190}
    assert guard.heartbeat_activity(value, session='owned', previous=100, now=210) == 190
    assert guard.heartbeat_activity(value, session='other', previous=100, now=210) == 100
    assert guard.heartbeat_activity(value, session='owned', previous=100, now=400) == 100
    assert guard.heartbeat_activity({**value, 'last_active_unix': 0}, session='owned', previous=100, now=210) == 100
    assert guard.heartbeat_activity({**value, 'last_active_unix': 99999}, session='owned', previous=100, now=210) == 100


class FakeRecord(SimpleNamespace):
    def model_copy(self, *, update):
        result = copy.deepcopy(self)
        result.__dict__.update(update)
        return result


class FakeStore:
    def __init__(self, records):
        self.records = copy.deepcopy(records)
        self.locked = False
        self.saves = 0

    def get(self, name):
        return copy.deepcopy(self.records.get(name))

    @contextmanager
    def _lock_exclusive(self):
        assert not self.locked
        self.locked = True
        try:
            yield object()
        finally:
            self.locked = False

    def _load_raw(self, handle):
        assert self.locked
        return copy.deepcopy(self.records)

    def _save_raw(self, handle, records):
        assert self.locked
        self.records = copy.deepcopy(records)
        self.saves += 1


def proxy_fixture():
    target = FakeRecord(name='owned', endpoint='original-endpoint', kernel_id='original-kernel',
        token='old-token', url='https://old.invalid', variant='GPU', accelerator='G4',
        session_id='message-session', last_execution=('code', None, 'complete'),
        running='existing-job', keep_alive_pid=1234)
    other = FakeRecord(name='other', endpoint='other-endpoint', kernel_id='other-kernel',
                       token='other-token', url='https://other.invalid')
    store = FakeStore({'owned': target, 'other': other})
    assignment = SimpleNamespace(endpoint='original-endpoint', runtime_proxy_info=SimpleNamespace(
        token='fresh-token', url='https://fresh.invalid', token_expires_in_seconds=3600))
    return store, assignment


def test_proxy_refresh_updates_only_proxy_and_preserves_other_aliases():
    store, assignment = proxy_fixture()
    before = copy.deepcopy(store.records)
    client = SimpleNamespace(list_assignments=lambda: [assignment])
    assert guard.refresh_existing_proxy('owned', client=client, store=store) == {
        'status': 'refreshed', 'proxy_fields_updated': True}
    expected = copy.deepcopy(before)
    expected['owned'].token = 'fresh-token'
    expected['owned'].url = 'https://fresh.invalid'
    assert store.records == expected
    assert store.saves == 1


def test_proxy_refresh_reloads_record_under_lock_and_keeps_concurrent_kernel_update():
    store, assignment = proxy_fixture()

    def list_assignments():
        assert not store.locked
        store.records['owned'].kernel_id = 'new-existing-kernel'
        store.records['owned'].session_id = 'new-message-session'
        store.records['owned'].keep_alive_pid = 5678
        store.records['other'].token = 'concurrent-other-token'
        return [assignment]

    guard.refresh_existing_proxy('owned', client=SimpleNamespace(list_assignments=list_assignments), store=store)
    assert store.records['owned'].kernel_id == 'new-existing-kernel'
    assert store.records['owned'].session_id == 'new-message-session'
    assert store.records['owned'].keep_alive_pid == 5678
    assert store.records['other'].token == 'concurrent-other-token'


@pytest.mark.parametrize('mutation', ['delete', 'replace_endpoint'])
def test_proxy_refresh_does_not_recreate_or_retarget_concurrently_changed_alias(mutation):
    store, assignment = proxy_fixture()

    def list_assignments():
        if mutation == 'delete':
            del store.records['owned']
        else:
            store.records['owned'].endpoint = 'different-assignment'
        return [assignment]

    with pytest.raises(ValueError, match='changed'):
        guard.refresh_existing_proxy('owned', client=SimpleNamespace(list_assignments=list_assignments), store=store)
    assert store.saves == 0
    if mutation == 'delete':
        assert 'owned' not in store.records
    else:
        assert store.records['owned'].endpoint == 'different-assignment'
        assert store.records['owned'].token == 'old-token'


@pytest.mark.parametrize('assignments', [[], ['other'], ['duplicate']])
def test_proxy_refresh_fails_closed_on_missing_or_ambiguous_server_identity(assignments):
    store, assignment = proxy_fixture()
    before = copy.deepcopy(store.records)
    values = [] if not assignments else ([SimpleNamespace(endpoint='other-endpoint')]
             if assignments == ['other'] else [assignment, assignment])
    with pytest.raises(ValueError, match='identity'):
        guard.refresh_existing_proxy('owned', client=SimpleNamespace(list_assignments=lambda: values), store=store)
    assert store.records == before and store.saves == 0


def test_proxy_refresh_missing_local_alias_does_not_request_or_create_assignment():
    store, assignment = proxy_fixture()
    del store.records['owned']

    def forbidden_request():
        raise AssertionError('network request should not run for an absent alias')

    with pytest.raises(ValueError, match='existing named'):
        guard.refresh_existing_proxy('owned', client=SimpleNamespace(list_assignments=forbidden_request), store=store)
    assert store.saves == 0 and 'owned' not in store.records


def test_proxy_refresh_rejects_expired_server_proxy_without_overwriting_valid_cache():
    store, assignment = proxy_fixture()
    before = copy.deepcopy(store.records)
    assignment.runtime_proxy_info.token_expires_in_seconds = 0
    with pytest.raises(ValueError, match='valid fresh'):
        guard.refresh_existing_proxy('owned', client=SimpleNamespace(list_assignments=lambda: [assignment]), store=store)
    assert store.records == before and store.saves == 0


@pytest.mark.parametrize('refresh_status', ['refreshed', 'failed'])
def test_refresh_never_resets_idle_clock_and_attempts_are_throttled(tmp_path, monkeypatch, refresh_status):
    # Wall and monotonic clocks advance together (no host suspension); the heartbeat read keeps failing, so the
    # release may come only once the failed reads span the idle window of guard run time.
    clock = {'now': 200.0, 'monotonic': 0.0}
    refreshes, commands = [], []
    monkeypatch.setattr(guard.sys, 'argv', ['guard', '--session', 'owned', '--state-dir', str(tmp_path / 'guard'),
                                        '--endpoint', 'original-endpoint', '--allocation-request-unix', '100',
                                        '--idle-seconds', '60'])
    monkeypatch.setattr(guard.time, 'time', lambda: clock['now'])
    monkeypatch.setattr(guard.time, 'monotonic', lambda: clock['monotonic'])

    def refresh(session, endpoint):
        assert endpoint == 'original-endpoint'
        refreshes.append(session)
        return {'status': refresh_status, 'proxy_fields_updated': refresh_status == 'refreshed'}

    def operation(action, session, endpoint, destination=None):
        commands.append((action, session, endpoint))
        if action == 'bind':
            return {'status': 'bound', 'binding_verified': True}
        if action == 'release':
            return {'status': 'released', 'release_confirmed': True, 'backend_absent': True}
        return {'status': 'failed'}

    def sleep(seconds):
        clock.update(now=clock['now'] + 15.0, monotonic=clock['monotonic'] + 15.0)

    monkeypatch.setattr(guard, 'run_proxy_refresh', refresh)
    monkeypatch.setattr(guard, 'run_bound_operation', operation)
    monkeypatch.setattr(guard.time, 'sleep', sleep)
    assert guard.main() == 0
    assert refreshes == ['owned']
    events = [json.loads(line) for line in (tmp_path / 'guard' / 'guard.jsonl').read_text().splitlines()]
    assert events[0]['idle_seconds'] == 100.0 and 'stop_requested' not in events[0]
    assert [event['idle_seconds'] for event in events] == [100.0, 115.0, 130.0, 145.0, 160.0]
    assert events[-1]['stop_requested'] and events[-1]['failed_read_run_seconds'] == 60.0
    assert all('proxy_refresh' not in event for event in events[1:])
    assert [command for command in commands if command[0] == 'release'] == [
        ('release', 'owned', 'original-endpoint')]


def test_refresh_child_failure_never_emits_raw_exception_or_secret(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(guard.sys, 'argv', ['guard', '--session', 'owned', '--refresh-proxy-only'])
    monkeypatch.setattr(guard.logging, 'disable', lambda level: None)

    def fail(session, endpoint):
        raise RuntimeError('private-token-in-an-http-error')

    monkeypatch.setattr(guard, 'official_proxy_refresh', fail)
    assert guard.main() == 2
    captured = capsys.readouterr()
    assert 'private-token' not in captured.out + captured.err
    assert json.loads(captured.out) == {'status': 'failed', 'proxy_fields_updated': False}


def test_proxy_refresh_timeout_is_bounded_and_sanitized(monkeypatch, capsys):
    def timeout(command, **kwargs):
        assert kwargs['timeout'] == 35
        raise guard.subprocess.TimeoutExpired(command, kwargs['timeout'], output=b'private-token')

    monkeypatch.setattr(guard.subprocess, 'run', timeout)
    assert guard.run_proxy_refresh('owned') == {'status': 'failed', 'proxy_fields_updated': False}
    assert 'private-token' not in capsys.readouterr().out


def test_unknown_cli_version_fails_before_any_authentication(monkeypatch):
    monkeypatch.setattr(guard.importlib.metadata, 'version', lambda name: '1.0.0')
    with pytest.raises(ValueError, match='audited'):
        guard.official_proxy_refresh('owned')


def test_new_guard_requires_an_explicit_endpoint_before_network_or_state_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(guard.sys, 'argv', ['guard', '--session', 'owned', '--state-dir', str(tmp_path / 'guard')])
    with pytest.raises(SystemExit) as exc:
        guard.main()
    assert exc.value.code == 2
    assert not (tmp_path / 'guard').exists()


def test_binding_rejects_retargeted_alias_during_server_lookup():
    store, assignment = proxy_fixture()

    def assignments():
        store.records['owned'].endpoint = 'replacement-endpoint'
        return [assignment]

    with pytest.raises(ValueError, match='bound endpoint'):
        guard.verify_existing_binding('owned', 'original-endpoint',
                                      client=SimpleNamespace(list_assignments=assignments), store=store)
    assert store.saves == 0


@pytest.mark.parametrize('endpoint', ['original-endpoint', 'replacement-endpoint'])
def test_binding_requires_matching_local_and_unique_server_identity(endpoint):
    store, assignment = proxy_fixture()
    client = SimpleNamespace(list_assignments=lambda: [assignment])
    if endpoint == 'original-endpoint':
        assert guard.verify_existing_binding('owned', endpoint, client=client, store=store)['binding_verified']
    else:
        with pytest.raises(ValueError):
            guard.verify_existing_binding('owned', endpoint, client=client, store=store)
    assert store.saves == 0


def test_proxy_refresh_cannot_follow_a_reused_alias():
    store, assignment = proxy_fixture()
    store.records['owned'].endpoint = 'replacement-endpoint'

    def forbidden_lookup():
        raise AssertionError('do not contact a replacement endpoint')

    with pytest.raises(ValueError, match='bound endpoint'):
        guard.refresh_existing_proxy('owned', expected_endpoint='original-endpoint',
                                     client=SimpleNamespace(list_assignments=forbidden_lookup), store=store)
    assert store.saves == 0


def test_heartbeat_snapshot_cannot_follow_alias_replacement(tmp_path):
    store, assignment = proxy_fixture()
    captured = []

    def contents(record):
        store.records['owned'].endpoint = 'replacement-endpoint'
        store.records['owned'].url = 'https://replacement.invalid'
        captured.append(record)
        return SimpleNamespace(download=lambda remote, local: Path(local).write_text('{}'))

    assert guard.download_bound_heartbeat('owned', 'original-endpoint', tmp_path / 'heartbeat.json',
                                         store=store, contents_factory=contents)['heartbeat_read']
    assert captured[0].endpoint == 'original-endpoint'
    assert captured[0].url == 'https://old.invalid'
    assert store.saves == 0
    with pytest.raises(ValueError, match='bound endpoint'):
        guard.download_bound_heartbeat('owned', 'original-endpoint', tmp_path / 'heartbeat.json',
                                       store=store, contents_factory=contents)
    assert len(captured) == 1


class FakeReleaseClient:
    def __init__(self, assignments, *, disappear=True, unassign_error=False, after_unassign=None):
        self.assignments = assignments
        self.disappear = disappear
        self.unassign_error = unassign_error
        self.after_unassign = after_unassign
        self.calls = []

    def list_assignments(self):
        self.calls.append(('list',))
        return list(self.assignments)

    def unassign(self, endpoint):
        self.calls.append(('unassign', endpoint))
        if self.disappear:
            self.assignments = [item for item in self.assignments if item.endpoint != endpoint]
        if self.after_unassign:
            self.after_unassign()
        if self.unassign_error:
            raise RuntimeError('private-token-do-not-log')


@pytest.mark.parametrize('alias_state', ['present', 'missing', 'replaced'])
def test_release_is_endpoint_scoped_even_when_alias_missing_or_replaced(alias_state):
    store, assignment = proxy_fixture()
    if alias_state == 'missing':
        del store.records['owned']
    elif alias_state == 'replaced':
        store.records['owned'].endpoint = 'replacement-endpoint'
    before_other = copy.deepcopy(store.records['other'])
    client = FakeReleaseClient([assignment, SimpleNamespace(endpoint='other-endpoint')])
    result = guard.release_bound_endpoint('owned', 'original-endpoint', client=client, store=store)
    assert result['release_confirmed'] and result['backend_absent']
    assert result['status'] == 'released'
    assert client.calls == [('list',), ('unassign', 'original-endpoint'), ('list',)]
    assert [item.endpoint for item in client.assignments] == ['other-endpoint']
    assert store.records['other'] == before_other
    if alias_state == 'replaced':
        assert store.records['owned'].endpoint == 'replacement-endpoint'
        assert result['local_alias_cleanup'] == 'preserved_replacement'
    else:
        assert 'owned' not in store.records


def test_unassign_acknowledgment_does_not_count_as_backend_release():
    store, assignment = proxy_fixture()
    before = copy.deepcopy(store.records)
    client = FakeReleaseClient([assignment], disappear=False)
    result = guard.release_bound_endpoint('owned', 'original-endpoint', client=client, store=store)
    assert result['unassign_acknowledged'] is True
    assert result['release_confirmed'] is False and result['backend_absent'] is False
    assert result['status'] == 'pending'
    assert store.records == before and store.saves == 0


def test_backend_absence_can_confirm_an_uncertain_unassign_response():
    store, assignment = proxy_fixture()
    client = FakeReleaseClient([assignment], unassign_error=True)
    result = guard.release_bound_endpoint('owned', 'original-endpoint', client=client, store=store)
    assert result['release_confirmed'] and result['backend_absent']
    assert result['unassign_requested'] is True and result['unassign_acknowledged'] is False
    assert 'private-token' not in json.dumps(result)


def test_already_absent_backend_needs_no_unassign_and_is_not_claimed_as_own_shutdown():
    store, assignment = proxy_fixture()
    client = FakeReleaseClient([])
    result = guard.release_bound_endpoint('owned', 'original-endpoint', client=client, store=store)
    assert result['status'] == 'already_absent' and result['release_confirmed']
    assert result['unassign_requested'] is False
    assert client.calls == [('list',)]


def test_ambiguous_backend_identity_never_requests_release():
    store, assignment = proxy_fixture()
    client = FakeReleaseClient([assignment, assignment])
    result = guard.release_bound_endpoint('owned', 'original-endpoint', client=client, store=store)
    assert result['status'] == 'ambiguous' and not result['release_confirmed']
    assert client.calls == [('list',)] and store.saves == 0


def test_release_cleanup_preserves_concurrent_alias_replacement_and_other_writes():
    store, assignment = proxy_fixture()

    def replace_alias():
        store.records['owned'].endpoint = 'replacement-endpoint'
        store.records['other'].kernel_id = 'new-other-kernel'

    client = FakeReleaseClient([assignment], after_unassign=replace_alias)
    result = guard.release_bound_endpoint('owned', 'original-endpoint', client=client, store=store)
    assert result['release_confirmed'] and result['local_alias_cleanup'] == 'preserved_replacement'
    assert store.records['owned'].endpoint == 'replacement-endpoint'
    assert store.records['other'].kernel_id == 'new-other-kernel'
    assert store.saves == 0


def test_release_requires_a_successful_confirmation_lookup():
    store, assignment = proxy_fixture()
    client = FakeReleaseClient([assignment])
    original_lookup = client.list_assignments

    def lookup():
        if len(client.calls) > 1:
            raise RuntimeError('private-token-in-request')
        return original_lookup()

    client.list_assignments = lookup
    result = guard.release_bound_endpoint('owned', 'original-endpoint', client=client, store=store)
    assert result['unassign_acknowledged'] and not result['release_confirmed']
    assert store.saves == 0 and 'private-token' not in json.dumps(result)


@pytest.mark.parametrize('action,limit', [('bind', 45), ('heartbeat', 45), ('release', 90)])
def test_bound_operation_timeout_is_sanitized_and_never_confirms_release(action, limit, monkeypatch):
    def timeout(command, **kwargs):
        assert kwargs['timeout'] == limit
        assert command[command.index('--endpoint') + 1] == 'original-endpoint'
        raise guard.subprocess.TimeoutExpired(command, limit, output=b'private-token')

    monkeypatch.setattr(guard.subprocess, 'run', timeout)
    assert guard.run_bound_operation(action, 'owned', 'original-endpoint') == {'status': 'failed'}


def test_guard_retries_unconfirmed_release_instead_of_exiting_on_successful_request(tmp_path, monkeypatch):
    monkeypatch.setattr(guard.sys, 'argv', ['guard', '--session', 'owned', '--endpoint', 'original-endpoint',
                        '--state-dir', str(tmp_path / 'guard'), '--allocation-request-unix', '100'])
    monkeypatch.setattr(guard.time, 'time', lambda: 3401.0)
    monkeypatch.setattr(guard.time, 'sleep', lambda seconds: None)
    monkeypatch.setattr(guard, 'run_proxy_refresh', lambda *args: {'status': 'failed'})
    calls = []

    def operation(action, session, endpoint, destination=None):
        if action == 'bind':
            return {'binding_verified': True}
        if action == 'heartbeat':
            # A successful read with no receipt written: the idle clock stays at the allocation request.
            return {'status': 'downloaded', 'heartbeat_read': True}
        calls.append(endpoint)
        confirmed = len(calls) == 2
        return {'status': 'released' if confirmed else 'pending', 'unassign_acknowledged': True,
                'release_confirmed': confirmed, 'backend_absent': confirmed}

    monkeypatch.setattr(guard, 'run_bound_operation', operation)
    assert guard.main() == 0
    assert calls == ['original-endpoint', 'original-endpoint']
    events = [json.loads(line) for line in (tmp_path / 'guard' / 'guard.jsonl').read_text().splitlines()]
    assert events[0]['release']['release_confirmed'] is False
    assert events[1]['release']['release_confirmed'] is True


def test_failed_initial_binding_never_downloads_or_releases(tmp_path, monkeypatch):
    monkeypatch.setattr(guard.sys, 'argv', ['guard', '--session', 'owned', '--endpoint', 'original-endpoint',
                        '--state-dir', str(tmp_path / 'guard')])
    calls = []

    def operation(action, *args):
        calls.append(action)
        return {'status': 'failed'}

    monkeypatch.setattr(guard, 'run_bound_operation', operation)
    assert guard.main() == 2 and calls == ['bind']
    assert json.loads((tmp_path / 'guard' / 'binding.json').read_text())['status'] == 'failed'


@pytest.mark.parametrize('returncode,status,absent,confirmed', [
    (0, 'released', True, True), (0, 'already_absent', True, True),
    (0, 'pending', True, False), (0, 'released', False, False), (2, 'released', True, False),
])
def test_child_success_requires_consistent_release_evidence(monkeypatch, returncode, status, absent, confirmed):
    value = {'status': status, 'backend_absent': absent, 'release_confirmed': True,
             'unassign_requested': True, 'unassign_acknowledged': True,
             'local_alias_cleanup': 'removed_matching_alias', 'extra': 'private-token'}
    monkeypatch.setattr(guard.subprocess, 'run', lambda *args, **kwargs:
                        SimpleNamespace(returncode=returncode, stdout=json.dumps(value)))
    result = guard.run_bound_operation('release', 'owned', 'original-endpoint')
    assert result['release_confirmed'] is confirmed
    assert 'private-token' not in json.dumps(result)


def test_release_child_failure_never_emits_raw_errors(monkeypatch, capsys):
    monkeypatch.setattr(guard.sys, 'argv', ['guard', '--session', 'owned', '--endpoint', 'original-endpoint',
                                         '--operation', 'release'])
    monkeypatch.setattr(guard.logging, 'disable', lambda level: None)

    def fail(*args):
        raise RuntimeError('private-token-in-release-error')

    monkeypatch.setattr(guard, 'official_operation', fail)
    assert guard.main() == 2
    captured = capsys.readouterr()
    assert 'private-token' not in captured.out + captured.err
    assert json.loads(captured.out) == {'status': 'failed'}


@pytest.mark.parametrize('confirmed,exit_code', [(False, 2), (True, 0)])
def test_public_manual_release_uses_bounded_child_without_creating_guard_state(monkeypatch, capsys, confirmed, exit_code):
    monkeypatch.setattr(guard.sys, 'argv', ['guard', '--session', 'owned', '--endpoint', 'original-endpoint',
                                         '--release-now'])
    calls = []

    def operation(action, session, endpoint):
        calls.append((action, session, endpoint))
        return {'status': 'released' if confirmed else 'failed', 'release_confirmed': confirmed,
                'backend_absent': confirmed}

    monkeypatch.setattr(guard, 'run_bound_operation', operation)
    assert guard.main() == exit_code
    assert calls == [('release', 'owned', 'original-endpoint')]
    assert json.loads(capsys.readouterr().out)['release_confirmed'] is confirmed


def test_host_suspension_is_not_idle_time_and_a_failed_read_cannot_release():
    # 2026-10-04: the host slept for 82 minutes; on resume the guard's first heartbeat read failed and the
    # wall-clock gap was counted as idle, releasing three sessions whose evaluations were still running.
    assert guard.suspend_gap(4945.0, 3.0) == pytest.approx(4942.0)
    assert guard.suspend_gap(4945.0, 4945.0) == pytest.approx(4945.0 - guard.MAX_TICK_SECONDS)
    assert guard.suspend_gap(16.0, 16.0) == 0.0
    assert guard.suspend_gap(70.0, 15.0) == 0.0  # below the floor: a slow tick, not a suspension
    assert guard.suspend_gap(100.0, 15.0) == pytest.approx(85.0)
    assert not guard.may_release(4945.0, idle_seconds=3300, read_ok=False, failed_read_run=3.0)
    assert guard.may_release(3400.0, idle_seconds=3300, read_ok=True, failed_read_run=0.0)
    assert guard.may_release(3400.0, idle_seconds=3300, read_ok=False, failed_read_run=3300.0)
    assert not guard.may_release(100.0, idle_seconds=3300, read_ok=True, failed_read_run=0.0)
