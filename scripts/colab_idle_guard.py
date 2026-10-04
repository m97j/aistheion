"""Stop one explicitly managed Colab session after GPU inactivity; never allocate."""
import argparse
import importlib.metadata
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
import time

PROXY_REFRESH_INTERVAL_SECONDS = 1800
PROXY_REFRESH_TIMEOUT_SECONDS = 35
HEARTBEAT_TIMEOUT_SECONDS = 45
RELEASE_TIMEOUT_SECONDS = 90
HEARTBEAT_REMOTE_PATH = '/content/aistheion-control/gpu_activity.json'


def _bound_record(session, endpoint, store):
    record = store.get(session)
    if record is None or record.name != session or record.endpoint != endpoint:
        raise ValueError('local alias does not match the bound endpoint')
    return record


def verify_existing_binding(session, endpoint, *, client, store):
    """Verify a new guard's explicit binding without creating any resource."""
    _bound_record(session, endpoint, store)
    matches = [item for item in client.list_assignments() if item.endpoint == endpoint]
    if len(matches) != 1:
        raise ValueError('bound assignment is absent or ambiguous')
    # The alias may have changed while the server request was in flight.
    _bound_record(session, endpoint, store)
    return {'status': 'bound', 'binding_verified': True}


def download_bound_heartbeat(session, endpoint, destination, *, store, contents_factory):
    """Use a captured matching record, never re-resolve a mutable alias."""
    record = _bound_record(session, endpoint, store)
    # ContentsClient captures URL/token and does not write the session store.
    # An alias replacement after this read cannot redirect the file request.
    contents_factory(record).download(HEARTBEAT_REMOTE_PATH, str(destination))
    return {'status': 'downloaded', 'heartbeat_read': True}


def _remove_released_alias(session, endpoint, store):
    """Delete only the released endpoint's alias using a fresh locked record."""
    with store._lock_exclusive() as handle:
        records = store._load_raw(handle)
        current = records.get(session)
        if current is None:
            return 'already_absent'
        if current.name != session or current.endpoint != endpoint:
            return 'preserved_replacement'
        del records[session]
        store._save_raw(handle, records)
    return 'removed_matching_alias'


def release_bound_endpoint(session, endpoint, *, client, store):
    """Release the immutable endpoint and require independent backend absence.

    The alias is deliberately not used to select the assignment. It may have
    disappeared or now name another runtime. No zero exit code or unassign
    response by itself establishes release. A failed or timed-out caller can
    retry this operation without allocating or retargeting anything.
    """
    result = {'status': 'failed', 'release_confirmed': False,
              'unassign_requested': False, 'unassign_acknowledged': False,
              'backend_absent': False, 'local_alias_cleanup': 'not_attempted'}
    try:
        matches = [item for item in client.list_assignments() if item.endpoint == endpoint]
        if len(matches) > 1:
            return {**result, 'status': 'ambiguous'}
        if matches:
            result['unassign_requested'] = True
            try:
                client.unassign(endpoint)
                result['unassign_acknowledged'] = True
            except Exception:
                # The request may have reached the backend before an error.
                # Only a fresh assignment listing decides the final outcome.
                pass
            if any(item.endpoint == endpoint for item in client.list_assignments()):
                return {**result, 'status': 'pending'}
        result.update(status='released' if matches else 'already_absent',
                      release_confirmed=True, backend_absent=True)
    except Exception:
        return result
    try:
        result['local_alias_cleanup'] = _remove_released_alias(session, endpoint, store)
    except Exception:
        # Local cleanup failure does not undo observed backend absence.
        result['local_alias_cleanup'] = 'failed'
    return result


def refresh_existing_proxy(session, *, client, store, expected_endpoint=None):
    """Replace only proxy fields of one existing alias under the CLI store lock.

    The request happens outside the lock. The current record is reloaded under
    the exclusive lock so concurrent kernel/session/daemon updates are retained.
    No assignment, kernel, alias or activity record is created or removed.
    """
    initial = store.get(session)
    if initial is None or initial.name != session or not initial.endpoint:
        raise ValueError('existing named assignment required for proxy refresh')
    endpoint = initial.endpoint
    if expected_endpoint is not None and endpoint != expected_endpoint:
        raise ValueError('local alias does not match the bound endpoint')
    matches = [item for item in client.list_assignments() if item.endpoint == endpoint]
    if len(matches) != 1:
        raise ValueError('existing assignment identity is absent or ambiguous')
    proxy = matches[0].runtime_proxy_info
    if (not isinstance(proxy.token, str) or not proxy.token
            or not isinstance(proxy.url, str) or not proxy.url.startswith('https://')
            or proxy.token_expires_in_seconds <= 0):
        raise ValueError('assignment did not return a valid fresh proxy')
    # These are the audited CLI0.6.0 store primitives. Calling public add()
    # after an unlocked get() would overwrite concurrently updated fields.
    with store._lock_exclusive() as handle:
        current_sessions = store._load_raw(handle)
        current = current_sessions.get(session)
        if current is None or current.name != session or current.endpoint != endpoint:
            raise ValueError('named assignment changed during proxy refresh')
        current_sessions[session] = current.model_copy(update={'token': proxy.token, 'url': proxy.url})
        store._save_raw(handle, current_sessions)
    return {'status': 'refreshed', 'proxy_fields_updated': True}


def _official_state():
    """Use cached OAuth in a fresh bounded child; never start a login flow."""
    if importlib.metadata.version('google-colab-cli') != '0.6.0':
        raise ValueError('runtime manager supports only audited CLI0.6.0')
    from colab_cli import auth
    from colab_cli.common import State

    def refuse_interactive_login(*args, **kwargs):
        raise RuntimeError('noninteractive cached authentication required')

    # Process-local only: refreshing an existing OAuth credential remains the
    # official client's behavior, but a background guard cannot request consent.
    auth._run_remote_flow = refuse_interactive_login
    return State()


def official_proxy_refresh(session, endpoint=None):
    state = _official_state()
    return refresh_existing_proxy(session, client=state.client, store=state.store,
                                  expected_endpoint=endpoint)


def official_operation(action, session, endpoint, destination=None):
    state = _official_state()
    if action == 'bind':
        return verify_existing_binding(session, endpoint, client=state.client, store=state.store)
    if action == 'release':
        return release_bound_endpoint(session, endpoint, client=state.client, store=state.store)
    if action == 'heartbeat':
        from colab_cli.contents import ContentsClient
        return download_bound_heartbeat(session, endpoint, destination,
                                        store=state.store, contents_factory=ContentsClient)
    raise ValueError('unsupported operation')


def run_bound_operation(action, session, endpoint, destination=None):
    """Keep all official-client output private and bound its wall-clock time."""
    timeout = RELEASE_TIMEOUT_SECONDS if action == 'release' else HEARTBEAT_TIMEOUT_SECONDS
    command = [sys.executable, str(Path(__file__).resolve()), '--session', session,
               '--endpoint', endpoint, '--operation', action]
    if destination is not None:
        command.extend(['--heartbeat-destination', str(destination)])
    try:
        child = subprocess.run(command, capture_output=True, timeout=timeout)
        value = json.loads(child.stdout)
        if not isinstance(value, dict):
            return {'status': 'failed'}
        if action == 'release':
            # Copy only defined scalar fields; never relay arbitrary child text.
            statuses = {'released', 'already_absent', 'pending', 'ambiguous', 'failed'}
            cleanup = {'not_attempted', 'already_absent', 'preserved_replacement',
                       'removed_matching_alias', 'failed'}
            if value.get('status') not in statuses or value.get('local_alias_cleanup') not in cleanup:
                return {'status': 'failed'}
            result = {key: value.get(key) is True for key in
                      ('release_confirmed', 'unassign_requested', 'unassign_acknowledged', 'backend_absent')}
            result.update(status=value['status'], local_alias_cleanup=value['local_alias_cleanup'])
            if (child.returncode != 0 or not result['backend_absent']
                    or result['status'] not in {'released', 'already_absent'}):
                result['release_confirmed'] = False
            return result
        key, status = ('binding_verified', 'bound') if action == 'bind' else ('heartbeat_read', 'downloaded')
        if child.returncode == 0 and value.get('status') == status and value.get(key) is True:
            return {'status': status, key: True}
    except (subprocess.TimeoutExpired, OSError, ValueError):
        pass
    return {'status': 'failed'}


def run_proxy_refresh(session, endpoint=None):
    """Bound network/auth latency and return only a sanitized refresh outcome."""
    try:
        command = [sys.executable, str(Path(__file__).resolve()),
                   '--session', session, '--refresh-proxy-only']
        if endpoint is not None:
            command.extend(['--endpoint', endpoint])
        result = subprocess.run(command,
                                capture_output=True, timeout=PROXY_REFRESH_TIMEOUT_SECONDS)
        value = json.loads(result.stdout)
        if (result.returncode == 0 and isinstance(value, dict)
                and value.get('status') == 'refreshed' and value.get('proxy_fields_updated') is True):
            return {'status': 'refreshed', 'proxy_fields_updated': True}
        return {'status': 'failed', 'proxy_fields_updated': False}
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return {'status': 'failed', 'proxy_fields_updated': False}


MAX_TICK_SECONDS = 900.0
SUSPEND_GAP_FLOOR_SECONDS = 60.0


def suspend_gap(wall_elapsed, mono_elapsed, *, max_tick_seconds=MAX_TICK_SECONDS):
    """Seconds of the last guard tick during which the guard itself was not running (host standby).

    A tick is one bounded heartbeat read plus a fifteen-second sleep, so wall time beyond the monotonic
    time or beyond the longest possible tick was spent suspended. The session's activity during a
    suspension is unknown to the guard and must not be counted as idle time.
    """
    gap = max(wall_elapsed - mono_elapsed, wall_elapsed - max_tick_seconds, 0.0)
    return gap if gap >= SUSPEND_GAP_FLOOR_SECONDS else 0.0


def may_release(idle, *, idle_seconds, read_ok, failed_read_run):
    """Release only on evidence: a successful heartbeat read showing the idle limit, or heartbeat reads
    that have failed for the whole idle window of guard run time (the endpoint is unreachable)."""
    return idle >= idle_seconds and (read_ok or failed_read_run >= idle_seconds)


def heartbeat_activity(value, *, session, previous, now):
    if not isinstance(value, dict) or value.get('session') != session:
        return previous
    activity, observed = value.get('last_active_unix'), value.get('observed_unix')
    if (type(activity) not in (int, float) or type(observed) not in (int, float)
            or not previous <= activity <= observed <= now + 30 or now - observed > 90):
        return previous
    return max(previous, min(activity, now))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--endpoint', help='Exact assignment endpoint captured at allocation; never an alias')
    parser.add_argument('--state-dir')
    parser.add_argument('--release-now', action='store_true',
                        help='Release only the recorded endpoint and confirm backend absence')
    parser.add_argument('--refresh-proxy-only', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--operation', choices=['bind', 'heartbeat', 'release'], help=argparse.SUPPRESS)
    parser.add_argument('--heartbeat-destination', help=argparse.SUPPRESS)
    parser.add_argument('--idle-seconds', type=int, default=3300)
    parser.add_argument('--allocation-request-unix', type=float)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', args.session):
        parser.error('explicit managed session name required')
    if args.endpoint is not None and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,255}', args.endpoint):
        parser.error('explicit assignment endpoint identifier required')
    if sum(bool(value) for value in (args.release_now, args.operation, args.refresh_proxy_only)) > 1:
        parser.error('select exactly one lifecycle operation')
    if args.refresh_proxy_only:
        logging.disable(logging.CRITICAL)
        try:
            result = official_proxy_refresh(args.session, args.endpoint)
        except Exception:
            # Exception text and request URLs may contain credentials. Nothing
            # from the official client's raw exception is emitted or retained.
            print(json.dumps({'status': 'failed', 'proxy_fields_updated': False}))
            return 2
        print(json.dumps(result))
        return 0
    if not args.endpoint:
        parser.error('--endpoint is required; a mutable session alias is insufficient')
    if args.release_now:
        result = run_bound_operation('release', args.session, args.endpoint)
        print(json.dumps(result))
        return 0 if result.get('release_confirmed') is True and result.get('backend_absent') is True else 2
    if args.operation:
        if args.operation == 'heartbeat' and not args.heartbeat_destination:
            parser.error('heartbeat destination required')
        logging.disable(logging.CRITICAL)
        try:
            result = official_operation(args.operation, args.session, args.endpoint,
                                        args.heartbeat_destination)
        except Exception:
            result = {'status': 'failed'}
        print(json.dumps(result))
        return 0 if any(result.get(key) is True for key in
                        ('binding_verified', 'heartbeat_read', 'release_confirmed')) else 2
    if not args.state_dir:
        parser.error('--state-dir is required for the idle guard')
    if not 60 <= args.idle_seconds <= 3300:
        parser.error('idle limit must leave teardown margin within one hour')
    root = Path(args.state_dir)
    root.mkdir(parents=True, exist_ok=False)
    last_active = args.allocation_request_unix or time.time()
    if not 0 < last_active <= time.time():
        parser.error('allocation timestamp must be a past positive Unix time')
    receipt = root / 'last_heartbeat.json'
    log = root / 'guard.jsonl'
    binding = run_bound_operation('bind', args.session, args.endpoint)
    with (root / 'binding.json').open('x', encoding='utf-8') as handle:
        json.dump({'schema_version': 1, 'session': args.session, 'endpoint': args.endpoint,
                   'allocation_request_unix': last_active, 'observed_unix': time.time(), **binding}, handle)
    if binding.get('binding_verified') is not True:
        # A new manager must not assume ownership of an unverified endpoint.
        return 2
    next_proxy_refresh = 0.0
    previous_wall, previous_mono, failed_read_run = time.time(), time.monotonic(), 0.0
    while True:
        proxy_refresh = None
        if time.monotonic() >= next_proxy_refresh:
            proxy_refresh = run_proxy_refresh(args.session, args.endpoint)
            next_proxy_refresh = time.monotonic() + PROXY_REFRESH_INTERVAL_SECONDS
        heartbeat = run_bound_operation('heartbeat', args.session, args.endpoint, receipt)
        read_ok = heartbeat.get('heartbeat_read') is True
        now, mono = time.time(), time.monotonic()
        wall_elapsed, mono_elapsed = now - previous_wall, mono - previous_mono
        previous_wall, previous_mono = now, mono
        gap = suspend_gap(wall_elapsed, mono_elapsed)
        if gap:
            # The host (and this guard) was suspended: the session's activity meanwhile is unknown, not idle.
            last_active = min(now, last_active + gap)
        failed_read_run = 0.0 if read_ok else failed_read_run + max(mono_elapsed, 0.0)
        if read_ok and receipt.exists():
            try:
                last_active = heartbeat_activity(json.loads(receipt.read_text()), session=args.session,
                                                 previous=last_active, now=now)
            except (ValueError, OSError):
                pass
        idle = now - last_active
        event = {'unix': now, 'idle_seconds': idle, 'heartbeat_read': read_ok}
        if gap:
            event['suspend_gap_seconds'] = gap
        if failed_read_run:
            event['failed_read_run_seconds'] = failed_read_run
        if proxy_refresh is not None:
            event['proxy_refresh'] = proxy_refresh
        if may_release(idle, idle_seconds=args.idle_seconds, read_ok=read_ok, failed_read_run=failed_read_run):
            released = run_bound_operation('release', args.session, args.endpoint)
            event.update({'stop_requested': True, 'release': released})
            with log.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(event) + '\n')
            if released.get('release_confirmed') is True and released.get('backend_absent') is True:
                return 0
        else:
            with log.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(event) + '\n')
        time.sleep(15)


if __name__ == '__main__':
    raise SystemExit(main())
