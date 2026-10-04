"""Run a reviewed argv job on its current host and preserve logs/exit metadata."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def execute(spec):
    if os.name != 'posix':
        raise RuntimeError('job supervision requires POSIX process-group termination')
    if set(spec) != {'argv', 'cwd', 'output_dir', 'timeout_seconds'}:
        raise ValueError('job requires argv/cwd/output_dir/timeout_seconds')
    argv = spec['argv']
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and '\x00' not in x for x in argv):
        raise ValueError('argv must be a nonempty string array')
    if type(spec['timeout_seconds']) is not int or not 1 <= spec['timeout_seconds'] <= 86400:
        raise ValueError('a bounded timeout of at most one day is required')
    output = Path(spec['output_dir'])
    output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    (output/'job_receipt.json').write_text(json.dumps({'started_unix': start, 'argv': argv,
        'cwd': spec['cwd'], 'timeout_seconds': spec['timeout_seconds']}), encoding='utf-8')
    status = {'started_unix': start, 'complete': False}
    try:
        with (output/'stdout.log').open('x') as stdout, (output/'stderr.log').open('x') as stderr:
            process = subprocess.Popen(argv, cwd=spec['cwd'], stdout=stdout, stderr=stderr,
                                       shell=False, start_new_session=True)
            try:
                code = process.wait(timeout=spec['timeout_seconds'])
            except subprocess.TimeoutExpired:
                # This job owns a new process group, including nested workers.
                # Terminating only the parent would leave GPU grandchildren alive.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=10)
                raise
        status.update(exit_code=code, complete=True, timed_out=False)
    except subprocess.TimeoutExpired:
        status.update(exit_code=124, complete=True, timed_out=True)
    except Exception as exc:
        status.update(exit_code=125, complete=True, error_type=type(exc).__name__)
    finally:
        status['finished_unix'] = time.time()
        (output/'exit_status.json').write_text(json.dumps(status), encoding='utf-8')
    return status['exit_code']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True)
    args = parser.parse_args()
    raise SystemExit(execute(json.loads(Path(args.spec).read_text())))
