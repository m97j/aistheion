"""Remote activity heartbeat for an explicitly managed GPU validation session."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def sample_activity():
    result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                            text=True, capture_output=True, timeout=15)
    values = [int(value.strip()) for value in result.stdout.splitlines() if value.strip().isdigit()]
    return bool(result.returncode == 0 and any(value > 0 for value in values))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--session', required=True)
    args = parser.parse_args()
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    # The client starts its idle clock at allocation; creating this observer is
    # not GPU work and must not reset that clock.
    last_active = 0.0
    while True:
        now = time.time()
        try:
            active = sample_activity()
        except Exception:
            active = False
        if active:
            last_active = now
        payload = {'session': args.session, 'observed_unix': now,
                   'last_active_unix': last_active, 'gpu_active': active}
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload), encoding='utf-8')
        os.replace(temporary, target)
        time.sleep(10)
