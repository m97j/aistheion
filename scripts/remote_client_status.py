"""Report local client readiness without reading credentials or calling APIs."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil


def status():
    packages = {}
    for name in ('google-colab-cli', 'huggingface-hub'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        'platform': platform.system(), 'python': platform.python_version(),
        'packages': packages, 'ssh_available': shutil.which('ssh') is not None,
        'colab_oauth_cache_exists': (Path.home() / '.config/colab-cli/token.json').is_file(),
        'hf_cache_exists': (Path(os.environ.get('HF_HOME', Path.home() / '.cache/huggingface')) / 'token').is_file(),
        'credentials_validated': False, 'remote_session_checked': False,
        'runtime_allocated_by_probe': False,
    }


if __name__ == '__main__':
    print(json.dumps(status(), indent=2))
