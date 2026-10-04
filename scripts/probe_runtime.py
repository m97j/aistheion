"""Write hardware/software metadata on an already allocated host. No training."""
import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def probe():
    report = {
        'schema_version': 1, 'utc': datetime.now(timezone.utc).isoformat(),
        'platform': platform.system(), 'python': platform.python_version(),
        'training_started': False, 'throughput_measured': False,
        'packages': {}, 'cuda_available': False, 'devices': [],
        'logical_cpu_count': os.cpu_count(),
    }
    report['disk_free_bytes'] = shutil.disk_usage('/content' if Path('/content').is_dir() else Path.cwd()).free
    try:
        import psutil
        report['host_memory_total_bytes'] = psutil.virtual_memory().total
        report['host_memory_available_bytes'] = psutil.virtual_memory().available
    except ImportError:
        report['host_memory_total_bytes'] = None
    for name in ('torch', 'numpy', 'safetensors', 'huggingface-hub', 'hydra-core', 'wandb'):
        try:
            report['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report['packages'][name] = None
    if shutil.which('nvidia-smi'):
        for field, args in (
            ('nvidia_smi', ['--query-gpu=name,memory.total,driver_version', '--format=csv,noheader']),
            ('topology', ['topo', '-m']),
        ):
            result = subprocess.run(['nvidia-smi', *args], capture_output=True, text=True, timeout=30)
            report[field] = {'exit_code': result.returncode, 'stdout': result.stdout[:16000]}
    if report['packages']['torch']:
        import torch
        report['torch_cuda_build'] = torch.version.cuda
        report['cuda_available'] = torch.cuda.is_available()
        if report['cuda_available']:
            for index in range(torch.cuda.device_count()):
                properties = torch.cuda.get_device_properties(index)
                with torch.cuda.device(index):
                    bf16 = torch.cuda.is_bf16_supported()
                report['devices'].append({
                    'index': index, 'name': properties.name,
                    'total_memory_bytes': properties.total_memory,
                    'compute_capability': [properties.major, properties.minor],
                    'bf16_supported': bf16,
                })
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(destination)
    report = probe()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({'output': str(destination), 'cuda_available': report['cuda_available'],
                      'gpu_count': len(report['devices']), 'training_started': False}))
