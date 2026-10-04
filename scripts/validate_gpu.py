"""Bounded device correctness and throughput checks; not a benchmark result."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from safetensors.torch import load_file
from aistheion.data import WindowDataset
from aistheion.fixtures import generate_fixture_dataset
from aistheion.model import ModelConfig, AistheionModel
from aistheion.training.engine import Trainer, seed_all, precision_context
from aistheion.training.run import run_experiment


def configuration(manifest, device, precision, temporal):
    config_dir = str(Path(__file__).resolve().parents[1] / 'configs')
    with initialize_config_dir(version_base='1.3', config_dir=config_dir):
        cfg = OmegaConf.to_container(compose(config_name='train'), resolve=True)
    cfg.update(device=device, precision=precision, threads=2)
    cfg['data'].update(manifest=str(manifest), context_length=8, stride=8, normalize=False)
    cfg['model'].update(width=64, heads=4, spatial_layers=1, temporal_layers=2,
                        temporal=temporal)
    cfg['train'].update(steps=12, batch_size=4, accumulation_steps=2,
                        eval_every=6, checkpoint_every=6, eval_batches=2, profile_warmup=3)
    cfg['scheduler']['warmup_steps'] = 2
    return cfg


def exact_resume(cfg, output, original, *, checkpoint_step=6):
    cfg = deepcopy(cfg)
    cfg['resume'] = str(original / 'checkpoints' / f'step_{checkpoint_step:08d}')
    job = output.parent / (output.name + '_config.json')
    job.write_text(json.dumps(cfg), encoding='utf-8')
    command = [sys.executable, __file__, 'worker', '--config', str(job), '--output', str(output)]
    if cfg['device'] == 'cpu':
        command.append('--allow-cpu-smoke')
    subprocess.run(command,
                   check=True, timeout=600)
    final_step = cfg['train']['steps']
    left = load_file(str(original / 'checkpoints' / f'step_{final_step:08d}' / 'model.safetensors'))
    right = load_file(str(output / 'checkpoints' / f'step_{final_step:08d}' / 'model.safetensors'))
    equal = left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)
    if not equal:
        raise AssertionError('fresh-process resumed final weights differ')
    a = [json.loads(line) for line in (original / 'metrics.jsonl').read_text().splitlines()][checkpoint_step:]
    b = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
    fields = ('total', 'lr', 'amp_scale', 'amp_overflow_retries')
    if not all(all(x.get(k) == y.get(k) for k in fields) for x, y in zip(a, b)) or len(a) != len(b):
        raise AssertionError('resumed loss/schedule differs')
    return {'fresh_process_resume_bitwise_equal': True, 'tensor_count': len(left),
            'loss_and_lr_equal': True, 'amp_recovery_timeline_equal': True}


def accumulation_check(manifest, device):
    cfg = configuration(manifest, device, 'fp32', 'attention')
    ds = WindowDataset(manifest, 'train', 8, normalize=False, stride=8)
    def make(batch, accumulation):
        seed_all(19)
        return Trainer(AistheionModel(ModelConfig(**cfg['model'])), ds, device=device,
                       seed=29, batch_size=batch, accumulation_steps=accumulation,
                       weight_decay=0., clip_norm=1e8)
    one, two = make(8, 1), make(4, 2)
    a, b = one.step(), two.step()
    maximum = 0.
    for left, right in zip(one.model.parameters(), two.model.parameters()):
        torch.testing.assert_close(left, right, atol=3e-6, rtol=3e-5)
        maximum = max(maximum, float((left-right).abs().max().detach()))
    if abs(a['total'] - b['total']) > 2e-5:
        raise AssertionError('accumulation loss differs beyond declared tolerance')
    return {'max_parameter_abs_difference': maximum, 'loss_abs_difference': abs(a['total']-b['total']),
            'effective_batch': 8, 'atol': 3e-6, 'rtol': 3e-5}


@torch.no_grad()
def information_flow(cfg):
    device = cfg['device']
    model = AistheionModel(ModelConfig(**cfg['model'])).to(device).eval()
    data = {'rgb': torch.rand(2, 5, 3, 32, 32, device=device),
            'proprio': torch.rand(2, 5, 2, device=device),
            'actions': torch.rand(2, 4, 2, device=device)*2-1}
    # Information permissions are checked in FP32; lower-precision update and
    # recovery are evaluated separately and are not expected to match FP32 bits.
    first = model(**data)
    changed = {key: value.clone() for key, value in data.items()}
    changed['rgb'][:, 2:] = torch.rand_like(changed['rgb'][:, 2:])
    changed['proprio'][:, 2:] += 5
    changed['actions'][:, 1:] *= -1
    second = model(**changed)
    torch.testing.assert_close(first['policy'][:, :2], second['policy'][:, :2], atol=2e-6, rtol=2e-6)
    rgb, prop, actions = data['rgb'][:, :4], data['proprio'][:, :4], data['actions']
    full, _, _ = model.observe(rgb, prop, actions)
    cache, parts = None, []
    for index in range(4):
        belief, _, cache = model.observe(rgb[:, index:index+1], prop[:, index:index+1],
                                         actions[:, index:index+1], cache)
        parts.append(belief)
    torch.testing.assert_close(full, torch.cat(parts, 1), atol=3e-5, rtol=3e-5)
    return {'future_observation_and_current_action_excluded': True, 'streaming_matches_prefix': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('suite', 'worker', 'profile'))
    parser.add_argument('--output', required=True)
    parser.add_argument('--config')
    parser.add_argument('--allow-cpu-smoke', action='store_true')
    parser.add_argument('--precisions', default='fp32,bf16,fp16')
    parser.add_argument('--temporals', default='attention,gru,hybrid')
    args = parser.parse_args()
    device = 'cpu' if args.allow_cpu_smoke else 'cuda'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; CPU cannot satisfy GPU validation')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    output = Path(args.output)
    if args.mode in ('worker', 'profile'):
        if not args.config:
            parser.error('--config is required')
        cfg = json.loads(Path(args.config).read_text())
        if args.mode == 'profile' and cfg['device'] != 'cuda' and not args.allow_cpu_smoke:
            raise ValueError('GPU profile configuration must use CUDA')
        _, profile = run_experiment(cfg, output)
        print(json.dumps({'output': str(output), 'device': cfg['device'],
                          'frames_per_second': profile['transition_frames_per_second']}))
        return
    output.mkdir(parents=True, exist_ok=False)
    manifest = generate_fixture_dataset(output/'fixture', episodes=24, horizon=24, seed=7)
    report = {'evidence_tier': 'engineering_fixture', 'device': device,
              'research_conclusion': None, 'checks': [], 'all_passed': False}
    try:
        report['accumulation'] = accumulation_check(manifest, device)
        for temporal in args.temporals.split(','):
            for precision in args.precisions.split(','):
                cfg = configuration(manifest, device, precision, temporal)
                name = f'{temporal}-{precision}'
                original, profile = run_experiment(cfg, output/name)
                check = {'temporal': temporal, 'precision': precision,
                         'finite_updates': cfg['train']['steps'],
                         'peak_allocated_bytes': profile['cuda_peak_allocated_bytes'],
                         'peak_reserved_bytes': profile['cuda_peak_reserved_bytes']}
                rows = [json.loads(line) for line in (original/'metrics.jsonl').read_text().splitlines()]
                check['amp_overflow_retries'] = sum(row['amp_overflow_retries'] for row in rows)
                check['final_amp_scale'] = rows[-1]['amp_scale']
                check.update(information_flow(cfg))
                check.update(exact_resume(cfg, output/(name+'-resumed'), original))
                report['checks'].append(check)
                (output/'status.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        report['all_passed'] = True
    except Exception as exc:
        report['error_type'] = type(exc).__name__
        raise
    finally:
        (output/'status.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
