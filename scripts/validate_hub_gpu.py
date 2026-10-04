"""Explicit private-Hub durability test on CUDA; all tensor files stay on this host."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

from validate_gpu import configuration, generate_fixture_dataset, torch, load_file, run_experiment
from aistheion.training.checkpoints import download_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--path-prefix', required=True)
    parser.add_argument('--scratch', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; this test performs an explicit Hub write')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 support required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    scratch, output = Path(args.scratch).resolve(), Path(args.output).resolve()
    if scratch == output or scratch in output.parents or output in scratch.parents:
        raise ValueError('tensor scratch and metadata output must be separate, nonnested directories')
    if scratch.exists() or output.exists():
        raise FileExistsError('scratch and metadata outputs must both be new')
    scratch.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    report = {'evidence_tier':'engineering_fixture', 'all_passed':False, 'repo_id':args.repo_id}
    try:
        manifest = generate_fixture_dataset(scratch/'fixture', episodes=24, horizon=24, seed=7)
        cfg = configuration(manifest, 'cuda', 'bf16', 'hybrid')
        cfg['train'].update(steps=8, eval_every=4, checkpoint_every=4, profile_warmup=2)
        cfg['checkpoint'].update(enabled=True, repo_id=args.repo_id, path_prefix=args.path_prefix,
                                 private_required=True, create_repo=False)
        original, _ = run_experiment(cfg, scratch/'continuous')
        receipts = [json.loads(p.read_text()) for p in sorted(original.glob('checkpoint_receipt_*.json'))]
        report['receipts'] = [entry['hub'] for entry in receipts]
        receipt = next(entry['hub'] for entry in receipts if entry['step'] == 4)
        fetched = download_snapshot(repo_id=args.repo_id, commit_oid=receipt['commit_oid'],
                    remote_path=receipt['snapshot'], cache_dir=scratch/'fresh_hub_cache')
        resumed_cfg = deepcopy(cfg)
        resumed_cfg['resume'] = str(fetched)
        resumed_cfg['checkpoint']['enabled'] = False
        config_path = scratch/'resume_config.json'
        config_path.write_text(json.dumps(resumed_cfg))
        resumed = scratch/'resumed'
        subprocess.run([sys.executable, str(Path(__file__).with_name('validate_gpu.py')), 'worker',
                        '--config', str(config_path), '--output', str(resumed)], check=True, timeout=600)
        left = load_file(str(original/'checkpoints/step_00000008/model.safetensors'))
        right = load_file(str(resumed/'checkpoints/step_00000008/model.safetensors'))
        if left.keys() != right.keys() or not all(torch.equal(left[k], right[k]) for k in left):
            raise AssertionError('Hub-restored final tensors differ')
        a = [json.loads(line) for line in (original/'metrics.jsonl').read_text().splitlines()][4:]
        b = [json.loads(line) for line in (resumed/'metrics.jsonl').read_text().splitlines()]
        if len(a) != len(b) or not all(all(x[k] == y[k] for k in ('total','lr','amp_scale')) for x,y in zip(a,b)):
            raise AssertionError('Hub-restored loss/schedule differs')
        report.update(all_passed=True, private_repo_required=True, sha256_verified=True,
                      fresh_process_resume_bitwise_equal=True, model_tensor_count=len(left),
                      loss_and_lr_equal=True, training_steps=8, resume_step=4,
                      tensor_files_collected_to_client=False)
    except Exception as exc:
        report['error_type'] = type(exc).__name__
        raise
    finally:
        (output/'status.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
