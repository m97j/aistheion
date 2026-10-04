"""Bounded, recoverable training of the pinned author LeWM model/objective.

Runs only when explicitly invoked. No package installation or data download.
Tensor snapshots stay in the specified execution-host spool; Hub sync is opt-in.
This instrumented adapter is not an unmodified Lightning reproduction.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py
import numpy as np
import torch

from aistheion.baselines import lewm_training as training
from aistheion.training.checkpoints import HubSyncConfig, sync_snapshot


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def runtime_identity(device):
    packages = {}
    for name in ("torch", "torchvision", "transformers", "einops", "numpy", "h5py", "hdf5plugin", "safetensors"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"packages": packages, "python": sys.version.split()[0], "device": device,
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "torch_cpu_threads": torch.get_num_threads()}


def run(args, report):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; no silent CPU fallback")
    if args.device == "cpu" and not args.allow_cpu:
        raise ValueError("CPU author training needs explicit --allow-cpu")
    try:
        import hdf5plugin  # noqa: F401 - source HDF5 pixel filter registration
    except ImportError:
        pass
    torch.set_num_threads(args.cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    probe = training.source_adapter()
    source = probe.fidelity.audit_source(args.source_dir, "hdf5")
    if not source["verified_recipe_files"]:
        raise ValueError("all pinned source/config assets are required")
    dataset = probe.acquisition_identity(args.acquisition_report, args.hdf5)
    report.update(source=source, dataset=dataset, runtime=runtime_identity(args.device))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    with h5py.File(args.hdf5, "r", swmr=True, rdcc_nbytes=256 << 20) as hdf:
        mean, std, normalizer = probe.action_statistics(hdf)
        lengths = np.asarray(hdf["ep_len"][:])
        counts = np.maximum(lengths - 20 + 1, 0)
        cumulative = counts.cumsum()
        sampler = training.ClipSampler(int(cumulative[-1]), args.batch_size, args.seed, .9)
        schedule_steps = args.schedule_steps or sampler.batches_per_epoch * 100
        if schedule_steps < args.total_updates:
            raise ValueError("schedule horizon must cover the full requested diagnostic update count")
        warmup_steps = max(1, int(.01 * schedule_steps))
        normalizer["action_semantics"] = "raw relative XY action; normalize before stacking 5 consecutive actions"
        model, regularizer, author_forward = probe.build_author_model(args.source_dir)
        contract = {
            "schema_version": 1, "adapter": "lewm-instrumented-v1", "source_commit": source["commit"],
            "source_recipe_sha256": {item["path"]: item["sha256"] for item in source["files"]},
            "adapter_sha256": training.sha256(Path(training.__file__)),
            "entrypoint_sha256": training.sha256(Path(__file__)),
            "constructor_sha256": training.sha256(Path(probe.__file__)),
            "dataset": {key: dataset[key] for key in ("repo_id", "revision", "archive_sha256",
                         "hdf5_sha256_from_acquisition", "hdf5_bytes")},
            "factory": probe.FACTORY_PROVENANCE, "normalization": {"action": normalizer},
            "sampler": sampler.identity(), "runtime": report["runtime"],
            "training": {"seed": args.seed, "precision": args.precision, "batch_size": args.batch_size,
                         "gradient_clip_norm": 1., "base_lr": 5e-5, "weight_decay": 1e-3,
                         "optimizer_foreach": False, "schedule_steps": schedule_steps,
                         "warmup_steps": warmup_steps, "original_max_epochs": 100,
                         "schedule_identity": "explicit_horizon_adaptation" if args.schedule_steps else "100_source_epochs",
                         "scheduler_step_unit": "successful optimizer update", "initial_lr": 0.,
                         "diagnostic_total_updates": args.total_updates,
                         "evaluation_batches": args.eval_batches, "evaluation_every": args.eval_every,
                         "evaluation_seed": args.seed + 1, "workers": 0, "accumulation": 1},
            "model": {"unique_parameters": sum(p.numel() for p in model.parameters()),
                      "image_size": 224, "patch_size": 14, "latent_width": 192,
                      "history": 3, "frame_skip": 5, "window_steps": 4,
                      "pretrained_weights_loaded": False},
        }
        engine = training.TrainingAdapter(model, regularizer, author_forward, sampler, contract, args.device)
        if args.resume:
            engine.resume(args.resume)
            if engine.step_count >= args.stop_after:
                raise ValueError("resume step must precede the requested stop")
        report.update(contract=contract, status="ready", resumed_from_step=engine.step_count,
                      source_trainer_executed=False, scientific_reproduction_complete=False,
                      operational_differences=[
                          "Direct PyTorch adapter; original Lightning Manager/callbacks are not executed.",
                          "Explicit model/global seed replaces upstream Manager's unseeded late initialization.",
                          "Single-worker synchronous loader; no worker prefetch or worker RNG state.",
                          "AdamW foreach=False fixes implementation order; original runtime default can choose foreach.",
                          "Deterministic CUDA kernels and TF32 disabled are explicit runtime choices.",
                          "Full-column statistics and clip split retained; validation is not episode-held-out.",
                          "Dev evaluation uses a fixed bounded prefix and isolated projection RNG, not full upstream validation.",
                          "Regularizer and model buffers export to safetensors; optimizer/scheduler/sampler/RNG to safe trainer state.",
                          "Bounded diagnostic updates are not 100 source epochs or convergence evidence.",
                      ])
        write_json(args.output_dir / "metadata.json", report)
        print(json.dumps({"status": "ready", "parameters": contract["model"]["unique_parameters"],
                          "schedule_steps": schedule_steps, "warmup_steps": warmup_steps}), flush=True)

        def load_batch(indices):
            samples = []
            for index in indices:
                episode = int(np.searchsorted(cumulative, index, side="right"))
                start = index - (int(cumulative[episode - 1]) if episode else 0)
                sample, _ = probe.read_window(hdf, episode, start, mean, std)
                sample["pixels"] = probe.preprocess_pixels(sample["pixels"])
                samples.append(sample)
            return {key: torch.stack([sample[key] for sample in samples]) for key in ("pixels", "action")}

        dev_count = min(len(sampler.dev_indices), args.eval_batches * args.batch_size)
        dev_ids = sampler.dev_indices[:dev_count].tolist()

        def evaluate():
            batches = (load_batch(dev_ids[i:i + args.batch_size]) for i in range(0, dev_count, args.batch_size))
            started = time.perf_counter()
            result = engine.evaluate(batches, args.seed + 1)
            result.update(step=engine.step_count, seconds=time.perf_counter() - started,
                          split_identity="dependent clip validation; bounded prefix only")
            report["evaluations"].append(result)

        hub = HubSyncConfig(enabled=args.hub_enabled, repo_id=args.hub_repo,
                            path_prefix=args.hub_prefix, private_required=True, create_repo=False)

        def checkpoint():
            refs = ("latest", "final") if engine.step_count == args.total_updates else ("latest",)
            record = engine.save_and_sync(
                args.output_dir / "checkpoints", lambda snapshot: sync_snapshot(snapshot, hub, refs=refs))
            record.update(step=engine.step_count, snapshot=record["snapshot"].name)
            report["checkpoints"].append(record)
            write_json(args.output_dir / "metadata.json", report)

        evaluate()
        if engine.step_count == 0 and args.save_initial:
            checkpoint()
        begun = time.perf_counter()
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        while engine.step_count < args.stop_after:
            if time.perf_counter() - begun > args.max_seconds:
                raise TimeoutError("bounded training duration exceeded between optimizer updates")
            started = time.perf_counter()
            indices = sampler.next()
            batch = load_batch(indices)
            if args.device == "cuda":
                torch.cuda.synchronize()
            loaded = time.perf_counter()
            result = engine.update(batch)
            if args.device == "cuda":
                torch.cuda.synchronize()
            finished = time.perf_counter()
            result.update(epoch=sampler.epoch, source_clip_indices=indices,
                          data_seconds=loaded - started, compute_seconds=finished - loaded,
                          end_to_end_seconds=finished - started,
                          source_observation_frames=args.batch_size * 4,
                          prediction_pairs=args.batch_size * 3)
            if args.device == "cuda":
                result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved())
            report["updates"].append(result)
            with (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, allow_nan=False) + "\n")
            print(json.dumps({key: result[key] for key in ("step", "loss", "learning_rate", "end_to_end_seconds")}), flush=True)
            if engine.step_count % args.eval_every == 0 or engine.step_count == args.stop_after:
                evaluate()
            if engine.step_count % args.checkpoint_every == 0 or engine.step_count == args.stop_after:
                checkpoint()
        report.update(status="bounded_training_complete", completed_step=engine.step_count,
                      diagnostic_target_reached=engine.step_count == args.total_updates,
                      total_update_wall_seconds=time.perf_counter() - begun,
                      control_evaluation_executed=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--acquisition-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--total-updates", type=int, default=48)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--precision", choices=("float32", "bf16-mixed"), default="bf16-mixed")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--schedule-steps", type=int, help="explicit schedule adaptation; default preserves100 source epochs")
    parser.add_argument("--checkpoint-every", type=int, default=24)
    parser.add_argument("--save-initial", action="store_true")
    parser.add_argument("--eval-every", type=int, default=24)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--max-seconds", type=int, default=1800)
    parser.add_argument("--hub-enabled", action="store_true")
    parser.add_argument("--hub-repo")
    parser.add_argument("--hub-prefix", default="runs/lewm-instrumented")
    args = parser.parse_args(argv)
    args.stop_after = args.total_updates if args.stop_after is None else args.stop_after
    if (not 2 <= args.batch_size <= 128 or not 1 <= args.total_updates <= 10000
            or not 1 <= args.stop_after <= args.total_updates or not 1 <= args.max_seconds <= 7200
            or not 1 <= args.cpu_threads <= 64 or not 1 <= args.eval_batches <= 16
            or args.eval_every < 1 or args.checkpoint_every < 1
            or (args.schedule_steps is not None and args.schedule_steps < 2)):
        parser.error("invalid bounded training configuration")
    if args.hub_enabled and not args.hub_repo:
        parser.error("Hub sync requires an explicit --hub-repo; authentication uses HF_TOKEN")
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error("output directory must be new; resume into a new directory")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "status": "starting", "utc_started": datetime.now(timezone.utc).isoformat(),
              "updates": [], "evaluations": [], "checkpoints": [], "scientific_reproduction_complete": False}
    write_json(args.output_dir / "metadata.json", report)
    try:
        run(args, report)
        code = 0
    except Exception as error:
        report.update(status="failed", failure_type=type(error).__name__)
        if isinstance(error, (ValueError, FloatingPointError, TimeoutError)):
            report["failure_reason"] = str(error)
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}), flush=True)
        code = 2
    report["utc_finished"] = datetime.now(timezone.utc).isoformat()
    write_json(args.output_dir / "metadata.json", report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
