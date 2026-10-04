"""Bounded execution of the pinned LeWM Lightning training entry point.

The original source is copied without modification into a new remote scratch
directory. Runtime instrumentation preserves the complete dataset and 100-epoch
scheduler horizon, then stops after a bounded number of optimizer updates.
No downloads, uploads, GPU allocation or local/remote synchronization are done.
Tensor outputs belong on the remote scratch disk, never in metadata collection.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lewm_fidelity as fidelity
from validate_lewm_model_gpu import Report, acquisition_identity, gradient_summary

PACKAGE_HASHES = {
    "stable_pretraining/module.py": "73c2cdc653aeeef2976b91c9e4aeb0f5f2ffc17fdfa477e4ee5b496bb8627a41",
    "stable_pretraining/manager.py": "07296acbc9d1c1f0c9038a53cea1e8f3c6b7e85ab8aad73bd5057b65572c928e",
    "stable_pretraining/optim/lr_scheduler.py": "e0be3763e196f34702714066a05fca739d11bf3f1d1938761356aa98676c15ea",
    "stable_pretraining/utils/lightning_patch.py": "0eac2fcdca31bd94b70dd8cd1cb80fb69900ca2b5fbdea4b461807882297d2c7",
    "stable_pretraining/data/utils.py": "3742c627d2dc370c46ed3cb54c001b4d934b159862306489aa2a6cd6cf3c55da",
    "stable_worldmodel/data/dataset.py": "8eea182267730a9bad95eb6412db58f66eb859ffc2e39e67aef078bc858ccf6f",
}


def validate_arguments(args):
    if not 1 <= args.stop_after <= 128:
        raise ValueError("stop-after must be an absolute optimizer step in [1,128]")
    if not 2 <= args.batch_size <= 128:
        raise ValueError("batch-size must be in [2,128]; no automatic reduction")
    if not 0 <= args.num_workers <= 6:
        raise ValueError("num-workers must be in [0,6]")
    if not 1 <= args.max_seconds <= 3600:
        raise ValueError("max-seconds must be in [1,3600]")
    if args.scratch.exists() or args.scratch.is_symlink():
        raise ValueError("scratch must be a new directory")
    if args.metadata.exists() or args.metadata.is_symlink():
        raise ValueError("metadata must be a new file")
    if args.metadata.resolve().is_relative_to(args.scratch.resolve()):
        raise ValueError("metadata must be separate from the tensor scratch directory")
    if args.resume is not None and (args.resume.is_symlink() or not args.resume.is_file()):
        raise ValueError("resume must be an existing trusted Lightning checkpoint")


def copy_verified_source(source: Path, target: Path):
    """Copy only the twelve pinned public files, never arbitrary source contents."""
    audit = fidelity.audit_source(source, "hdf5")
    if not audit["verified_recipe_files"]:
        raise ValueError("all twelve pinned source assets are required")
    target.mkdir(parents=True, exist_ok=False)
    for name, expected in fidelity.SOURCE_HASHES["hdf5"].items():
        src = source / name
        if src.is_symlink() or not src.resolve().is_relative_to(source.resolve()):
            raise ValueError("source symlink or path escape")
        dst = target / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if fidelity.sha256_file(dst) != expected:
            raise ValueError("copied source identity mismatch")
    return audit


def verify_installed_packages():
    evidence = {}
    for name, expected in (("stable-pretraining", "0.1.6"), ("stable-worldmodel", "0.0.6")):
        dist = importlib.metadata.distribution(name)
        if dist.version != expected:
            raise ValueError(f"requires {name}=={expected}")
        package = name.replace("-", "_")
        records = {}
        for relative, expected_sha in PACKAGE_HASHES.items():
            if not relative.startswith(package + "/"):
                continue
            path = Path(dist.locate_file(relative))
            actual = fidelity.sha256_file(path)
            if actual != expected_sha:
                raise ValueError("installed package source identity mismatch: " + relative)
            records[relative] = actual
        evidence[name] = {"version": dist.version, "verified_source_sha256": records}
    return evidence


def scheduler_record(trainer):
    records = []
    for config in trainer.lr_scheduler_configs:
        scheduler = config.scheduler
        records.append({"class": type(scheduler).__name__, "configured_interval": config.interval,
                        "actual_step_path": "SPT manual training_step steps each optimizer update",
                        "last_epoch": int(scheduler.last_epoch),
                        "warmup_steps": getattr(scheduler, "warmup_steps", None),
                        "max_steps": getattr(scheduler, "max_steps", None),
                        "learning_rates": [float(value) for value in scheduler.get_last_lr()]})
    return records


def bounded_stop_reason(step, target, elapsed, maximum):
    if elapsed > maximum:
        return "wall_clock_bound"
    if step >= target:
        return "requested_optimizer_step"
    return None


def update_timing(previous_end, batch_ready, compute_end, metadata_end):
    """Partition one observed update interval without attributing pure I/O time."""
    points = (previous_end, batch_ready, compute_end, metadata_end)
    if not all(math.isfinite(value) for value in points) or any(
            right < left for left, right in zip(points, points[1:])):
        raise ValueError("update timing requires finite monotonic boundaries")
    return {"interbatch_wait_transfer_and_trainer_seconds": batch_ready - previous_end,
            "compute_and_instrumentation_seconds": compute_end - batch_ready,
            "batch_end_metadata_seconds": metadata_end - compute_end,
            "end_to_end_training_interval_seconds": metadata_end - previous_end}


def make_probe_callback(pl, torch, args, report):
    """Instrument the real Lightning lifecycle without replacing training_step."""
    class ProbeCallback(pl.Callback):
        def __init__(self):
            self.started = time.perf_counter()
            self.step_started = None
            self.latest_gradients = None
            self.trainer = None
            self.previous_batch_end = None
            self.validation_started = None

        def on_fit_start(self, trainer, pl_module):
            self.trainer = trainer
            report.data["model"] = {"unique_parameters": sum(p.numel() for p in pl_module.model.parameters()),
                                    "pretrained_weights_loaded": False}
            report.data["original_config_after_data_setup"] = report.config_to_dict()
            report.emit("upstream_fit_started")

        def on_train_start(self, trainer, pl_module):
            current = int(trainer.global_step)
            if current >= args.stop_after:
                raise ValueError("resume step must be below the requested absolute stop step")
            report.data["start_global_step"] = current
            report.data["scheduler_at_train_start"] = scheduler_record(trainer)
            full_steps = int(trainer.estimated_stepping_batches)
            report.data["full_schedule"] = {"max_epochs": trainer.max_epochs,
                                             "trainer_max_steps": trainer.max_steps,
                                             "estimated_stepping_batches": full_steps,
                                             "train_batches_per_epoch": int(trainer.num_training_batches)}
            if trainer.max_epochs != 100 or trainer.max_steps != -1:
                raise ValueError("bounded execution must retain the full 100-epoch horizon")
            for scheduler in report.data["scheduler_at_train_start"]:
                if scheduler["max_steps"] != full_steps:
                    raise ValueError("scheduler horizon differs from the full training estimate")
            report.emit("upstream_training_started", restored_global_step=current,
                        full_schedule_updates=full_steps)
            self.previous_batch_end = time.perf_counter()
            report.data["startup_before_training_seconds"] = self.previous_batch_end - self.started
            report.data["startup_excluding_recorded_validation_seconds"] = (
                report.data["startup_before_training_seconds"]
                - sum(item["seconds"] for item in report.data.get("validation_timings", [])))
            report.data["timing_definition"] = {
                "interbatch": "After the previous probe callback finishes through next batch-ready CUDA synchronization; includes loader wait, transfer and trainer/callback overhead, not pure disk I/O.",
                "compute": "Batch ready through batch-end CUDA synchronization; includes original forward/backward/update and gradient instrumentation.",
                "metadata": "Scalar extraction, record construction and probe JSON/console emission after batch-end synchronization.",
                "end_to_end": "Sum of those three intervals; startup and validation are recorded separately.",
                "first_batch": "First recorded update of this invocation; exclude it from steady-state means.",
            }

        def on_validation_start(self, trainer, pl_module):
            torch.cuda.synchronize()
            self.validation_started = time.perf_counter()
            self.validation_is_sanity = bool(trainer.sanity_checking)

        def on_validation_end(self, trainer, pl_module):
            torch.cuda.synchronize()
            if self.validation_started is not None:
                report.data.setdefault("validation_timings", []).append({
                    "sanity_check": self.validation_is_sanity,
                    "global_step": int(trainer.global_step),
                    "seconds": time.perf_counter() - self.validation_started})
                self.validation_started = None
            if self.previous_batch_end is not None:
                self.previous_batch_end = time.perf_counter()

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if time.perf_counter() - self.started > args.max_seconds:
                raise TimeoutError("bounded upstream run exceeded its wall-clock allowance")
            torch.cuda.synchronize()
            self.step_started = time.perf_counter()
            self.batch_interval_started = self.previous_batch_end
            if self.batch_interval_started is None:
                raise RuntimeError("missing training timing boundary")
            self.lr_before = [float(group["lr"]) for optimizer in trainer.optimizers
                              for group in optimizer.param_groups]
            self.shapes = {key: list(value.shape) for key, value in batch.items()
                           if key in {"pixels", "action", "state", "proprio"} and torch.is_tensor(value)}

        def on_before_optimizer_step(self, trainer, pl_module, optimizer):
            finite, components = gradient_summary(pl_module.model)
            if not finite:
                raise FloatingPointError("nonfinite upstream gradient")
            self.latest_gradients = components

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            torch.cuda.synchronize()
            compute_end = time.perf_counter()
            scalar = {key: float(value.detach()) for key, value in outputs.items()
                      if key.endswith("loss") and torch.is_tensor(value) and value.numel() == 1}
            if "loss" not in scalar or not all(math.isfinite(value) for value in scalar.values()):
                raise FloatingPointError("nonfinite or missing upstream loss")
            record = {"global_step": int(trainer.global_step), "epoch": int(trainer.current_epoch),
                      "batch_index": int(batch_idx), **scalar,
                      "lr_before": self.lr_before,
                      "scheduler": scheduler_record(trainer), "batch_shapes": self.shapes,
                      "gradient_components": self.latest_gradients,
                      **update_timing(self.batch_interval_started, self.step_started, compute_end, compute_end),
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
            report.data["steps"].append(record)
            reason = bounded_stop_reason(trainer.global_step, args.stop_after,
                                         time.perf_counter() - self.started, args.max_seconds)
            if reason:
                trainer.should_stop = True
                report.data["stop_reason"] = reason
            report.emit("upstream_update_completed", step=record["global_step"], loss=scalar["loss"])
            metadata_end = time.perf_counter()
            record.update(update_timing(self.batch_interval_started, self.step_started, compute_end, metadata_end))
            self.previous_batch_end = metadata_end
            # The next report flush (or final export) persists the completed
            # emission duration; measuring a flush cannot include its own end.

        def on_train_end(self, trainer, pl_module):
            from safetensors.torch import save_file
            checkpoint = args.scratch / "lightning_resume.ckpt"
            weights = args.scratch / "model.safetensors"
            export_started = time.perf_counter()
            trainer.save_checkpoint(str(checkpoint), weights_only=False)
            native_saved = time.perf_counter()
            state = {key: value.detach().cpu().contiguous().clone()
                     for key, value in pl_module.model.state_dict().items()}
            save_file(state, str(weights), metadata={"source_revision": fidelity.PINS["hdf5"],
                      "evidence_scope": "bounded original Lightning trainer execution"})
            weights_saved = time.perf_counter()
            report.data["tensor_files_written"] = True
            report.data["exports"] = {
                "lightning_resume": {"filename": checkpoint.name, "bytes": checkpoint.stat().st_size,
                                     "sha256": fidelity.sha256_file(checkpoint)},
                "model_safetensors": {"filename": weights.name, "bytes": weights.stat().st_size,
                                      "sha256": fidelity.sha256_file(weights)},
                "pc_tensor_sync_performed": False,
            }
            report.data["checkpoint_export_timing"] = {
                "native_lightning_checkpoint_seconds": native_saved - export_started,
                "model_cpu_copy_and_safetensors_seconds": weights_saved - native_saved,
                "export_hash_and_receipt_seconds": time.perf_counter() - weights_saved,
                "original_object_callback_separately_timed": False,
            }
            report.data["end_global_step"] = int(trainer.global_step)
            report.data["scheduler_at_end"] = scheduler_record(trainer)
            report.data["optimizer_state_counts"] = [len(optimizer.state) for optimizer in trainer.optimizers]
            report.data["total_wall_seconds"] = time.perf_counter() - self.started
            report.emit("upstream_checkpoints_exported", step=int(trainer.global_step))

    return ProbeCallback()


def run(args, report):
    import torch
    import hdf5plugin  # noqa: F401 - register source HDF5 pixel filter
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("a CUDA GPU with BF16 support is required")
    report.data["packages"] = verify_installed_packages()
    report.data["dataset"] = acquisition_identity(args.acquisition_report, args.hdf5)
    clone = args.scratch / "upstream_source"
    report.data["source"] = copy_verified_source(args.source_dir, clone)
    report.data["environment"] = {name: importlib.metadata.version(name) for name in
        ("torch", "torchvision", "lightning", "pytorch-lightning", "torchmetrics", "transformers",
         "numpy", "h5py", "hdf5plugin", "datasets", "pyarrow", "safetensors")}
    report.data["environment"].update(python=sys.version, cuda=torch.version.cuda,
                                      gpu=torch.cuda.get_device_name(), script_sha256=fidelity.sha256_file(Path(__file__)))
    report.data["operational_differences"] = [
        "Pinned train.py, model/objective/normalizers and package sources are imported unchanged from a verified copy.",
        "Runtime Trainer subclass adds telemetry, bounded stop callback, explicit remote checkpoint export and one validation batch.",
        "Full dataset, original clip split, normalization and 100-epoch scheduler horizon retained; no fast_dev_run or max_steps truncation.",
        "Seed3072 is set before model construction and explicitly passed to Manager; original run omits Manager seed.",
        "Loader worker count and batch size are explicit; num_workers=0 disables persistent workers/prefetch for an instrumented path.",
        "Logger disabled; BF16 alias normalized to bf16-mixed; one CUDA device; default root path is new remote scratch.",
        "Fresh-process Lightning resume restores optimizer/scheduler/loop state but does not establish exact sampler/RNG replay.",
        "Original object-pickle callback is retained; its actual output is checked separately from the explicit safe model export.",
        "Whole-column statistics and overlapping clip split are upstream fidelity properties, not clean held-out generalization evidence.",
    ]
    report.data["resume"] = {"requested": args.resume is not None,
        "checkpoint_sha256": fidelity.sha256_file(args.resume) if args.resume else None,
        "exact_data_order_recovery_claimed": False, "bitwise_resume_claimed": False}
    import lightning as pl
    import stable_pretraining as spt
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    with initialize_config_dir(version_base=None, config_dir=str((clone / "config/train").resolve())):
        cfg = compose(config_name="lewm", overrides=["subdir=upstream_fit", "wandb.enabled=false"])
    with open_dict(cfg):
        cfg.data.dataset.cache_dir = str(args.hdf5.resolve().parent)
        cfg.data.dataset.name = args.hdf5.stem
        cfg.num_workers = args.num_workers
        cfg.loader.batch_size = args.batch_size
        if args.num_workers == 0:
            cfg.loader.persistent_workers = False
            cfg.loader.prefetch_factor = None
        cfg.trainer.devices = 1
        cfg.trainer.precision = "bf16-mixed"
    report.config_to_dict = lambda: OmegaConf.to_container(cfg, resolve=True)
    report.data["run"] = {"absolute_stop_step": args.stop_after, "batch_size": args.batch_size,
                           "num_workers": args.num_workers, "max_seconds": args.max_seconds}
    os.environ["STABLEWM_HOME"] = str(args.scratch.resolve())
    os.environ["WANDB_MODE"] = "disabled"
    pl.seed_everything(int(cfg.seed), workers=True)
    torch.cuda.reset_peak_memory_stats()
    original_trainer, original_manager = pl.Trainer, spt.Manager
    callback = make_probe_callback(pl, torch, args, report)

    class InstrumentedTrainer(original_trainer):
        def __init__(self, *positional, **keywords):
            keywords["callbacks"] = [*keywords.get("callbacks", []), callback]
            keywords.update(logger=False, enable_progress_bar=False, default_root_dir=str(args.scratch),
                            limit_val_batches=1, max_steps=-1)
            super().__init__(*positional, **keywords)

    class InstrumentedManager(original_manager):
        def __init__(self, *positional, **keywords):
            keywords["seed"] = int(cfg.seed)
            if args.resume:
                keywords["ckpt_path"] = args.resume.resolve()
            super().__init__(*positional, **keywords)

    pl.Trainer, spt.Manager = InstrumentedTrainer, InstrumentedManager
    previous_path = list(sys.path)
    names = ["train", "utils", "jepa", "module"]
    previous_modules = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, str(clone.resolve()))
    try:
        spec = importlib.util.spec_from_file_location("train", clone / "train.py")
        upstream = importlib.util.module_from_spec(spec)
        sys.modules["train"] = upstream
        spec.loader.exec_module(upstream)
        report.emit("upstream_entry_point_ready")
        upstream.run.__wrapped__(cfg)
        if report.data.get("end_global_step") != args.stop_after:
            raise RuntimeError("upstream trainer did not reach its requested bounded stop")
        objects = sorted((args.scratch / "upstream_fit").glob("*_object.ckpt"))
        report.data["original_object_callback"] = {"files": [], "local_closure_failure_assumed": False}
        for path in objects:
            record = {"filename": path.name, "bytes": path.stat().st_size,
                      "sha256": fidelity.sha256_file(path)}
            try:
                # This is the object written by our own verified source in this process.
                restored = torch.load(path, weights_only=False, map_location="cpu")
                actual = callback.trainer.lightning_module.model.state_dict()
                saved = restored.state_dict()
                record["own_object_roundtrip_equal"] = (actual.keys() == saved.keys() and all(
                    torch.equal(actual[key].detach().cpu(), saved[key]) for key in actual))
                del restored, saved
            except Exception as exc:
                record.update(own_object_roundtrip_equal=False, error_type=type(exc).__name__)
            report.data["original_object_callback"]["files"].append(record)
        report.emit("upstream_bounded_training_complete", completed_updates=len(report.data["steps"]),
                    global_step=report.data["end_global_step"])
    finally:
        pl.Trainer, spt.Manager = original_trainer, original_manager
        sys.path[:] = previous_path
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous_modules)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--acquisition-report", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True, help="new remote-only tensor directory")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--stop-after", type=int, default=48, help="absolute optimizer step, at most128")
    parser.add_argument("--resume", type=Path, help="trusted checkpoint created by an earlier execution")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-seconds", type=int, default=1200, help="cooperative callback bound; use an outer process timeout too")
    args = parser.parse_args(argv)
    try:
        validate_arguments(args)
    except ValueError as exc:
        parser.error(str(exc))
    report = Report(args.metadata)
    report.data.update(exact_upstream_reproduction=False, scientific_reproduction_complete=False,
                       published_control_score_reproduced=False)
    try:
        run(args, report)
    except Exception as exc:
        report.emit("upstream_bounded_training_failed", error_type=type(exc).__name__, error=str(exc))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
