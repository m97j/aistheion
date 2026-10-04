"""Isolated CUDA capacity/throughput probes; not scaling-law or research results.

Each requested scale runs in a fresh sequential subprocess. No automatic batch,
context, objective, or model shrink occurs after a failed/OOM attempt. Tensor
spools remain separate from the metadata-only directory intended for collection.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from aistheion.data import load_manifest, load_episode, file_sha256
from aistheion.models import ModelConfig, AistheionModel, unique_parameters
from aistheion.remote.metadata import validate_metadata
from aistheion.training.checkpoints import public_config
from aistheion.training.engine import code_fingerprint
from aistheion.training.run import run_experiment


ROOT = Path(__file__).resolve().parents[1]
SCALES = {"small": "configs/model/predictive_small.yaml",
          "medium": "configs/mechanism_medium.json",
          "confirmation": "configs/mechanism_confirmation_candidate.json",
          "large_capacity": "configs/mechanism_large_capacity_candidate.json"}


def require_cuda(precision):
    if precision not in {"fp32", "bf16"}:
        raise ValueError("precision must be fp32/bf16")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; a CPU run cannot provide this profile")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required by the requested profile but unsupported")


def configuration(manifest, scale, *, precision="bf16", microbatch=4, context=16,
                  accumulation=1, steps=12, warmup=3):
    if scale not in SCALES:
        raise ValueError("unknown scale")
    for name, value in (("microbatch", microbatch), ("context", context),
                        ("accumulation", accumulation), ("steps", steps)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if microbatch < 2 or steps < 4 or type(warmup) is not int or not 0 <= warmup < steps:
        raise ValueError("SIGReg microbatch >= 2, steps >= 4 and 0 <= warmup < steps required")
    if precision not in {"fp32", "bf16"}:
        raise ValueError("precision must be fp32/bf16")
    overrides = ["objective=latent_sigreg", "stage=latent_pretrain"]
    if scale == "small":
        overrides.append("model=predictive_small")
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = OmegaConf.to_container(compose(config_name="train", overrides=overrides), resolve=True)
    if scale != "small":
        # Preserve the older architecture's ModelConfig defaults, including its
        # flatten pooling. These three presets are not a matched scaling family.
        raw = json.loads((ROOT / SCALES[scale]).read_text(encoding="utf-8"))
        raw.update(latent_dim=192, latent_hidden_dim=768, target_mode="online",
                   max_parameters=1_000_000_000)
        cfg["model"] = asdict(ModelConfig(**raw))
    cfg.update(device="cuda", precision=precision, threads=2, seed=0,
               run_name=f"capacity-probe-{scale}", resume=None, weights_from=None)
    cfg["data"].update(manifest=str(manifest), context_length=context, stride=context,
                        normalize=False)
    cfg["train"].update(steps=steps, batch_size=microbatch, accumulation_steps=accumulation,
                         eval_every=steps, checkpoint_every=steps, eval_batches=2,
                         profile_warmup=warmup)
    cfg["scheduler"]["warmup_steps"] = min(2, steps - 1)
    cfg["checkpoint"]["enabled"] = False
    cfg["tracking"].update(mode="disabled", resume=False)
    model_config = ModelConfig(**cfg["model"])
    # Meta construction counts the entire system without allocating its weights
    # on CPU/GPU. The real constructor enforces the same <=1B cap in the worker.
    with torch.device("meta"):
        count = unique_parameters(AistheionModel(model_config))
    settings = {"scale": scale, "preset": SCALES[scale],
                "preset_sha256": file_sha256(ROOT / SCALES[scale]),
                "model": asdict(model_config), "unique_total_parameters": count,
                "objective": cfg["objective"], "stage": cfg["stage"],
                "precision": precision, "microbatch": microbatch, "context": context,
                "stride": context, "accumulation": accumulation, "steps": steps,
                "warmup_steps_excluded": warmup, "normalize": False,
                "optimizer": cfg["optimizer"], "scheduler": cfg["scheduler"],
                "checkpoint_policy": "final-only", "eval_batches_at_final": 2,
                "architecture_matched_across_scales": False,
                "scientific_budget_frozen": False, "scope": "capacity-and-throughput-feasibility"}
    return cfg, public_config(settings)


def manifest_preflight(manifest_path, *, context, microbatch):
    """Read-only preflight; existing WindowDataset performs the full audit again."""
    path = Path(manifest_path).resolve()
    manifest = load_manifest(path)
    counts = {split: sum(max(0, 1 + (row["length"] - context) // context)
                         for row in manifest["episodes"] if row["split"] == split)
              for split in ("train", "dev")}
    if counts["train"] < microbatch or counts["dev"] < 2:
        raise ValueError("insufficient complete train/developer windows for the requested profile")
    record = next(row for row in manifest["episodes"]
                  if row["split"] == "train" and row["length"] >= context)
    episode_path = path.parent / record["path"]
    if file_sha256(episode_path) != record["sha256"]:
        raise ValueError("preflight episode SHA256 mismatch")
    first = load_episode(episode_path, record["length"])
    if first["rgb"].shape[1:] != (3, 96, 96):
        raise ValueError("scale profiling requires preaudited RGB96 input")
    if first["proprio"].shape[-1] != 2 or first["actions"].shape[-1] != 2:
        raise ValueError("the current presets require proprio_dim=action_dim=2")
    return {"manifest_sha256": manifest["manifest_sha256"],
            "manifest_file_sha256": file_sha256(path), "evidence_tier": manifest["evidence_tier"],
            "dataset_id": manifest["dataset_id"], "train_windows": counts["train"],
            "developer_windows": counts["dev"], "rgb_shape": [3, 96, 96],
            "full_audit_performed_by_training_dataset": True}


def write_metadata(path, value):
    payload = json.dumps(value, indent=2, allow_nan=False).encode("utf-8")
    validate_metadata(payload, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    with temporary.open("xb") as handle:
        handle.write(payload)
    os.replace(temporary, path)


def worker(config_path, scratch, output):
    payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    cfg, settings, expected_data = payload["config"], payload["settings"], payload["data"]
    require_cuda(cfg["precision"])
    if cfg["device"] != "cuda" or cfg["checkpoint"]["enabled"] or cfg["tracking"]["mode"] != "disabled" or cfg.get("resume") or cfg.get("weights_from"):
        raise ValueError("profile worker requires scratch CUDA training with remote sync/tracking disabled")
    steps = cfg["train"]["steps"]
    if cfg["train"]["eval_every"] != steps or cfg["train"]["checkpoint_every"] != steps:
        raise ValueError("profile worker permits only final evaluation/checkpoint promotion")
    current_data = manifest_preflight(cfg["data"]["manifest"], context=cfg["data"]["context_length"],
                                      microbatch=cfg["train"]["batch_size"])
    if current_data != expected_data:
        raise ValueError("input manifest changed between orchestration and worker preflight")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    scratch, output = Path(scratch), Path(output)
    report = {"status": "running", "passed": False, "settings": settings, "data": current_data,
              "source_sha256": code_fingerprint(),
              "script_sha256": file_sha256(__file__), "worker_pid": os.getpid(),
              "fresh_process": True, "research_conclusion": None, "scientific_budget_frozen": False}
    write_metadata(output / "status.json", report)
    started = time.perf_counter()
    try:
        run, profile = run_experiment(cfg, scratch)
        snapshots = list((run / "checkpoints").glob("step_*"))
        if len(snapshots) != 1 or snapshots[0].name != f"step_{steps:08d}":
            raise AssertionError("profile did not produce exactly one final snapshot")
        write_metadata(output / "profile.json", profile)
        metrics = (run / "metrics.jsonl").read_bytes()
        validate_metadata(metrics, "metrics.jsonl")
        with (output / "metrics.jsonl").open("xb") as handle:
            handle.write(metrics)
        report.update(status="complete", passed=True,
                      measured_steps=profile["measured_steps"],
                      final_checkpoint_bytes=sum(path.stat().st_size for path in snapshots[0].iterdir() if path.is_file()),
                      final_checkpoint_count=1, tensor_files_collected_to_client=False)
    except Exception as exc:
        oom = isinstance(exc, (torch.cuda.OutOfMemoryError, MemoryError))
        report.update(status="failed", failure_kind="oom" if oom else "exception",
                      error_type=type(exc).__name__, automatic_shrink_attempted=False,
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        # Small scalar stderr only: no tensor/config dump or giant traceback.
        print(json.dumps({"status": "failed", "scale": settings["scale"],
                          "failure_kind": report["failure_kind"], "error_type": type(exc).__name__}),
              file=sys.stderr, flush=True)
        return 2
    finally:
        report["attempt_wall_seconds"] = time.perf_counter() - started
        write_metadata(output / "status.json", report)
    return 0


def run_suite(manifest, scratch, output, *, scales=("small", "medium", "confirmation"),
              precision="bf16", microbatch=4, context=16, accumulation=1,
              steps=12, warmup=3, timeout_seconds=900):
    scales = tuple(scales)
    if not scales or len(set(scales)) != len(scales) or not set(scales) <= set(SCALES):
        raise ValueError("scales must be distinct names from: " + ','.join(SCALES))
    if type(timeout_seconds) is not int or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be a positive integer")
    require_cuda(precision)
    scratch, output, manifest = Path(scratch).resolve(), Path(output).resolve(), Path(manifest).resolve()
    if scratch == output or scratch in output.parents or output in scratch.parents:
        raise ValueError("metadata output and tensor scratch must be separate non-nested directories")
    if scratch.exists() or output.exists():
        raise FileExistsError("profiling requires new scratch and metadata directories")
    jobs = [(scale, *configuration(manifest, scale, precision=precision, microbatch=microbatch,
                                   context=context, accumulation=accumulation, steps=steps, warmup=warmup))
            for scale in scales]
    data = manifest_preflight(manifest, context=context, microbatch=microbatch)
    scratch.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "status": "running", "all_passed": False,
              "utc": datetime.now(timezone.utc).isoformat(), "data": data,
              "architecture_matched_across_scales": False,
              "scope": "capacity-and-throughput-feasibility", "research_conclusion": None,
              "scientific_budget_frozen": False, "automatic_shrink_attempted": False,
              "requested_scales": list(scales), "attempts": []}
    for scale, cfg, settings in jobs:
        destination = output / scale
        destination.mkdir(exist_ok=False)
        job = scratch / f"{scale}_config.json"
        with job.open("x", encoding="utf-8") as handle:
            json.dump({"config": cfg, "settings": settings, "data": data}, handle, indent=2)
        command = [sys.executable, str(Path(__file__).resolve()), "worker", "--config", str(job),
                   "--scratch", str(scratch / scale), "--output", str(destination)]
        status = {"status": "starting", "passed": False, "settings": settings,
                  "automatic_shrink_attempted": False}
        write_metadata(destination / "status.json", status)
        started = time.perf_counter()
        try:
            with (destination / "stdout.log").open("xb") as stdout, (destination / "stderr.log").open("xb") as stderr:
                result = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=timeout_seconds)
            status = json.loads((destination / "status.json").read_text(encoding="utf-8"))
            status["process_exit_code"] = result.returncode
            if result.returncode != 0:
                status.update(status="failed", passed=False)
                status.setdefault("failure_kind", "process_killed" if result.returncode < 0 or result.returncode == 137 else "worker_failed")
        except subprocess.TimeoutExpired:
            status = json.loads((destination / "status.json").read_text(encoding="utf-8"))
            status.update(status="failed", passed=False, failure_kind="timeout", timeout_seconds=timeout_seconds)
        status["process_wall_seconds"] = time.perf_counter() - started
        write_metadata(destination / "status.json", status)
        report["attempts"].append(status)
        write_metadata(output / "status.json", report)
        print(json.dumps({"scale": scale, "status": status["status"],
                          "failure_kind": status.get("failure_kind"),
                          "parameters": settings["unique_total_parameters"]}), flush=True)
    report.update(status="complete", all_passed=all(attempt["passed"] for attempt in report["attempts"]))
    write_metadata(output / "status.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("suite", "worker"), default="suite")
    parser.add_argument("--manifest")
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scales", default="small,medium,confirmation")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--context", type=int, default=16)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=int, default=900)
    parser.add_argument("--config")
    args = parser.parse_args()
    if args.mode == "worker":
        if not args.config:
            parser.error("worker requires --config")
        return worker(args.config, args.scratch, args.output)
    if not args.manifest:
        parser.error("suite requires --manifest")
    report = run_suite(args.manifest, args.scratch, args.output, scales=args.scales.split(","),
        precision=args.precision, microbatch=args.microbatch, context=args.context,
        accumulation=args.accumulation, steps=args.steps, warmup=args.warmup,
        timeout_seconds=args.timeout_seconds)
    return 0 if report["all_passed"] else 2


if __name__ == "__main__":
    try:
        exit_code = main()
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr, flush=True)
        exit_code = 2
    raise SystemExit(exit_code)
