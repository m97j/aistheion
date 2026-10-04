"""Offline developer-split loss of a snapshot, with the trainer's own selection aggregation.

Rebuilds the model from the snapshot's public config, loads the inference tensors after the hash checks, builds the
developer dataset with the snapshot's history contract, and runs the trainer's ``evaluate_developer`` over the first
``--max-batches`` batches of ``--batch-size`` developer items (``--max-batches 0`` reads every developer item). With the
training-time values (8 batches of 8) it reproduces the ``dev/*`` row the trainer logged at that step up to device
numerics; with every item it is the dense developer loss used for checkpoint selection. Never scores the test split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    import torch
    from aistheion.model import ModelConfig, AistheionModel, unique_parameters
    from aistheion.models.objectives import ObjectiveConfig
    from aistheion.training.checkpoints import load_weights
    from aistheion.training.run import evaluate_developer, make_dataset

    torch.set_num_threads(args.threads)
    snapshot = Path(args.snapshot)
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    sequence = config["sequence_contract"]
    model = AistheionModel(ModelConfig(**config["model"]))
    load_weights(snapshot, model)
    ds_cfg = {"mode": "reset_episode", "manifest": str(args.manifest), "context_length": config["context_length"],
              "prefix_steps": sequence["prefix_steps"], "normalize": config["normalize"], "normalize_proprio": sequence["normalize_proprio"],
              "normalize_actions": sequence["normalize_actions"], "cache_max_bytes": 0, "rgb_transport": "float32"}
    dataset = make_dataset(ds_cfg, "dev")
    if dataset.manifest_hash != config["dataset_hash"]:
        raise ValueError("developer manifest differs from the snapshot's training corpus")
    shim = SimpleNamespace(model=model.to(args.device), objective=ObjectiveConfig(**config["objective"]), prediction_weight=config["prediction_weight"],
                           policy_weight=config["policy_weight"], device=args.device, precision="fp32")
    max_batches = args.max_batches if args.max_batches > 0 else (len(dataset) + args.batch_size - 1) // args.batch_size
    started = time.perf_counter()
    metrics = evaluate_developer(shim, dataset, max_batches=max_batches, batch_size=args.batch_size)
    return {"status": "passed", "snapshot": str(snapshot), "checkpoint_step": config.get("total_steps"), "model_parameters": unique_parameters(model),
            "dataset_items": len(dataset), "items_scored": min(len(dataset), max_batches * args.batch_size), "max_batches": max_batches, "batch_size": args.batch_size,
            "metrics": {key: float(value) for key, value in metrics.items()}, "seconds": round(time.perf_counter() - started, 2), "device": args.device, "precision": "fp32",
            "config_sha256": file_sha256(snapshot / "config.json"), "model_sha256": file_sha256(snapshot / "model.safetensors"), "manifest_file_sha256": file_sha256(args.manifest),
            "script_sha256": file_sha256(Path(__file__))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    report = run(args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"items_scored": report["items_scored"], "dev_bc": report["metrics"].get("dev/bc"), "dev_total": report["metrics"].get("dev/total"), "seconds": report["seconds"]}))


if __name__ == "__main__":
    main()
