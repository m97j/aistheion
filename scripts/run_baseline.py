"""Run from any cwd: python /absolute/path/scripts/run_baseline.py ..."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.data import WindowDataset, audit_manifest
from aistheion.engine import run_training, write_json
from aistheion.model import ModelConfig, AistheionModel
from aistheion.evaluate import evaluate_fixture
import torch


def main():
    parser = argparse.ArgumentParser(description="Local engineering baseline and measured profiler")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temporal", choices=["attention", "gru", "hybrid"], default=None)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--context", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--evaluate-fixture", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    audit = audit_manifest(args.manifest)
    if not audit.get("valid", False):
        raise ValueError(f"data audit failed: {audit}")
    ds = WindowDataset(args.manifest, "train", args.context, normalize=False)
    sample = ds[0]
    values = json.loads(args.config.read_text()) if args.config else {}
    inferred={"action_dim":sample["actions"].shape[-1], "proprio_dim":sample["proprio"].shape[-1],
              "image_size":sample["rgb"].shape[-1]}
    for key,value in inferred.items():
        if key in values and values[key]!=value:
            raise ValueError(f"explicit config {key} disagrees with data")
        values[key]=value
    if args.temporal is not None:
        values["temporal"]=args.temporal
    config = ModelConfig(**values)
    profile = run_training(ds, config, args.output, steps=args.steps, warmup=args.warmup,
              resume=args.resume, seed=args.seed, batch_size=args.batch_size, lr=args.lr,
              device=args.device, precision=args.precision)
    write_json(args.output / "data_audit.json", audit)
    if args.evaluate_fixture:
        if ds.manifest["evidence_tier"] != "engineering_fixture":
            raise ValueError("fixture evaluator cannot evaluate a public benchmark")
        state = torch.load(args.output / "checkpoint.pt", map_location=args.device, weights_only=True)
        model = AistheionModel(config).to(args.device)
        model.load_state_dict(state["model"])
        results = [evaluate_fixture(model, list(range(8000, 8012)), context_length=args.context,
                                   device=args.device, intervention=kind)
                   for kind in ("none", "memory_reset", "zero_past_actions")]
        write_json(args.output / "control_evaluation.json", results)
    print(json.dumps({k:profile[k] for k in ["unique_total_parameters", "mean_step_seconds",
          "transition_frames_per_second", "rss_peak_sampled_bytes", "first_loss", "last_loss"]}))


if __name__ == "__main__":
    main()
