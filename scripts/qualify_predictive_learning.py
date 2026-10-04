"""Measure developer-only latent prediction diagnostics from safe snapshots.

Zero/shuffled candidate inputs are not physical counterfactual ground truth and
are not a separately trained action-agnostic baseline. No learning gate passes
automatically from this report. No network access or trainer pickle loading.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from torch.utils.data import default_collate

from aistheion.data import (
    WindowDataset, canonical_manifest_hash, file_sha256, load_manifest,
)
from aistheion.models import ModelConfig, AistheionModel, unique_parameters
from aistheion.training.checkpoints import verify_snapshot, load_weights


def finite_tensor(value, name):
    if not torch.is_tensor(value) or not value.numel() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be a nonempty finite tensor")
    return value.detach().double()


def ratio(numerator, denominator):
    return None if denominator == 0 else numerator / denominator


def error_statistics(prediction, target, persistence, zero_prediction, shuffled_prediction):
    """Sufficient statistics in one fixed target coordinate system."""
    tensors = [finite_tensor(value, name) for name, value in (
        ("prediction", prediction), ("target", target), ("persistence", persistence),
        ("zero prediction", zero_prediction), ("shuffled prediction", shuffled_prediction))]
    if tensors[0].ndim != 3 or any(value.shape != tensors[0].shape for value in tensors):
        raise ValueError("latent diagnostics require equal [B,T,D] shapes")
    pred, truth, persist, zero, shuffled = tensors
    sums = {"prediction": float((pred - truth).square().sum()),
            "persistence": float((persist - truth).square().sum()),
            "zero_candidate": float((zero - truth).square().sum()),
            "shuffled_candidate": float((shuffled - truth).square().sum()),
            "zero_sensitivity": float((zero - pred).square().sum()),
            "shuffled_sensitivity": float((shuffled - pred).square().sum())}
    return summarize_errors(sums, pred.numel(), pred.shape[0] * pred.shape[1])


def summarize_errors(sums, elements, transitions):
    if elements <= 0 or transitions <= 0 or any(not math.isfinite(v) or v < 0 for v in sums.values()):
        raise ValueError("invalid error sufficient statistics")
    return {"squared_error_sums": sums, "latent_elements": elements,
            "transition_exposures": transitions,
            "mse": {key: value / elements for key, value in sums.items()},
            "ratios": {
                "prediction_over_persistence": ratio(sums["prediction"], sums["persistence"]),
                "zero_over_prediction": ratio(sums["zero_candidate"], sums["prediction"]),
                "shuffle_over_prediction": ratio(sums["shuffled_candidate"], sums["prediction"])},
            "zero_denominators": {"persistence": sums["persistence"] == 0,
                                  "prediction": sums["prediction"] == 0}}


class EmbeddingMoments:
    """Population statistics across counted observations, not independent trials."""
    def __init__(self):
        self.count = 0
        self.mean = self.scatter = None

    def add(self, embeddings):
        x = finite_tensor(embeddings, "embeddings").cpu()
        if x.ndim != 3:
            raise ValueError("embeddings must have [B,T,D] shape")
        x = x.flatten(0, 1)
        n = len(x)
        mean = x.mean(0)
        centered = x - mean
        scatter = centered.T @ centered
        if self.count == 0:
            self.count, self.mean, self.scatter = n, mean, scatter
        else:
            if mean.shape != self.mean.shape:
                raise ValueError("embedding dimensions changed")
            delta = mean - self.mean
            total = self.count + n
            self.scatter += scatter + torch.outer(delta, delta) * (self.count * n / total)
            self.mean += delta * n / total
            self.count = total

    def report(self):
        if self.count == 0:
            raise ValueError("no embeddings were measured")
        covariance = self.scatter / self.count
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
        trace = float(eigenvalues.sum())
        std = covariance.diagonal().clamp_min(0).sqrt()
        rank = 0.
        if trace > 1e-12:
            probabilities = eigenvalues[eigenvalues > 0] / trace
            rank = float(torch.exp(-(probabilities * probabilities.log()).sum()))
        result = {"observation_exposures": self.count, "dimension": len(std),
                  "population_std_mean": float(std.mean()),
                  "population_std_min": float(std.min()),
                  "low_std_fraction_at_0_1": float((std < .1).double().mean()),
                  "covariance_trace": trace, "covariance_effective_rank": rank,
                  "centered_rank_ceiling": min(self.count - 1, len(std)),
                  "zero_trace_tolerance": 1e-12}
        if any(not math.isfinite(value) for value in result.values()):
            raise ValueError("nonfinite representation summary")
        return result


@contextmanager
def deterministic_rng(seed, device):
    """Restore caller RNG and deterministic settings, including error paths."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    python_state, numpy_state = random.getstate(), np.random.get_state()
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    benchmark, cudnn_deterministic = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
    matmul_tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    devices = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed_all(seed)
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = benchmark, cudnn_deterministic
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul_tf32, cudnn_tf32


def developer_dataset(manifest_path, contract, stride):
    """Use WindowDataset without opening any test payload, even during auditing.

    The temporary manifest stays beside the source so relative episode paths
    retain their meaning. Only this newly created temporary file is removed.
    Original manifest integrity and all split/group metadata are checked first.
    """
    manifest_path = Path(manifest_path)
    original = load_manifest(manifest_path)
    if original["evidence_tier"] != "public_data":
        raise ValueError("public-data qualification requires a public_data manifest")
    if contract.get("dataset_hash") != original["manifest_sha256"]:
        raise ValueError("checkpoint dataset identity differs from the original manifest")
    if contract.get("dataset_split") != "train":
        raise ValueError("checkpoint must identify its training split")
    if type(contract.get("normalize")) is not bool:
        raise ValueError("checkpoint must identify its normalization policy")
    if contract.get("sequence_contract") is not None:
        raise ValueError("this diagnostic supports reset WindowDataset checkpoints only")
    projected = {**original, "episodes": [r for r in original["episodes"] if r["split"] != "test"]}
    projected["manifest_sha256"] = canonical_manifest_hash(projected)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=manifest_path.parent,
                                         prefix=".predictive-dev-view-", suffix=".json", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(projected, stream, allow_nan=False)
        dataset = WindowDataset(temporary, "dev", contract["context_length"],
                                normalize=contract["normalize"], stride=stride)
    finally:
        if temporary is not None:
            temporary.unlink()
    if dataset.normalization != {**contract.get("normalization", {}),
                                 "manifest_sha256": projected["manifest_sha256"]}:
        raise ValueError("checkpoint normalization differs from train-only source statistics")
    return dataset, {"original_manifest_sha256": original["manifest_sha256"],
                     "manifest_file_sha256": file_sha256(manifest_path),
                     "audit_view_manifest_sha256": projected["manifest_sha256"],
                     "source_revision": original["source_revision"],
                     "dataset_id": original["dataset_id"],
                     "scored_split": "dev", "payload_splits_read": ["train", "dev"],
                     "test_payloads_read": False, "available_dev_windows": len(dataset),
                     "context_length": dataset.context_length, "stride": stride,
                     "normalize": dataset.normalize,
                     "normalization": contract["normalization"]}


def read_contract(snapshot):
    verified = verify_snapshot(snapshot)
    contract = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
    config = ModelConfig(**contract["model"])
    if config.latent_dim <= 0 or contract.get("objective", {}).get("name") != "latent_sigreg":
        raise ValueError("a latent predictive checkpoint is required")
    if contract.get("objective", {}).get("action_conditioning") is not True:
        raise ValueError("this diagnostic requires an action-conditioned training contract")
    if contract.get("prediction_weight", 0) <= 0:
        raise ValueError("checkpoint must identify predictive training")
    return contract, config, verified


def predict_candidate(model, belief, actions):
    """Open-loop prediction over the model's configured horizon with the given candidate actions."""
    return model.predict_horizon(belief, actions)


@torch.no_grad()
def measure_model(model, dataset, *, batch_size, max_batches, seed, device, precision="fp32"):
    """Hold history/belief and target fixed while changing current candidates."""
    for value in (batch_size, max_batches):
        if type(value) is not int or value < 1:
            raise ValueError("batch_size and max_batches must be positive integers")
    device = torch.device(device)
    if precision not in {"fp32", "bf16"}:
        raise ValueError("precision must be fp32 or bf16")
    if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("requested device is unavailable")
    if precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 diagnostics require supported CUDA")
    moments, batches, sums = EmbeddingMoments(), [], None
    elements = transitions = 0
    was_training = model.training
    try:
        with deterministic_rng(seed, device):
            model.eval()
            generator = torch.Generator(device="cpu").manual_seed(seed)
            for batch_index, start in enumerate(range(0, len(dataset), batch_size)):
                if batch_index >= max_batches:
                    break
                indices = list(range(start, min(start + batch_size, len(dataset))))
                batch = default_collate([dataset[index] for index in indices])
                for key in ("rgb", "proprio", "actions"):
                    batch[key] = batch[key].to(device)
                    finite_tensor(batch[key], key)
                if "transition_mask" in batch:
                    raise ValueError("masked/padded episodes need their own registered evaluator")
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                    out = model.forward_latent(batch["rgb"], batch["proprio"], batch["actions"])
                    actions = batch["actions"]
                    flat = actions.flatten(0, 1)
                    permutation = torch.randperm(len(flat), generator=generator)
                    shuffled = flat[permutation.to(device)].reshape_as(actions)
                    zero = torch.zeros_like(actions)
                    zero_prediction = predict_candidate(model, out["belief"], zero)
                    shuffled_prediction = predict_candidate(model, out["belief"], shuffled)
                    horizon = model.config.prediction_horizon
                    if model.config.target_mode == "ema":
                        persistence = model.target_projector(model.target_vision(batch["rgb"][:, :-horizon]))
                    else:
                        persistence = out["embeddings"][:, :-horizon]
                measured = error_statistics(out["next_latent"], out["target_latent"], persistence,
                                            zero_prediction, shuffled_prediction)
                local_moments = EmbeddingMoments()
                local_moments.add(out["embeddings"])
                moments.add(out["embeddings"])
                measured.update(batch_index=batch_index, window_indices=indices,
                                windows=[{"episode_id": dataset.windows[i][0]["episode_id"],
                                          "start_index": dataset.windows[i][1]} for i in indices],
                                shuffled_changed_fraction=float((shuffled != actions).any(-1).float().mean()),
                                zero_changed_fraction=float((zero != actions).any(-1).float().mean()),
                                representation=local_moments.report())
                batches.append(measured)
                sums = measured["squared_error_sums"].copy() if sums is None else {
                    key: sums[key] + value for key, value in measured["squared_error_sums"].items()}
                elements += measured["latent_elements"]
                transitions += measured["transition_exposures"]
    finally:
        model.train(was_training)
    if not batches:
        raise ValueError("no developer batches evaluated")
    return {"aggregate": summarize_errors(sums, elements, transitions),
            "representation": moments.report(), "batches": batches,
            "evaluated_windows": sum(len(batch["window_indices"]) for batch in batches),
            "prediction_horizon": model.config.prediction_horizon,
            "target_coordinate_system": "ema-target" if model.config.target_mode == "ema" else "online-projector"}


def qualify(snapshot, manifest, *, initial_snapshot=None, batch_size=8, max_batches=16,
            stride=None, seed=4217, device="cpu", precision="fp32"):
    device = torch.device(device)
    contract, config, verified = read_contract(snapshot)
    stride = contract["context_length"] if stride is None else stride
    dataset, data_record = developer_dataset(manifest, contract, stride)
    if (dataset.action_dim, dataset.proprio_dim) != (config.action_dim, config.proprio_dim):
        raise ValueError("dataset numeric dimensions differ from the model")
    snapshots = [("trained", Path(snapshot), contract, config, verified)]
    if initial_snapshot is not None:
        initial_contract, initial_config, initial_verified = read_contract(initial_snapshot)
        for key in ("dataset_hash", "context_length", "normalize", "normalization", "objective"):
            if initial_contract.get(key) != contract.get(key):
                raise ValueError(f"initial snapshot differs in {key}")
        if asdict(initial_config) != asdict(config):
            raise ValueError("initial snapshot architecture differs")
        if initial_verified["step"] != 0:
            raise ValueError("initial snapshot must identify step zero")
        snapshots.append(("initial", Path(initial_snapshot), initial_contract, initial_config, initial_verified))
    results = {}
    with deterministic_rng(seed, device):
        for label, path, _, model_config, identity in snapshots:
            model = AistheionModel(model_config)
            load_weights(path, model)
            model = model.to(device)
            for name, tensor in model.state_dict().items():
                finite_tensor(tensor, f"checkpoint tensor {name}")
            results[label] = {"snapshot": identity, "unique_parameters": unique_parameters(model),
                              **measure_model(model, dataset, batch_size=batch_size, max_batches=max_batches,
                                              seed=seed, device=device, precision=precision)}
            del model
    return {"schema_version": 1, "status": "measured", "scientific_gate_passed": None,
            "scope": "developer-same-model-latent-input-diagnostics", "data": data_record,
            "evaluation": {"seed": seed, "batch_size": batch_size, "max_batches": max_batches,
                           "device": str(device), "precision": precision,
                           "deterministic_algorithms": True, "tf32": False,
                           "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                           "entrypoint_sha256": file_sha256(__file__)},
            "interpretation": {
                "ratios": "Ratios use summed squared errors and the same target embeddings within each snapshot.",
                "cross_checkpoint": "Raw latent MSE and scale can change across checkpoints; these are not calibrated performance contrasts.",
                "interventions": "Only the current candidate-action input changes; factual belief/history and observed targets remain fixed. Shuffled action vectors come from this batch, not matched physical counterfactual trajectories.",
                "baseline_limit": "Zero/shuffled inputs are not separately trained action-agnostic predictors or proof of causal control usefulness.",
                "noncollapse": "Pooled observation-exposure moments include correlated/overlapping frames. Absolute std thresholds are descriptive, not a passing rule.",
                "null_ratios": "A zero denominator yields null, never infinity or an implicit success."},
            "snapshots": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--initial-snapshot", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=16)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--seed", type=int, default=4217)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    result = qualify(args.snapshot, args.manifest, initial_snapshot=args.initial_snapshot,
                     batch_size=args.batch_size, max_batches=args.max_batches, stride=args.stride,
                     seed=args.seed, device=args.device, precision=args.precision)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "report": str(args.report)}, allow_nan=False))


if __name__ == "__main__":
    main()
