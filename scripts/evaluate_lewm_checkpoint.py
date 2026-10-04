"""Verify an official pinned LeWM checkpoint and optionally run its PushT evaluator.

Explicit remote CUDA invocation only. Public tensors stay in new remote scratch;
only the JSON receipt is intended for workstation collection. This path loads a
state dictionary with weights_only=True and never imports downloaded model code.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import contextmanager
import copy
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lewm_fidelity as fidelity
from validate_lewm_model_gpu import Report, acquisition_identity, build_author_model
from validate_lewm_upstream import copy_verified_source, verify_installed_packages
from validate_lewm_upstream_eval import (
    assert_original_planning_config, json_value, verify_evaluation_package,
)

MODEL_REPO = "quentinll/lewm-pusht"
MODEL_REVISION = "22b330c28c27ead4bfd1888615af1340e3fe9052"
FILES = {
    "config.json": (1313, "2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09"),
    "weights.pt": (72290721, "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607"),
}
EXPECTED_CONFIG = {
    "_target_": "stable_worldmodel.wm.lewm.LeWM",
    "encoder": {"_target_": "stable_pretraining.backbone.utils.vit_hf", "size": "tiny",
                "patch_size": 14, "image_size": 224, "pretrained": False, "use_mask_token": False},
    "predictor": {"_target_": "stable_worldmodel.wm.lewm.module.Predictor", "num_frames": 3,
                  "input_dim": 192, "hidden_dim": 192, "output_dim": 192, "depth": 6,
                  "heads": 16, "mlp_dim": 2048, "dim_head": 64, "dropout": 0.1, "emb_dropout": 0.0},
    "action_encoder": {"_target_": "stable_worldmodel.wm.lewm.module.Embedder", "input_dim": 10, "emb_dim": 192},
}
for _name in ("projector", "pred_proj"):
    EXPECTED_CONFIG[_name] = {"_target_": "stable_worldmodel.wm.lewm.module.MLP",
        "input_dim": 192, "output_dim": 192, "hidden_dim": 2048,
        "norm_fn": {"_target_": "torch.nn.BatchNorm1d", "_partial_": True}}


def validate_config(actual):
    """Reject all schema/value drift, including executable Hydra directives."""
    def check(value, expected, location):
        if type(value) is not type(expected):
            raise ValueError("official config type mismatch: " + location)
        if isinstance(expected, dict):
            if set(value) != set(expected):
                raise ValueError("official config keys mismatch: " + location)
            for key in expected:
                check(value[key], expected[key], location + "." + key)
        elif value != expected:
            raise ValueError("official config value mismatch: " + location)
    check(actual, EXPECTED_CONFIG, "config")


def validate_arguments(args):
    if args.mode not in {"load-only", "eval"} or args.num_eval not in {2, 50}:
        raise ValueError("mode must be load-only or eval; num-eval must be 2 or 50")
    if not math.isfinite(args.max_seconds) or not 1 <= args.max_seconds <= 3600:
        raise ValueError("max-seconds must be in [1,3600]")
    if not args.scratch.is_absolute() or args.scratch.exists() or args.scratch.is_symlink():
        raise ValueError("scratch must be a new absolute remote directory")
    if args.metadata.exists() or args.metadata.is_symlink():
        raise ValueError("metadata must be a new file")
    if args.metadata.resolve().is_relative_to(args.scratch.resolve()):
        raise ValueError("metadata must be separate from remote tensor/video scratch")
    if args.mode == "eval" and (args.hdf5 is None or args.acquisition_report is None):
        raise ValueError("eval requires hdf5 and acquisition-report")


def require_remote_cuda():
    import torch
    if os.name != "posix" or not torch.cuda.is_available():
        raise ValueError("explicit execution on a remote POSIX CUDA host is required; no local tensor acquisition")


@contextmanager
def bounded_wall_time(seconds):
    """Cooperative POSIX wall bound; also use an outer process-group timeout."""
    def expired(_signum, _frame):
        raise TimeoutError("official checkpoint operation exceeded its wall-clock bound")
    previous = signal.signal(signal.SIGALRM, expired)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if previous_timer[0]:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)


def verify_file(path: Path, name: str):
    size, digest = FILES[name]
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError("official checkpoint size/type mismatch: " + name)
    if fidelity.sha256_file(path) != digest:
        raise ValueError("official checkpoint SHA256 mismatch: " + name)
    return {"filename": name, "bytes": size, "sha256": digest}


def acquire_checkpoint(scratch: Path):
    from huggingface_hub import hf_hub_download
    destination = scratch / "official_checkpoint"
    destination.mkdir()
    receipts = {}
    for name in FILES:
        path = Path(hf_hub_download(repo_id=MODEL_REPO, repo_type="model", filename=name,
            revision=MODEL_REVISION, token=False, local_dir=destination,
            cache_dir=scratch / "public_download_cache"))
        if path.resolve().parent != destination.resolve():
            raise ValueError("checkpoint downloader returned an unexpected path")
        receipts[name] = verify_file(path, name)
    config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
    validate_config(config)
    return destination, {"repo_id": MODEL_REPO, "repo_type": "model", "revision": MODEL_REVISION,
        "public_download_token": False, "files": receipts, "configuration": config}


def validate_state_dict(state, expected):
    """Require a complete finite ordinary tensor state with matching dtypes."""
    import torch
    if not isinstance(state, Mapping) or not all(type(key) is str for key in state):
        raise ValueError("checkpoint must be a tensor state dictionary")
    if set(state) != set(expected):
        raise ValueError("checkpoint state keys differ from pinned constructor")
    for key, reference in expected.items():
        value = state[key]
        if type(value) is not torch.Tensor or value.layout != torch.strided:
            raise ValueError("checkpoint contains a nonstandard tensor: " + key)
        if value.shape != reference.shape or value.dtype != reference.dtype:
            raise ValueError("checkpoint state shape/dtype mismatch: " + key)
        if not torch.isfinite(value).all().item():
            raise ValueError("checkpoint contains nonfinite state: " + key)
    return {"tensors": len(state), "elements": sum(value.numel() for value in state.values()),
            "strict_keys_shapes_dtypes_finite": True}


def load_verified_model(source: Path, checkpoint: Path, report):
    import torch
    verify_file(checkpoint / "weights.pt", "weights.pt")
    verify_file(checkpoint / "config.json", "config.json")
    validate_config(json.loads((checkpoint / "config.json").read_text(encoding="utf-8")))
    model, _regularizer, _forward = build_author_model(source)
    # No downloaded config target is instantiated; constructor comes from pinned local source.
    state = torch.load(checkpoint / "weights.pt", map_location="cpu", weights_only=True)
    evidence = validate_state_dict(state, model.state_dict())
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    report.data["model"] = {**evidence, "unique_parameters": sum(p.numel() for p in model.parameters()),
        "pretrained_weights_loaded": True, "origin": "official released LeWM reference",
        "optimizer_created": False, "trainable_parameters": 0, "torch_load_weights_only": True,
        "downloaded_hydra_targets_executed": False, "source_constructor": "pinned HDF5 JEPA constructor"}
    return model, state


def inference_probe(model):
    """Exercise the real latent-goal cost API on a synthetic interface fixture."""
    import torch
    model = model.to("cuda")
    with torch.inference_mode():
        pixels = torch.zeros(1, 2, 3, 3, 224, 224, device="cuda")
        goal = torch.zeros(1, 2, 1, 3, 224, 224, device="cuda")
        actions = torch.zeros(1, 2, 5, 10, device="cuda")
        actions[:, 1] = 0.25
        cost = model.get_cost({"pixels": pixels, "goal": goal, "action": actions[:, :, :3]}, actions)
        if list(cost.shape) != [1, 2] or not torch.isfinite(cost).all().item():
            raise ValueError("official checkpoint latent-goal cost interface failed")
        torch.cuda.synchronize()
        return {"fixture": "synthetic normalized-pixel/action API check; no performance evidence",
                "cost_shape": list(cost.shape), "finite": True, "costs": cost.cpu().tolist()}


def assert_eval_config(cfg, num_eval):
    if num_eval not in {2, 50} or cfg.eval.num_eval != num_eval:
        raise ValueError("evaluation episode count differs from predeclared count")
    # Reuse the source CEM/settings verifier without relaxing the original two-case runner.
    normalized = copy.deepcopy(cfg)
    normalized.eval.num_eval = 2
    assert_original_planning_config(normalized)


def run_evaluation(args, report, model, source):
    import torch
    import hdf5plugin  # noqa: F401 - register source pixel filter
    report.data["packages"] = verify_installed_packages()
    report.data["evaluation_package_sources"] = verify_evaluation_package()
    report.data["dataset"] = acquisition_identity(args.acquisition_report, args.hdf5)
    os.environ.update(STABLEWM_HOME=str(args.scratch.resolve()), WANDB_MODE="disabled",
                      SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", MUJOCO_GL="egl")
    import stable_worldmodel as swm
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    with initialize_config_dir(version_base=None, config_dir=str((source / "config/eval").resolve())):
        cfg = compose(config_name="pusht")
    output = args.scratch / "evaluation"
    output.mkdir()
    with open_dict(cfg):
        cfg.eval.num_eval = args.num_eval
        cfg.eval.dataset_name = args.hdf5.stem
        cfg.cache_dir = str(args.hdf5.resolve().parent)
        cfg.policy = str(output / "verified_official")
    assert_eval_config(cfg, args.num_eval)
    report.data["operational_differences"] = [
        "SHA-verified original eval.py, dataset, simulator, CEM and goal/reset semantics retained.",
        "AutoCostModel file deserialization is replaced by the strictly verified in-memory official model.",
        "Episode count is predeclared as2 for a bounded check or50 for original-count evaluation.",
        "World subclass captures the original selection/metrics; output paths and headless settings are operational.",
        "Whole-column source StandardScaler and privileged dataset state/goal initialization are retained.",
        "This external reference does not establish PO actor validity, scratch training fidelity or causal architecture effects.",
    ]
    original_world, original_loader = swm.World, swm.policy.AutoCostModel
    instances = []
    loader_calls = []

    def verified_loader(path, *positional, **keywords):
        if str(path) != cfg.policy or positional or keywords or loader_calls:
            raise ValueError("unexpected source cost-model loader invocation")
        loader_calls.append(str(path))
        return model

    class InstrumentedWorld(original_world):
        def __init__(self, *positional, **keywords):
            super().__init__(*positional, **keywords)
            instances.append(self)

        def evaluate_from_dataset(self, dataset, *positional, **keywords):
            if positional:
                raise ValueError("unexpected positional evaluator arguments")
            selected = {key: json_value(keywords[key]) for key in
                ("episodes_idx", "start_steps", "goal_offset_steps", "eval_budget", "callables")}
            if any(len(selected[key]) != args.num_eval for key in ("episodes_idx", "start_steps")):
                raise ValueError("evaluator selected an unexpected episode count")
            report.data["evaluation_selection"] = selected
            report.data["composed_config"] = OmegaConf.to_container(cfg, resolve=True)
            report.emit("official_checkpoint_evaluation_started", episodes=args.num_eval)
            started = time.perf_counter()
            metrics = super().evaluate_from_dataset(dataset, **keywords)
            report.data["metrics"] = json_value(metrics)
            report.data["evaluation_wall_seconds"] = time.perf_counter() - started
            report.emit("official_checkpoint_metrics_returned")
            return metrics

    previous_path = list(sys.path)
    names = ["eval", "utils", "jepa", "module"]
    previous_modules = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, str(source.resolve()))
    swm.World, swm.policy.AutoCostModel = InstrumentedWorld, verified_loader
    try:
        spec = importlib.util.spec_from_file_location("eval", source / "eval.py")
        evaluator = importlib.util.module_from_spec(spec)
        sys.modules["eval"] = evaluator
        spec.loader.exec_module(evaluator)
        evaluator.run.__wrapped__(cfg)
        if len(loader_calls) != 1 or "metrics" not in report.data:
            raise RuntimeError("source evaluator did not complete the verified model path")
        report.data["control_evaluation_executed"] = True
        report.data["original_episode_count_executed"] = args.num_eval == 50
        report.data["remote_evaluation_outputs"] = [
            {"filename": path.relative_to(args.scratch).as_posix(), "bytes": path.stat().st_size,
             "sha256": fidelity.sha256_file(path)}
            for path in sorted(output.rglob("*")) if path.is_file()]
    finally:
        for world in instances:
            envs = getattr(world, "envs", None)
            if envs is not None and callable(getattr(envs, "close", None)):
                envs.close()
        swm.World, swm.policy.AutoCostModel = original_world, original_loader
        sys.path[:] = previous_path
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous_modules)


def run(args, report):
    import torch
    require_remote_cuda()
    if str(args.scratch.resolve()).startswith(("/mnt/", "/media/")):
        raise ValueError("workstation-mounted paths cannot hold remote checkpoint scratch")
    args.scratch.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    source = args.scratch / "upstream_source"
    report.data["source"] = copy_verified_source(args.source_dir, source)
    report.data["environment"] = {name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "huggingface-hub", "einops")}
    report.data["environment"].update(python=sys.version, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), script_sha256=fidelity.sha256_file(Path(__file__)))
    checkpoint, report.data["checkpoint"] = acquire_checkpoint(args.scratch)
    report.data["tensor_files_written"] = True
    report.emit("official_checkpoint_acquired")
    model, original_state = load_verified_model(source, checkpoint, report)
    torch.cuda.reset_peak_memory_stats()
    report.data["inference_probe"] = inference_probe(model)
    report.emit("official_checkpoint_load_verified")
    if args.safetensors_roundtrip:
        from safetensors.torch import load_file, save_file
        path = args.scratch / "official_model.safetensors"
        save_file({key: tensor.contiguous() for key, tensor in original_state.items()}, path)
        recovered = load_file(path)
        validate_state_dict(recovered, original_state)
        if not all(torch.equal(recovered[key], original_state[key]) for key in original_state):
            raise ValueError("official state safetensors roundtrip mismatch")
        report.data["safetensors_roundtrip"] = {"equal": True, "bytes": path.stat().st_size,
            "sha256": fidelity.sha256_file(path),
            "scope": "all serialized state tensors exactly equal; no separate reconstructed-model output parity run"}
    if args.mode == "eval":
        run_evaluation(args, report, model, source)
    final_state = model.state_dict()
    validate_state_dict(final_state, original_state)
    if not all(torch.equal(final_state[key].cpu(), original_state[key]) for key in original_state):
        raise ValueError("official model state mutated during inference")
    report.data.update(model_state_unchanged=True, total_wall_seconds=time.perf_counter() - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    report.emit("official_checkpoint_complete", mode=args.mode,
                num_eval=args.num_eval if args.mode == "eval" else 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--mode", choices=("load-only", "eval"), default="load-only")
    parser.add_argument("--hdf5", type=Path)
    parser.add_argument("--acquisition-report", type=Path)
    parser.add_argument("--num-eval", type=int, choices=(2, 50), default=2)
    parser.add_argument("--max-seconds", type=float, default=1200)
    parser.add_argument("--safetensors-roundtrip", action="store_true")
    args = parser.parse_args(argv)
    try:
        validate_arguments(args)
    except ValueError as exc:
        parser.error(str(exc))
    report = Report(args.metadata)
    report.data.update(scientific_reproduction_complete=False, published_control_score_reproduced=False,
        po_actor_contract_evaluated=False, training_executed=False, matched_control_training_complete=False,
        pc_tensor_sync_performed=False, predeclared_mode=args.mode, predeclared_num_eval=args.num_eval,
        max_seconds=args.max_seconds)
    try:
        require_remote_cuda()
        with bounded_wall_time(args.max_seconds):
            run(args, report)
    except Exception as exc:
        # HTTP/library exceptions can contain signed URLs or credentials. Never
        # render external exception text or its traceback into collected logs.
        previous_stage = report.data.get("status", "initialization")
        report.emit("official_checkpoint_failed", error_type=type(exc).__name__,
            last_completed_stage=previous_stage,
            reason="Operation failed; external exception text and traceback are suppressed.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
