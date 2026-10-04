"""Execute the pinned original LeWM PushT evaluator on two bounded episodes.

Only a model object created and roundtrip-verified by our recorded original
trainer execution is accepted. The source evaluator, simulator and CEM remain
unchanged; wrappers capture scalar evidence and keep outputs in remote scratch.
No allocation, package installation, download, upload or PC tensor sync occurs.
"""
from __future__ import annotations

import argparse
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
from validate_lewm_model_gpu import Report, acquisition_identity
from validate_lewm_upstream import copy_verified_source, verify_installed_packages

EVAL_PACKAGE_HASHES = {
    "stable_worldmodel/world.py": "15fc9e4a69d2ad81d29ca8fedd689b53e96887f7614fa98223ef5ddee37bbda6",
    "stable_worldmodel/policy.py": "37a55735dd169f5200c79b61b760664deb996e3704d416831a3dea12102b9e7a",
    "stable_worldmodel/solver/cem.py": "d88c86dcd1bd1e6d89221ac22079a3efe296cc7566532de0d36605e2f1536050",
    "stable_worldmodel/envs/pusht/env.py": "d8d0de35aaab5b846db4e79b0fbfd6b17375178cce40a25df5301c8030ca6d68",
    "stable_worldmodel/envs/utils.py": "38314dcabc556c954d64b1c2a1b558e32b48a0db092657dd745dcb960c9cf6f0",
    "stable_worldmodel/wrapper.py": "9d7298d987fb509d52e2b6423b6938d12ae20eefcdcc2d720f315729ed44f417",
}


def verify_evaluation_package():
    distribution = importlib.metadata.distribution("stable-worldmodel")
    records = {}
    for relative, expected in EVAL_PACKAGE_HASHES.items():
        actual = fidelity.sha256_file(Path(distribution.locate_file(relative)))
        if actual != expected:
            raise ValueError("installed evaluation source identity mismatch: " + relative)
        records[relative] = actual
    return records


def json_value(value):
    """Serialize numeric evaluator evidence without allowing NaN or tensor dumps."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("nonfinite evaluation metric")
        return value
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    raise TypeError("unsupported evaluator metadata type: " + type(value).__name__)


def verify_own_checkpoint(checkpoint: Path, receipt: Path):
    """Require a trusted local generation receipt before any pickle loading."""
    if checkpoint.is_symlink() or not checkpoint.is_file():
        raise ValueError("model object must be an existing regular file")
    if receipt.is_symlink() or not receipt.is_file():
        raise ValueError("trainer receipt must be an existing regular file")
    record = json.loads(receipt.read_text(encoding="utf-8"))
    if record.get("status") != "upstream_bounded_training_complete":
        raise ValueError("a completed original-trainer generation receipt is required")
    source = record.get("source", {})
    if source.get("commit") != fidelity.PINS["hdf5"] or source.get("verified_recipe_files") is not True:
        raise ValueError("trainer receipt source identity mismatch")
    dataset = record.get("dataset", {})
    if (dataset.get("revision") != fidelity.DATASET_REVISION
            or dataset.get("archive_sha256") != fidelity.DATASET_SHA256):
        raise ValueError("trainer receipt data identity mismatch")
    model = record.get("model", {})
    if model.get("unique_parameters") != 18_034_478 or model.get("pretrained_weights_loaded") is not False:
        raise ValueError("trainer receipt model identity mismatch")
    step = record.get("end_global_step")
    if type(step) is not int or not 1 <= step <= 128:
        raise ValueError("trainer receipt is outside the bounded execution contract")
    files = record.get("original_object_callback", {}).get("files", [])
    matches = [item for item in files if item.get("filename") == checkpoint.name]
    if len(matches) != 1 or matches[0].get("own_object_roundtrip_equal") is not True:
        raise ValueError("checkpoint lacks a successful own-object roundtrip receipt")
    expected = matches[0]
    actual = fidelity.sha256_file(checkpoint)
    if actual != expected.get("sha256") or checkpoint.stat().st_size != expected.get("bytes"):
        raise ValueError("checkpoint differs from the generation receipt")
    return {"filename": checkpoint.name, "sha256": actual, "bytes": checkpoint.stat().st_size,
            "trainer_receipt_sha256": fidelity.sha256_file(receipt), "training_updates": step,
            "training_script_sha256": record.get("environment", {}).get("script_sha256"),
            "source_commit": source["commit"], "own_object_roundtrip_verified": True,
            "trust_boundary": "locally trusted generation receipt; not a signature for arbitrary downloaded pickle"}


def validate_arguments(args):
    if args.num_eval != 2:
        raise ValueError("this bounded evaluator requires exactly two episodes")
    if args.scratch.exists() or args.scratch.is_symlink():
        raise ValueError("scratch must be a new remote directory")
    if args.metadata.exists() or args.metadata.is_symlink():
        raise ValueError("metadata must be a new file")
    if args.metadata.resolve().is_relative_to(args.scratch.resolve()):
        raise ValueError("metadata must be separate from remote tensor/video scratch")


def assert_original_planning_config(cfg):
    expected_plan = dict(horizon=5, receding_horizon=5, action_block=5)
    expected_solver = dict(batch_size=1, num_samples=300, var_scale=1.0,
                           n_steps=30, topk=30, device="cuda", seed=42)
    if dict(cfg.plan_config) != expected_plan:
        raise ValueError("source planning contract changed")
    for key, value in expected_solver.items():
        if cfg.solver[key] != value:
            raise ValueError("source CEM contract changed: " + key)
    if (cfg.eval.goal_offset_steps != 25 or cfg.eval.eval_budget != 50
            or cfg.eval.img_size != 224 or cfg.seed != 42 or cfg.eval.num_eval != 2):
        raise ValueError("source evaluation contract changed beyond episode-count bound")


def run(args, report):
    import torch
    import hdf5plugin  # noqa: F401 - register source HDF5 pixel filter
    if not torch.cuda.is_available():
        raise ValueError("CUDA is required for the original CEM evaluation")
    report.data["checkpoint"] = verify_own_checkpoint(args.model_object, args.trainer_report)
    report.data["packages"] = verify_installed_packages()
    report.data["evaluation_package_sources"] = verify_evaluation_package()
    report.data["dataset"] = acquisition_identity(args.acquisition_report, args.hdf5)
    clone = args.scratch / "upstream_source"
    report.data["source"] = copy_verified_source(args.source_dir, clone)
    checkpoint_dir = args.scratch / "trusted_model"
    checkpoint_dir.mkdir()
    copied = checkpoint_dir / args.model_object.name
    shutil.copyfile(args.model_object, copied)
    if fidelity.sha256_file(copied) != report.data["checkpoint"]["sha256"]:
        raise ValueError("remote checkpoint-copy identity mismatch")
    report.data["tensor_files_written"] = True
    report.data["pc_tensor_sync_performed"] = False
    os.environ.update(STABLEWM_HOME=str(args.scratch.resolve()), WANDB_MODE="disabled",
                      SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", MUJOCO_GL="egl")
    import stable_worldmodel as swm
    import stable_pretraining  # noqa: F401 - original evaluator dependency
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    with initialize_config_dir(version_base=None, config_dir=str((clone / "config/eval").resolve())):
        cfg = compose(config_name="pusht")
    with open_dict(cfg):
        cfg.eval.num_eval = args.num_eval
        cfg.eval.dataset_name = args.hdf5.stem
        cfg.cache_dir = str(args.hdf5.resolve().parent)
        cfg.policy = str(checkpoint_dir.resolve())
    assert_original_planning_config(cfg)
    report.data["environment"] = {name: importlib.metadata.version(name) for name in
        ("torch", "torchvision", "lightning", "transformers", "numpy", "h5py", "hdf5plugin",
         "gymnasium", "pygame", "pymunk", "shapely", "imageio", "scikit-learn")}
    report.data["environment"].update(python=sys.version, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), script_sha256=fidelity.sha256_file(Path(__file__)))
    report.data["operational_differences"] = [
        "Original SHA-verified eval.py and installed world/policy/CEM implementations execute unchanged.",
        "Only evaluation episode count is reduced from50 to2; source CEM300/30/30 and temporal/budget settings retained.",
        "Verified own trainer object is copied into a new remote directory; AutoCostModel loads that sole checkpoint.",
        "Runtime World subclass captures selected episode/start IDs and returned metrics while calling the original evaluator method.",
        "Headless SDL drivers and remote output/cache paths are operational environment settings.",
        "Source whole-column sklearn statistics and privileged state/goal reset are preserved; this is not the PO actor contract.",
        "Training-prefix weights and two episodes test execution, not published50-episode performance or useful learned control.",
        "Original videos and text result stay in remote scratch; only scalar JSON evidence is intended for PC collection.",
    ]
    original_world = swm.World
    started = time.perf_counter()
    instances = []

    class InstrumentedWorld(original_world):
        def __init__(self, *positional, **keywords):
            super().__init__(*positional, **keywords)
            instances.append(self)

        def evaluate_from_dataset(self, dataset, *positional, **keywords):
            if positional:
                raise ValueError("unexpected positional evaluator arguments")
            selected = {key: json_value(keywords[key]) for key in
                ("episodes_idx", "start_steps", "goal_offset_steps", "eval_budget", "callables")}
            if len(selected["episodes_idx"]) != 2 or len(selected["start_steps"]) != 2:
                raise ValueError("unbounded evaluator episode list")
            report.data["evaluation_selection"] = selected
            report.data["composed_config"] = OmegaConf.to_container(cfg, resolve=True)
            report.emit("upstream_mpc_evaluation_started", episodes=2)
            metrics = super().evaluate_from_dataset(dataset, **keywords)
            report.data["metrics"] = json_value(metrics)
            report.data["evaluation_wall_seconds"] = time.perf_counter() - started
            report.data["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            report.data["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            report.emit("upstream_mpc_metrics_returned")
            return metrics

    swm.World = InstrumentedWorld
    previous_path = list(sys.path)
    names = ["eval", "utils", "jepa", "module"]
    previous_modules = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, str(clone.resolve()))
    torch.cuda.reset_peak_memory_stats()
    try:
        spec = importlib.util.spec_from_file_location("eval", clone / "eval.py")
        evaluator = importlib.util.module_from_spec(spec)
        sys.modules["eval"] = evaluator
        spec.loader.exec_module(evaluator)
        report.emit("upstream_evaluator_entry_point_ready")
        evaluator.run.__wrapped__(cfg)
        if "metrics" not in report.data:
            raise RuntimeError("source evaluator returned no captured metrics")
        report.data["remote_outputs"] = [
            {"filename": path.relative_to(args.scratch).as_posix(), "bytes": path.stat().st_size,
             "sha256": fidelity.sha256_file(path)}
            for path in sorted(args.scratch.iterdir()) if path.is_file()
            and path.suffix.lower() in {".mp4", ".txt"}
        ]
        if fidelity.sha256_file(args.model_object) != report.data["checkpoint"]["sha256"]:
            raise ValueError("input checkpoint changed during evaluation")
        report.data["control_evaluation_executed"] = True
        report.emit("upstream_bounded_evaluation_complete", num_eval=2,
                    success_rate=report.data["metrics"].get("success_rate"))
    finally:
        for world in instances:
            envs = getattr(world, "envs", None)
            if envs is not None and callable(getattr(envs, "close", None)):
                envs.close()
        swm.World = original_world
        sys.path[:] = previous_path
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous_modules)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--acquisition-report", type=Path, required=True)
    parser.add_argument("--model-object", type=Path, required=True)
    parser.add_argument("--trainer-report", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--num-eval", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        validate_arguments(args)
    except ValueError as exc:
        parser.error(str(exc))
    report = Report(args.metadata)
    report.data.update(scientific_reproduction_complete=False, published_control_score_reproduced=False,
                       po_actor_contract_evaluated=False, exact_upstream_reproduction=False)
    try:
        run(args, report)
    except Exception as exc:
        report.emit("upstream_bounded_evaluation_failed", error_type=type(exc).__name__, error=str(exc))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
