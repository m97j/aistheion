"""Bounded CUDA probe of SHA-pinned author LeWM modules on acquired author HDF5.

No downloads, dependency installation, checkpoint writes or full training. Run on
the remote GPU host explicitly; only a new JSON metadata report is written.
The model/objective follow the HDF5 recipe, but this is not its Lightning trainer,
published batch/schedule, independent reproduction, or control evaluation.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import nullcontext
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lewm_fidelity as fidelity

FACTORY_PROVENANCE = {
    "distribution": "stable-pretraining==0.1.6",
    "wheel_sha256": "05d91fa28a445ee916054122bc468ed6918356a88f37f1c2976f66d050b2ca95",
    "factory_path": "stable_pretraining/backbone/utils.py",
    "factory_file_sha256": "910e1aa95ec2cb64efc6267c5bf5a88eccde62ee4289f7c694450d3e7f9af14d",
    "transforms_file_sha256": "1b62498d2adf7a94c167a5996d4ea015810b7de8ca5660a507e6e4c4c6323275",
    "loader_distribution": "stable-worldmodel==0.0.6",
    "loader_wheel_sha256": "90601307b3430436d617a5134579089414a1f98eab1dfb6aeabf36ea7f46ff4d",
    "loader_file_sha256": "8eea182267730a9bad95eb6412db58f66eb859ffc2e39e67aef078bc858ccf6f",
    "implementation": "equivalent direct ViT constructor and torchvision operations; pinned author modules imported unchanged",
}
NUM_STEPS, FRAME_SKIP, HISTORY, EMBED_DIM = 4, 5, 3, 192


class Report:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.data = {"schema_version": 1, "events": [], "steps": [],
                     "scientific_reproduction_complete": False,
                     "control_evaluation_executed": False, "tensor_files_written": False}
        with path.open("x", encoding="utf-8") as stream:
            json.dump(self.data, stream)

    def emit(self, status, **fields):
        event = {"utc": datetime.now(timezone.utc).isoformat(), "status": status, **fields}
        self.data.update(status=status)
        self.data["events"].append(event)
        temporary = self.path.with_name(self.path.name + "." + uuid.uuid4().hex + ".partial")
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(self.data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, self.path)
        print(json.dumps(event), flush=True)


def verified_path(source: Path, name: str) -> Path:
    root = source.resolve()
    path = root / name
    if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root)
            or fidelity.sha256_file(path) != fidelity.SOURCE_HASHES["hdf5"][name]):
        raise ValueError("author source identity mismatch: " + name)
    return path


def load_author_parts(source: Path):
    """Import only verified torch/einops modules, and the exact forward function."""
    import torch
    loaded = []
    for name in ("module.py", "jepa.py"):
        path = verified_path(source, name)
        spec = importlib.util.spec_from_file_location("_lewm_probe_" + path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        loaded.append(module)
    path = verified_path(source, "train.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "lejepa_forward"]
    if len(functions) != 1 or functions[0].decorator_list:
        raise ValueError("unexpected author forward definition")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return *loaded, namespace["lejepa_forward"]


def build_author_model(source: Path, action_dim: int = 2):
    """Same constructor arguments as the pinned scratch tiny/224/14 recipe."""
    import torch
    from transformers import ViTConfig, ViTModel
    module, jepa, forward = load_author_parts(source)
    config = ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3,
                       intermediate_size=768, image_size=224, patch_size=14)
    encoder = ViTModel(config, add_pooling_layer=False, use_mask_token=False)
    encoder.config.interpolate_pos_encoding = True
    predictor = module.ARPredictor(num_frames=3, input_dim=192, hidden_dim=192,
                                   output_dim=192, depth=6, heads=16, mlp_dim=2048,
                                   dim_head=64, dropout=0.1, emb_dropout=0.0)
    action_encoder = module.Embedder(input_dim=FRAME_SKIP * action_dim, emb_dim=192)
    projector = module.MLP(input_dim=192, output_dim=192, hidden_dim=2048,
                           norm_fn=torch.nn.BatchNorm1d)
    predictor_proj = module.MLP(input_dim=192, output_dim=192, hidden_dim=2048,
                                norm_fn=torch.nn.BatchNorm1d)
    model = jepa.JEPA(encoder, predictor, action_encoder, projector, pred_proj=predictor_proj)
    regularizer = module.SIGReg(knots=17, num_proj=1024)
    return model, regularizer, forward


def action_statistics(hdf):
    """Upstream whole-column FP32 statistics, before normalization and stacking."""
    import numpy as np
    import torch
    column = hdf["action"]
    if column.ndim != 2 or column.shape[1] != 2 or column.dtype != np.dtype("float32"):
        raise ValueError("expected author's raw float32 action column [rows,2]")
    if column.size * column.dtype.itemsize > 512 << 20:
        raise ValueError("numeric-column probe memory ceiling exceeded")
    data = torch.from_numpy(np.array(column))
    data = data[~torch.isnan(data).any(dim=1)]
    if data.shape[0] < 2 or not torch.isfinite(data).all():
        raise ValueError("action statistics need at least two finite rows")
    mean, std = data.mean(0, keepdim=True).clone(), data.std(0, keepdim=True).clone()
    if not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError("degenerate action statistics; no silent epsilon adaptation")
    return mean, std, {"scope": "entire author action column, excluding rows with any NaN",
                       "finite_rows": len(data), "mean": mean.tolist(), "std_unbiased": std.tolist(),
                       "dtype": "float32", "fit_before_split": True}


def clip_index(lengths, global_index):
    """Map a flat upstream clip index without materializing millions of tuples."""
    import numpy as np
    lengths = np.asarray(lengths)
    counts = np.maximum(lengths - NUM_STEPS * FRAME_SKIP + 1, 0)
    ends = counts.cumsum()
    if global_index < 0 or len(ends) == 0 or global_index >= int(ends[-1]):
        raise ValueError("clip index outside valid episode windows")
    episode = int(np.searchsorted(ends, global_index, side="right"))
    start = int(global_index - (int(ends[episode - 1]) if episode else 0))
    return episode, start


def read_window(hdf, episode, start, mean, std):
    """Apply transforms inside the raw slice, then stack all five actions."""
    import numpy as np
    import torch
    length, offset = int(hdf["ep_len"][episode]), int(hdf["ep_offset"][episode])
    span = NUM_STEPS * FRAME_SKIP
    if start < 0 or start + span > length:
        raise ValueError("window crosses its source episode boundary")
    absolute = offset + start
    # The upstream loader reads a dense span, then selects [0,5,10,15].
    pixels = np.asarray(hdf["pixels"][absolute:absolute + span])[::FRAME_SKIP]
    if pixels.dtype != np.uint8 or pixels.ndim != 4 or pixels.shape[-1] != 3:
        raise ValueError("expected raw RGB uint8 pixels [T,H,W,3]")
    action = torch.from_numpy(np.asarray(hdf["action"][absolute:absolute + span]))
    # _load_slice's transform precedes Dataset.__getitem__'s action reshape.
    action = ((action - mean) / std).float().reshape(NUM_STEPS, -1)
    sample = {"pixels": torch.from_numpy(pixels.copy()).permute(0, 3, 1, 2), "action": action}
    provenance = {"episode": int(episode), "start": int(start), "raw_row_start": absolute,
                  "raw_row_end_exclusive": absolute + span,
                  "observation_offsets": [0, 5, 10, 15], "action_offsets": list(range(span)),
                  "stacked_action_shape": list(action.shape)}
    return sample, provenance


def preprocess_pixels(pixels):
    """Same tensor path and ordering as verified SPT 0.1.6 ToImage + Resize."""
    import torch
    from torchvision import tv_tensors
    from torchvision.transforms import v2
    image = tv_tensors.Image(pixels)
    image = v2.ToDtype(torch.float32, scale=True)(image)
    image = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(image)
    return v2.Resize(224, interpolation=2, antialias=True)(image)


def acquisition_identity(report_path: Path, hdf_path: Path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    dataset = report.get("dataset", {})
    recovered = False
    if (report.get("status") == "failed" and report.get("hdf5_audit")
            and report.get("failure", {}).get("stage") == "dataset_hdf5_written"):
        # A completed write may precede a missing-codec sample audit failure.
        # Preserve that failed acquisition record and demand a fresh audit here.
        events = report.get("events", [])
        archives = [event for event in events if event.get("status") == "dataset_archive_verified"]
        writes = [event for event in events if event.get("status") == "dataset_hdf5_written"]
        if len(archives) == len(writes) == 1:
            dataset = {"repo_id": "quentinll/lewm-pusht", "revision": fidelity.DATASET_REVISION,
                       "archive": archives[0], "hdf5": writes[0]}
            recovered = True
    archive, hdf = dataset.get("archive", {}), dataset.get("hdf5", {})
    if ((report.get("status") != "acquisition_complete" and not recovered)
            or dataset.get("repo_id") != "quentinll/lewm-pusht"
            or dataset.get("revision") != fidelity.DATASET_REVISION
            or archive.get("sha256") != fidelity.DATASET_SHA256
            or archive.get("bytes") != fidelity.DATASET_COMPRESSED_BYTES
            or (not recovered and not dataset.get("audit", {}).get("upstream_schema_valid"))
            or hdf_path.is_symlink() or not hdf_path.is_file()
            or hdf.get("bytes") != hdf_path.stat().st_size
            or not isinstance(hdf.get("sha256"), str) or len(hdf["sha256"]) != 64):
        raise ValueError("completed pinned acquisition identity required")
    current_audit = fidelity.audit_hdf5(hdf_path, full_hash=False)
    if not current_audit["upstream_schema_valid"]:
        raise ValueError("current author HDF5 schema/codec audit failed")
    return {"repo_id": dataset["repo_id"], "revision": dataset["revision"],
            "archive_sha256": archive["sha256"], "hdf5_sha256_from_acquisition": hdf["sha256"],
            "hdf5_bytes": hdf["bytes"], "hdf5_full_hash_recomputed": False,
            "identity_limit": "trusts acquisition hash plus current size; does not rehash the 43GiB file",
            "acquisition_report_sha256": fidelity.sha256_file(report_path),
            "recovered_after_original_audit_failure": recovered, "current_bounded_audit": current_audit}


def gradient_summary(model):
    import torch
    groups = {}
    all_finite = True
    for name, parameter in model.named_parameters():
        group = groups.setdefault(name.split(".")[0], {"tensors": 0, "with_grad": 0,
                                                       "nonzero_grad": 0, "finite": True})
        group["tensors"] += 1
        if parameter.grad is not None:
            group["with_grad"] += 1
            finite = bool(torch.isfinite(parameter.grad).all())
            group["finite"] &= finite
            all_finite &= finite
            group["nonzero_grad"] += int(bool(parameter.grad.abs().max() > 0))
    return all_finite, groups


def run_probe(args, report):
    import h5py
    import numpy as np
    import torch
    try:
        import hdf5plugin  # noqa: F401 - optional filter registration only
    except ImportError:
        pass
    if not torch.cuda.is_available():
        raise ValueError("CUDA is required; this script never substitutes CPU results")
    if args.precision == "bf16-mixed" and not torch.cuda.is_bf16_supported():
        raise ValueError("selected CUDA device lacks BF16 support")
    source_audit = fidelity.audit_source(args.source_dir, "hdf5")
    if not source_audit["verified_recipe_files"]:
        raise ValueError("all twelve pinned source assets are required")
    report.data["source"] = source_audit
    report.data["factory"] = FACTORY_PROVENANCE
    report.data["dataset"] = acquisition_identity(args.acquisition_report, args.hdf5)
    report.data["environment"] = {name: importlib.metadata.version(name)
                                  for name in ("torch", "torchvision", "transformers", "einops", "h5py", "numpy")}
    report.data["environment"].update(python=sys.version, cuda=torch.version.cuda,
                                       gpu=torch.cuda.get_device_name(), script_sha256=fidelity.sha256_file(Path(__file__)))
    try:
        report.data["environment"]["hdf5plugin"] = importlib.metadata.version("hdf5plugin")
    except importlib.metadata.PackageNotFoundError:
        report.data["environment"]["hdf5plugin"] = None
    report.data["operational_differences"] = [
        "Direct PyTorch probe; no Lightning, DataModule, W&B, scheduler, callbacks, or checkpoints.",
        "Uniform sample of valid source windows; no validation split or held-out evaluation.",
        "3-6 updates; default batch4 differs from original batch128. Explicit batch128 is a separate feasibility probe, not 100 epochs or the original schedule.",
        "SIGReg is batch-dependent; small-batch/accumulation statistics do not reproduce its batch128 statistic.",
        "AdamW single group at configured base lr5e-5 and weight_decay1e-3; scheduler step is omitted.",
        "Only model-used pixels/action loaded; unused proprio/state transforms omitted.",
        "Runtime Transformers/Torchvision defaults are recorded, not a historical environment lock.",
        "BF16 option means FP32 parameters with CUDA autocast; exact original Lightning precision interpretation remains unverified.",
        "Author SIGReg runs unchanged, including its autocast behavior; no custom FP32 rewrite.",
        "Full-column normalization and online target gradients retained; not a clean episode-held-out protocol.",
        "BatchNorm over B*T couples context and future target frames during training; causal predictor attention alone does not guarantee training-time causal representations.",
        "AdaLN-zero initially gates attention/MLP branches; some zero gradients on the first update are expected and reported.",
        "Timings include gradient instrumentation, input reads and synchronization; these are probe timings, not an optimized throughput benchmark.",
    ]
    report.emit("source_and_data_identity_checked")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    model, regularizer, author_forward = build_author_model(args.source_dir)
    model, regularizer = model.cuda().train(), regularizer.cuda().train()
    report.data["model"] = {"unique_parameters": sum(p.numel() for p in model.parameters()),
                            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                            "component_parameters": {name: sum(p.numel() for p in child.parameters())
                                                     for name, child in model.named_children()},
                            "encoder_config": model.encoder.config.to_dict(), "pretrained_weights_loaded": False}
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-3)
    wrapper = SimpleNamespace(model=model, sigreg=regularizer, log_dict=lambda *a, **k: None)
    cfg = SimpleNamespace(wm=SimpleNamespace(history_size=3, num_preds=1),
                          loss=SimpleNamespace(sigreg=SimpleNamespace(weight=0.09)))
    report.data["run"] = {"seed": args.seed, "batch_size": args.batch_size, "updates_requested": args.updates,
                           "precision": args.precision, "max_update_wall_seconds": args.max_seconds,
                           "gradient_clip_norm": 1.0, "validation_executed": False}
    torch.cuda.reset_peak_memory_stats()
    with h5py.File(args.hdf5, "r", swmr=True, rdcc_nbytes=256 << 20) as hdf:
        mean, std, normalization = action_statistics(hdf)
        report.data["normalization"] = normalization
        lengths = np.asarray(hdf["ep_len"][:])
        count = int(np.maximum(lengths - NUM_STEPS * FRAME_SKIP + 1, 0).sum())
        if count < args.batch_size:
            raise ValueError("not enough valid clips for bounded probe")
        report.emit("model_ready", unique_parameters=report.data["model"]["unique_parameters"], valid_clips=count)
        begun = time.perf_counter()
        for step in range(args.updates):
            if time.perf_counter() - begun > args.max_seconds:
                raise ValueError("bounded update time exceeded before next step")
            torch.cuda.synchronize()
            start = time.perf_counter()
            samples, provenance = [], []
            for index in rng.choice(count, size=args.batch_size, replace=False):
                sample, record = read_window(hdf, *clip_index(lengths, int(index)), mean, std)
                sample["pixels"] = preprocess_pixels(sample["pixels"])
                samples.append(sample)
                provenance.append(record)
            batch = {key: torch.stack([sample[key] for sample in samples]).cuda()
                     for key in ("pixels", "action")}
            torch.cuda.synchronize()
            loaded = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            context = torch.autocast("cuda", dtype=torch.bfloat16) if args.precision == "bf16-mixed" else nullcontext()
            with context:
                output = author_forward(wrapper, batch, "train", cfg)
            if not bool(torch.isfinite(output["loss"])):
                raise ValueError("nonfinite author objective")
            output["emb"].retain_grad()
            output["loss"].backward()
            finite, gradients = gradient_summary(model)
            if not finite:
                raise ValueError("nonfinite author model gradient")
            target_grad = output["emb"].grad[:, -1].abs().max().item()
            if target_grad == 0:
                raise ValueError("final online target frame has no objective gradient")
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            end = time.perf_counter()
            result = {"step": step + 1, "loss": output["loss"].item(),
                      "prediction_loss": output["pred_loss"].item(), "sigreg_loss": output["sigreg_loss"].item(),
                      "loss_dtype": str(output["loss"].dtype), "embedding_dtype": str(output["emb"].dtype),
                      "all_gradients_finite": finite, "gradient_norm_before_clip": norm.item(),
                      "final_online_target_gradient_max": target_grad, "gradient_components": gradients,
                      "batch_shapes": {key: list(value.shape) for key, value in batch.items() if key in ("pixels", "action")},
                      "prediction_target_shape": list(output["emb"][:, 1:].shape),
                      "data_and_transfer_seconds": loaded - start, "compute_seconds": end - loaded,
                      "end_to_end_seconds": end - start,
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "samples": provenance}
            report.data["steps"].append(result)
            report.emit("update_completed", step=step + 1, loss=result["loss"], seconds=result["end_to_end_seconds"])
    report.data["completed_updates"] = len(report.data["steps"])
    report.data["optimizer_state_created_in_remote_memory_only"] = bool(optimizer.state)
    report.data["interpretation"] = "Author model/objective/data-adapter execution evidence only; no learned control, generalization, resume or reproduction result."
    report.emit("probe_complete", completed_updates=len(report.data["steps"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--acquisition-report", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True, help="new metadata-only JSON path")
    parser.add_argument("--updates", type=int, choices=range(3, 7), default=3)
    parser.add_argument("--batch-size", type=int, default=4, help="2..128; use 128 only as an explicitly requested feasibility probe")
    parser.add_argument("--precision", choices=("float32", "bf16-mixed"), default="bf16-mixed")
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--max-seconds", type=int, default=180)
    args = parser.parse_args(argv)
    if not 2 <= args.batch_size <= 128:
        parser.error("batch-size must be in [2,128]; no automatic batch shrinking")
    if args.max_seconds < 1 or args.max_seconds > 600:
        parser.error("max-seconds must be in [1,600]; checked between updates, not a process kill timer")
    if args.metadata.exists() or args.metadata.is_symlink():
        parser.error("metadata path must be new")
    report = Report(args.metadata)
    report.emit("probe_started")
    try:
        run_probe(args, report)
        return 0
    except Exception as exc:
        report.data["failure"] = {"type": type(exc).__name__, "completed_updates": len(report.data["steps"])}
        if isinstance(exc, ValueError):
            report.data["failure"]["reason"] = str(exc)
        report.emit("probe_failed", error_type=type(exc).__name__)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
