"""Offline LeWM source/data audit and bounded reference preparation.

Never downloads, extracts archives, installs dependencies or launches training.
JSON reports distinguish upstream compatibility from a clean research split.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import sys
import tarfile

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
DATASET_REVISION = "655cd446b9929369d7d406001da85c15d1457850"
DATASET_FILE = "pusht_expert_train.h5.zst"
DATASET_COMPRESSED_BYTES = 13_136_247_974
DATASET_DECLARED_BYTES = 46_300_921_856
DATASET_SHA256 = "7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318"
PINS = {
    "hdf5": "35d4eee6bf559d6c6930c4a55c1f1fba41030039",
    "lance": "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac",
}
COMMON_HASHES = {
    "LICENSE": "4882021920cbd61e050e4dc2e02440e9bd36ea4cbc5803e738a2ee3d63502e07",
    "module.py": "0b258a9e8dc24c29fcb1e8c50a09ec78b8ea85aeb79e21dd8adf712396646620",
    "jepa.py": "41bad7fd21e0f14aea4c9c3d39a9c87037e787746d953ab62cdc0677e938ce96",
    "config/train/launcher/local.yaml": "417c973380226b2279f360bf0072c357ed147dbf92e0caffda56275bdf73b432",
    "config/eval/launcher/local.yaml": "1dda4add0a1632ba41458377e11897cd80ba2508483a82fb6a41f0f88a06b900",
    "config/eval/solver/cem.yaml": "797629f829c0d3ad3b9c4e42d46a87f08da0b3845bc433e353fd6274cb0574df",
}
SOURCE_HASHES = {
    "hdf5": {
        **COMMON_HASHES,
        "train.py": "4b1b9d84e6631d2bac6846edaed7d52cd4b15c563cc9034c276a333458867432",
        "eval.py": "91173f832a2ce57365f7f4813322fb353ee4431986687a75fc17da172edfa074",
        "utils.py": "0793dc4f0c2f27a3ece84e11fd10aa33dce762ca2c5032849c17dea5d95dd09f",
        "config/train/lewm.yaml": "3c44d61818c8eefb60baed61b8dbb75f2f36319217030042735d790874e9e9b8",
        "config/train/data/pusht.yaml": "b8ba85c0eb145f6131d049f3c0a556430262485d963c28a48954b357da1fc11e",
        "config/eval/pusht.yaml": "5d07527d3012b33cf59f4a5112476bc6780930af81b3874b97cf2ecec911eae4",
    },
    "lance": {
        **COMMON_HASHES,
        "train.py": "5d5666a785148635f8bcb50b49f98dd4527c5aba8a02d90206eb5d46406079d2",
        "eval.py": "6584f009b40550fa0df2f8dee22b9329fbfacdfaf74464aa4fd105f464795245",
        "utils.py": "b3e5cfce6d0eecd9510f06a7adc178edde86074e1474b899ff739ed8a5355b08",
        "config/train/lewm.yaml": "a90ec80bc30a6b33228047222d6b897d4df14b57b4879727b9d8284a00a9d7a3",
        "config/train/model/lewm.yaml": "7be97eaa2c83f809b9ea7a6da5a7d3f3c70502c27537383f54db32335e21e42b",
        "config/train/data/pusht.yaml": "dcdd082ebdc628cdc8a88f15cb647fce6eec87343f9fe190271946ff5d52f757",
        "config/eval/pusht.yaml": "a98551ac20a7fdf336a9c2178bb96e26e769995dc5266b09cc82e2246377c7a8",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def zstd_header(header: bytes) -> dict:
    """Read declared frame size; it is metadata, not verified decoded length."""
    if len(header) < 5 or header[:4] != ZSTD_MAGIC:
        raise ValueError("not a complete standard Zstandard frame header")
    descriptor = header[4]
    if descriptor & 0x08:
        raise ValueError("reserved Zstandard frame-header bit is set")
    flag, single = descriptor >> 6, bool(descriptor & 0x20)
    offset = 5 + (0 if single else 1)
    offset += (0, 1, 2, 4)[descriptor & 3]
    size_bytes = (1 if single else 0, 2, 4, 8)[flag]
    if len(header) < offset + size_bytes:
        raise ValueError("truncated Zstandard frame header")
    size = int.from_bytes(header[offset:offset + size_bytes], "little") if size_bytes else None
    if flag == 1:
        size += 256
    return {"declared_frame_content_bytes": size,
            "decoded_length_verified": False, "checksum_present": bool(descriptor & 4)}


def payload_header(header: bytes) -> dict:
    if header.startswith(HDF5_MAGIC):
        return {"kind": "hdf5", "header_only": True}
    if len(header) >= 512:
        try:
            member = tarfile.TarInfo.frombuf(header[:512], "utf-8", "strict")
        except (tarfile.HeaderError, UnicodeError, ValueError):
            pass
        else:
            parts = PurePosixPath(member.name).parts
            unsafe = member.name.startswith(("/", "\\")) or ".." in parts or ":" in member.name or "\\" in member.name
            return {"kind": "tar", "header_only": True,
                    "first_member": member.name, "first_member_bytes": member.size,
                    "first_member_regular_file": member.isfile(),
                    "first_member_unsafe_path": unsafe}
    return {"kind": "unknown", "header_only": True, "prefix_hex": header[:16].hex()}


def audit_archive(path: Path, *, full_hash: bool = False) -> dict:
    with path.open("rb") as stream:
        header = stream.read(1024)
    report = {"filename": path.name, "file_bytes": path.stat().st_size,
              "sha256": sha256_file(path) if full_hash else None,
              "full_hash_computed": full_hash, "extracted": False}
    report["pinned_artifact_identity_matches"] = (
        report["sha256"] == DATASET_SHA256 and report["file_bytes"] == DATASET_COMPRESSED_BYTES
    ) if full_hash else None
    if not header.startswith(ZSTD_MAGIC):
        report.update(compression="none", payload=payload_header(header))
        return report
    report.update(compression="zstandard", **zstd_header(header))
    try:
        import zstandard
    except ImportError:
        report["payload"] = {"kind": "unverified", "reason": "optional zstandard package unavailable"}
    else:
        try:
            with path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
                report["payload"] = payload_header(stream.read(512))
        except (OSError, zstandard.ZstdError) as exc:
            report["payload"] = {"kind": "invalid_or_incomplete", "error_type": type(exc).__name__}
    return report


def validate_episode_metadata(lengths, offsets, rows: int) -> list[str]:
    import numpy as np
    lengths, offsets = np.asarray(lengths), np.asarray(offsets)
    errors = []
    if lengths.ndim != 1 or offsets.ndim != 1 or lengths.shape != offsets.shape:
        return ["ep_len/ep_offset must be equal-length one-dimensional arrays"]
    if not len(lengths):
        return ["dataset contains no episodes"]
    if lengths.dtype.kind not in "iu" or offsets.dtype.kind not in "iu":
        return ["episode lengths/offsets must be integer metadata"]
    end = 0
    for index, (length, offset) in enumerate(zip(lengths, offsets)):
        length, offset = int(length), int(offset)
        if length <= 0 or offset < 0:
            errors.append(f"episode {index}: nonpositive length or negative offset")
        if offset != end:
            errors.append(f"episode {index}: gap, overlap or reordered offsets")
        end = offset + length
        if end > rows:
            errors.append(f"episode {index}: boundary exceeds stored rows")
    if end != rows:
        errors.append("episode coverage does not exactly match stored rows")
    return errors


def audit_split(path: Path | None, episode_count: int) -> dict:
    if path is None:
        return {"status": "unprovided", "episode_disjoint_verified": False,
                "upstream_warning": "upstream random_split operates on overlapping clips, not episodes"}
    data = json.loads(path.read_text(encoding="utf-8"))
    groups = data.get("episode_splits", {})
    errors, seen = [], set()
    if set(groups) != {"train", "dev", "test"}:
        errors.append("episode_splits must contain exactly train/dev/test")
    for name, ids in groups.items():
        if not isinstance(ids, list) or not ids:
            errors.append(f"{name}: nonempty episode-ID list required")
            continue
        for index in ids:
            if type(index) is not int or not 0 <= index < episode_count:
                errors.append(f"{name}: invalid episode ID")
            elif index in seen:
                errors.append(f"{name}: repeated or cross-split episode ID {index}")
            else:
                seen.add(index)
    if seen != set(range(episode_count)):
        errors.append("split does not cover every source episode")
    return {"status": "invalid" if errors else "structurally_valid",
            "episode_disjoint_verified": not errors, "errors": errors,
            "manifest_sha256": sha256_file(path), "source_group_independence_verified": False}


def audit_hdf5(path: Path, *, frameskip: int = 5, num_steps: int = 4,
               split_manifest: Path | None = None, full_hash: bool = False,
               samples: int = 8) -> dict:
    import h5py
    import numpy as np
    if frameskip < 1 or num_steps < 1 or not 1 <= samples <= 64:
        raise ValueError("positive frameskip/num_steps and 1..64 samples required")
    try:
        import hdf5plugin  # noqa: F401 - register optional dataset codecs
    except ImportError:
        pass
    report = {"filename": path.name, "file_bytes": path.stat().st_size,
              "sha256": sha256_file(path) if full_hash else None,
              "full_hash_computed": full_hash, "full_payload_scanned": False,
              "errors": [], "columns": {}, "upstream_schema_valid": False,
              "scientific_split_ready": False}
    required = {"ep_len", "ep_offset", "pixels", "action", "proprio", "state"}
    with h5py.File(path, "r") as source:
        for key in source.keys():
            link = source.get(key, getlink=True)
            if not isinstance(link, h5py.HardLink):
                report["errors"].append(f"unsupported HDF5 link: {key}")
        if report["errors"]:
            return report
        missing = required - set(source.keys())
        if missing:
            report["errors"].append("missing fields: " + ", ".join(sorted(missing)))
            return report
        if any(not isinstance(source[k], h5py.Dataset) for k in required):
            report["errors"].append("required fields must be root datasets")
            return report
        if source["ep_len"].size > 1_000_000 or source["ep_offset"].size > 1_000_000:
            report["errors"].append("episode metadata exceeds bounded audit limit")
            return report
        pixels = source["pixels"]
        if pixels.ndim != 4 or pixels.shape[-1] not in (1, 3) or pixels.dtype != np.uint8:
            report["errors"].append("expected uint8 pixels [rows,height,width,channels]")
            return report
        rows = pixels.shape[0]
        lengths, offsets = source["ep_len"][:], source["ep_offset"][:]
        report["errors"].extend(validate_episode_metadata(lengths, offsets, rows))
        if report["errors"]:
            return report
        report.update(episode_count=len(lengths), stored_rows=rows,
                      episode_length_min=int(lengths.min()), episode_length_max=int(lengths.max()),
                      episode_metadata_sha256=hashlib.sha256(
                          np.asarray(lengths, dtype="<i8").tobytes() +
                          np.asarray(offsets, dtype="<i8").tobytes()).hexdigest())
        sample_indices = np.unique(np.linspace(0, rows - 1, min(rows, samples), dtype=int))
        logical_bytes = 0
        for key in sorted(required - {"ep_len", "ep_offset"}):
            dataset = source[key]
            if dataset.ndim < 1 or dataset.shape[0] != rows:
                report["errors"].append(f"{key}: row count mismatch")
                continue
            if dataset.dtype.kind not in "buif":
                report["errors"].append(f"{key}: nonnumeric dtype")
                continue
            column = {"shape": list(dataset.shape), "dtype": str(dataset.dtype),
                      "chunks": dataset.chunks, "compression": dataset.compression,
                      "logical_bytes": int(math.prod(dataset.shape) * dataset.dtype.itemsize),
                      "sample_indices": sample_indices.tolist()}
            creation = dataset.id.get_create_plist()
            column['filters'] = []
            for filter_index in range(creation.get_nfilters()):
                filter_id, flags, values, name = creation.get_filter(filter_index)
                column['filters'].append({'id': filter_id, 'flags': flags,
                    'values': list(values), 'name': name.decode(errors='replace')})
            logical_bytes += column["logical_bytes"]
            sample_bytes = math.prod(dataset.shape[1:]) * len(sample_indices) * dataset.dtype.itemsize
            if sample_bytes > 32 << 20:
                column["sample_status"] = "skipped_size_limit"
            else:
                try:
                    values = dataset[sample_indices]
                    column["sample_status"] = "read"
                    column["sample_sha256"] = hashlib.sha256(values.tobytes()).hexdigest()
                    column["sample_nan_count"] = int(np.isnan(values).sum())
                    column["sample_inf_count"] = int(np.isinf(values).sum())
                    finite = values[np.isfinite(values)]
                    column["sample_range"] = [float(finite.min()), float(finite.max())] if finite.size else None
                    if column["sample_inf_count"]:
                        report["errors"].append(f"{key}: sampled infinity")
                except (OSError, ValueError) as exc:
                    column["sample_status"] = "decode_failed"
                    column["error_type"] = type(exc).__name__
                    report["errors"].append(f"{key}: decode failed; inspect optional HDF5 filter availability")
            report["columns"][key] = column
        span = frameskip * num_steps
        report["upstream_window_contract"] = {
            "frameskip": frameskip, "num_steps": num_steps, "raw_span": span,
            "clip_count": sum(max(0, int(n) - span + 1) for n in lengths),
            "observation_row_offsets": list(range(0, span, frameskip)),
            "action_mode": "retain all raw actions and reshape [num_steps, frameskip * action_dim]",
            "normalization_scope": "upstream fits numeric statistics before clip-level train/val split",
        }
        report["known_numeric_column_logical_bytes"] = logical_bytes
        report["split"] = audit_split(split_manifest, len(lengths))
        report["upstream_schema_valid"] = not report["errors"]
        # Structural episode disjointness alone cannot prove source-group or test independence.
        report["scientific_split_ready"] = False
    return report


def audit_source(source: Path, recipe: str = "hdf5") -> dict:
    records, errors = [], []
    root = source.resolve()
    for relative, expected in SOURCE_HASHES[recipe].items():
        path = root / relative
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
            actual = None
        else:
            actual = sha256_file(path)
        records.append({"path": relative, "sha256": actual, "expected_sha256": expected})
        if actual != expected:
            errors.append(relative)
    return {"recipe": recipe, "commit": PINS[recipe], "license": "MIT",
            "source_url": "https://github.com/lucas-maes/le-wm/tree/" + PINS[recipe],
            "verified_recipe_files": not errors, "mismatches": errors, "files": records,
            "whole_tree_verified": False, "dependency_runtime_compatible": None}


def prepare_commands(source: Path, cache: Path, *, recipe: str = "hdf5") -> dict:
    """Return argument arrays only. No shell parsing or command execution."""
    return {"executed": False, "cwd": str(source),
            "environment": {"STABLEWM_HOME": str(cache), "WANDB_MODE": "offline"},
            "upstream_train_argv": ["python", "train.py", "data=pusht"],
            "bounded_smoke_argv": ["python", "train.py", "data=pusht", "subdir=fidelity-smoke-UNIQUE",
                                   "wandb.enabled=false", "trainer.devices=1", "trainer.max_epochs=1",
                                   "+trainer.max_steps=2", "+trainer.limit_val_batches=1"],
            "config_inspection_argv": ["python", "train.py", "data=pusht", "subdir=fidelity-config-inspection",
                                       "--cfg", "job", "--resolve"],
            "upstream_eval_argv": ["python", "eval.py", "--config-name=pusht.yaml", "policy=PINNED_MODEL_REFERENCE"],
            "recipe": recipe, "training_ready": False,
            "blockers": ["resolve dependency imports/API and dataset audit",
                         "replace UNIQUE/reference placeholders and bind a bounded run budget",
                         "upstream clip split/full-data normalization is not group-held-out validation",
                         "validate source checkpoint callbacks and remote safetensors/trainer-state export",
                         "separate upstream metric reproduction from leakage-controlled research adaptation"]}


def compare_sigreg(source: Path) -> dict:
    """Execute only the SHA-pinned official module; CPU operator comparison, no training."""
    module_path = source / "module.py"
    if sha256_file(module_path) != COMMON_HASHES["module.py"]:
        raise ValueError("refusing to import module without the pinned official SHA256")
    import torch
    # Direct script execution must compare this checkout even without editable installation.
    checkout_source = str(Path(__file__).resolve().parents[1] / "src")
    if checkout_source not in sys.path:
        sys.path.insert(0, checkout_source)
    from aistheion.models.predictive import sigreg
    spec = importlib.util.spec_from_file_location("_verified_lewm_reference", module_path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        x = torch.randn(8, 3, 12, requires_grad=True)
        target = x.detach().clone().requires_grad_(True)
        torch.manual_seed(73)
        expected = reference.SIGReg(knots=7, num_proj=32)(target.transpose(0, 1))
        grad_ref, = torch.autograd.grad(expected, target)
        torch.manual_seed(73)
        actual = sigreg(x, knots=7, projections=32)
        grad_actual, = torch.autograd.grad(actual, x)
    return {"scope": "CPU FP32 SIGReg operator and gradient; not full architecture/training reproduction",
            "value_abs_error": float((actual - expected).detach().abs()),
            "gradient_max_abs_error": float((grad_actual - grad_ref).abs().max()),
            "passed": bool(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6) and
                           torch.allclose(grad_actual, grad_ref, atol=1e-6, rtol=1e-6))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--hdf5", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--recipe", choices=sorted(PINS), default="hdf5")
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--full-hash", action="store_true", help="read the entire provided archive/HDF5 for SHA256")
    parser.add_argument("--reference-check", action="store_true", help="CPU comparison against verified official SIGReg module")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if not any((args.archive, args.hdf5, args.source_dir)):
        parser.error("provide at least one archive, HDF5 or source directory")
    if args.reference_check and not args.source_dir:
        parser.error("--reference-check requires --source-dir")
    if args.split_manifest and not args.hdf5:
        parser.error("--split-manifest requires --hdf5")
    if args.report.exists():
        parser.error("report already exists; use a new evidence filename")
    report = {"schema_version": 1, "scientific_reproduction_complete": False,
              "dataset_source": {"repo": "quentinll/lewm-pusht", "revision": DATASET_REVISION,
                                 "filename": DATASET_FILE, "license_card": "MIT",
                                 "expected_compressed_bytes": DATASET_COMPRESSED_BYTES,
                                 "expected_compressed_sha256": DATASET_SHA256,
                                 "header_declared_decompressed_bytes": DATASET_DECLARED_BYTES,
                                 "actual_download_verified": False}}
    if args.archive:
        report["archive"] = audit_archive(args.archive, full_hash=args.full_hash)
        report["dataset_source"]["actual_download_verified"] = (
            report["archive"]["pinned_artifact_identity_matches"] is True)
    if args.hdf5:
        report["hdf5"] = audit_hdf5(args.hdf5, full_hash=args.full_hash, split_manifest=args.split_manifest)
    if args.source_dir:
        report["source"] = audit_source(args.source_dir, args.recipe)
        if args.cache_dir:
            report["commands"] = prepare_commands(args.source_dir, args.cache_dir, recipe=args.recipe)
        if args.reference_check:
            report["reference_check"] = compare_sigreg(args.source_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    invalid = (report.get("hdf5", {}).get("errors") or
               report.get("source", {}).get("mismatches") or
               report.get("archive", {}).get("pinned_artifact_identity_matches") is False or
               report.get("reference_check", {}).get("passed") is False or
               report.get("hdf5", {}).get("split", {}).get("status") == "invalid")
    print(json.dumps({"report": str(args.report), "audit_errors": bool(invalid),
                      "scientific_reproduction_complete": False}))
    return 2 if invalid else 0


if __name__ == "__main__":
    sys.exit(main())
