"""Versioned episode contract; splits precede windows and normalization.

This module never forwards auxiliary/private NPZ arrays to the learner.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

import numpy as np
import torch
from torch.utils.data import Dataset

SCHEMA_VERSION = "sensorimotor.episode.v1"
ARRAY_KEYS = ("rgb", "proprio", "actions", "timestamps", "terminated", "truncated")
SPLITS = {"train", "dev", "test"}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_manifest_hash(manifest: dict[str, Any]) -> str:
    payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    """Create exclusively, preserving existing artifacts."""
    path = Path(path)
    manifest = dict(manifest)
    manifest["manifest_sha256"] = canonical_manifest_hash(manifest)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return path


def _episode_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        raise ValueError("episode path must be a relative POSIX path")
    parsed = PurePosixPath(relative)
    if parsed.is_absolute() or ".." in parsed.parts or parsed.suffix != ".npz":
        raise ValueError("episode path escapes root or is not .npz")
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("episode path resolves outside manifest directory")
    return result


def _sha(value: Any, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{field} must be a lowercase SHA256")


def load_manifest(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
    for key in ("dataset_id", "source_url", "source_revision", "license"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise ValueError(f"manifest requires nonempty {key}")
    if manifest.get("evidence_tier") not in {"engineering_fixture", "public_data"}:
        raise ValueError("unsupported evidence_tier")
    _sha(manifest.get("manifest_sha256"), "manifest_sha256")
    if canonical_manifest_hash(manifest) != manifest["manifest_sha256"]:
        raise ValueError("manifest canonical SHA256 mismatch")
    records = manifest.get("episodes")
    if not isinstance(records, list) or not records:
        raise ValueError("episodes must be a nonempty list")
    ids, paths, groups = set(), set(), {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("episode record must be an object")
        for key in ("episode_id", "group_id", "path"):
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError(f"episode requires nonempty {key}")
        if record.get("split") not in SPLITS:
            raise ValueError("split must be train/dev/test")
        if type(record.get("length")) is not int or record["length"] < 1:
            raise ValueError("episode length must be a positive integer")
        _sha(record.get("sha256"), "episode sha256")
        resolved = _episode_path(path.parent, record["path"])
        if record["episode_id"] in ids or resolved in paths:
            raise ValueError("duplicate episode_id or resolved episode path")
        ids.add(record["episode_id"])
        paths.add(resolved)
        previous = groups.setdefault(record["group_id"], record["split"])
        if previous != record["split"]:
            raise ValueError(f"group leakage: {record['group_id']}")
    return manifest


def load_episode(path: str | Path | BinaryIO, expected_length: int | None = None) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        missing = set(ARRAY_KEYS) - set(archive.files)
        if missing:
            raise ValueError(f"missing arrays: {sorted(missing)}")
        # Deliberate allowlist: targets, goals, hidden state and metadata are excluded.
        arrays = {key: archive[key] for key in ARRAY_KEYS}
    actions, rgb, proprio = arrays["actions"], arrays["rgb"], arrays["proprio"]
    if actions.dtype != np.float32 or actions.ndim != 2 or min(actions.shape) < 1:
        raise ValueError("actions must be float32 [T,A], T/A positive")
    length = len(actions)
    if expected_length is not None and expected_length != length:
        raise ValueError("manifest length differs from actions")
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[0] != length + 1 or rgb.shape[1] != 3 or min(rgb.shape[2:]) < 1:
        raise ValueError("rgb must be uint8 [T+1,3,H,W]")
    if proprio.dtype != np.float32 or proprio.ndim != 2 or proprio.shape[0] != length + 1 or proprio.shape[1] < 1:
        raise ValueError("proprio must be float32 [T+1,P]")
    timestamps = arrays["timestamps"]
    if timestamps.dtype != np.float64 or timestamps.shape != (length + 1,) or not np.all(np.isfinite(timestamps)) or not np.all(np.diff(timestamps) > 0):
        raise ValueError("timestamps must be finite float64 [T+1] and strictly increasing")
    if not np.all(np.isfinite(actions)) or not np.all(np.isfinite(proprio)):
        raise ValueError("actions/proprio contain NaN or infinity")
    for key in ("terminated", "truncated"):
        if arrays[key].dtype != np.bool_ or arrays[key].shape != (length,):
            raise ValueError(f"{key} must be bool [T]")
        if np.any(arrays[key][:-1]):
            raise ValueError(f"{key} occurs before episode end")
    if np.any(arrays["terminated"] & arrays["truncated"]):
        raise ValueError("terminated and truncated must be mutually exclusive in v1")
    return arrays


class _EpisodeCache:
    """Per-dataset LRU of immutable raw arrays; no prefetch or tensor caching.

    The byte bound covers resident NumPy array buffers, not Python metadata/RSS.
    Misses verify the exact compressed bytes that are subsequently decoded.
    Hits intentionally retain the already verified immutable snapshot: callers
    must not mutate a dataset's source files during an experiment.
    """

    def __init__(self, max_bytes: int):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("cache_max_bytes must be a nonnegative integer")
        self.max_bytes = max_bytes
        self._entries = OrderedDict()
        self._stats = {"resident_bytes": 0, "hits": 0, "misses": 0, "loads": 0,
                       "evictions": 0, "oversize_bypasses": 0, "disabled_bypasses": 0,
                       "bytes_loaded": 0, "last_loaded_bytes": 0, "max_loaded_bytes": 0}

    @property
    def stats(self):
        return {"max_bytes": self.max_bytes, "entries": len(self._entries), **self._stats}

    def get(self, path: Path, record: dict[str, Any]):
        key = (str(path), record["sha256"], record["length"])
        if key in self._entries:
            self._stats["hits"] += 1
            self._entries.move_to_end(key)
            return self._entries[key]
        self._stats["misses"] += 1
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError("episode file SHA256 mismatch on cache miss")
        arrays = load_episode(BytesIO(raw), record["length"])
        size = sum(value.nbytes for value in arrays.values())
        for value in arrays.values():
            value.flags.writeable = False
        self._stats["loads"] += 1
        self._stats["bytes_loaded"] += size
        self._stats["last_loaded_bytes"] = size
        self._stats["max_loaded_bytes"] = max(self._stats["max_loaded_bytes"], size)
        if self.max_bytes == 0:
            self._stats["disabled_bypasses"] += 1
        elif size > self.max_bytes:
            self._stats["oversize_bypasses"] += 1
        else:
            while self._stats["resident_bytes"] + size > self.max_bytes:
                _, removed = self._entries.popitem(last=False)
                self._stats["resident_bytes"] -= sum(value.nbytes for value in removed.values())
                self._stats["evictions"] += 1
            self._entries[key] = arrays
            self._stats["resident_bytes"] += size
        return arrays


RGB_TRANSPORTS = ("float32", "uint8")


def _check_rgb_transport(value: str) -> str:
    if value not in RGB_TRANSPORTS:
        raise ValueError("rgb_transport must be float32 or uint8")
    return value


def materialize_rgb(batch: dict[str, Any]) -> dict[str, Any]:
    """Convert a uint8-transported image batch to the model's float32 [0, 1] images, in place.

    The loader may carry images as the stored uint8 bytes (a quarter of the host
    memory traffic and of the host-to-device transfer of float32 images); the
    division by 255 after the transfer produces the same float32 values as the
    float32 transport's division on the host, so the trained model sees identical
    inputs whichever transport the loader used. Float32 batches pass through.
    """
    rgb = batch.get("rgb")
    if torch.is_tensor(rgb) and rgb.dtype == torch.uint8:
        batch["rgb"] = rgb.to(torch.float32) / 255.0
    return batch


def _content_hash(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    # File container timestamps/compression cannot hide duplicated learning content.
    # Absolute timestamps and done flags do not distinguish duplicate trajectories.
    for key in ("rgb", "proprio", "actions"):
        array = np.ascontiguousarray(arrays[key])
        digest.update(json.dumps([key, array.dtype.str, array.shape]).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def audit_manifest(manifest_path: str | Path) -> dict[str, Any]:
    path = Path(manifest_path)
    report: dict[str, Any] = {"valid": False, "errors": [], "warnings": [], "episodes": [], "split_counts": {split: 0 for split in sorted(SPLITS)}}
    try:
        manifest = load_manifest(path)
    except (ValueError, TypeError, OSError, KeyError) as exc:
        report["errors"].append(str(exc))
        return report
    report.update(dataset_id=manifest["dataset_id"], evidence_tier=manifest["evidence_tier"], manifest_sha256=manifest["manifest_sha256"])
    seen_files, seen_content, dimensions = {}, {}, None
    for record in manifest["episodes"]:
        try:
            episode_path = _episode_path(path.parent, record["path"])
            actual_hash = file_sha256(episode_path)
            if actual_hash != record["sha256"]:
                raise ValueError("file SHA256 mismatch")
            arrays = load_episode(episode_path, record["length"])
            current_dimensions = (arrays["rgb"].shape[1:], arrays["proprio"].shape[1], arrays["actions"].shape[1])
            if dimensions is not None and current_dimensions != dimensions:
                raise ValueError("inconsistent RGB/proprio/action dimensions across episodes")
            dimensions = current_dimensions
            content_hash = _content_hash(arrays)
            for registry, digest, label in ((seen_files, actual_hash, "file"), (seen_content, content_hash, "content")):
                previous = registry.setdefault(digest, (record["split"], record["episode_id"]))
                if previous[0] != record["split"]:
                    raise ValueError(f"{label} duplicate leakage across splits: {previous[1]}")
                if previous[1] != record["episode_id"]:
                    report["warnings"].append(f"within-split {label} duplicate: {previous[1]}, {record['episode_id']}")
            report["split_counts"][record["split"]] += 1
            report["episodes"].append({"episode_id": record["episode_id"], "split": record["split"], "transitions": record["length"], "content_sha256": content_hash})
        except (ValueError, TypeError, OSError, KeyError) as exc:
            report["errors"].append(f"{record['episode_id']}: {exc}")
    if report["split_counts"]["train"] == 0:
        report["errors"].append("at least one valid training episode is required")
    for split in ("dev", "test"):
        if report["split_counts"][split] == 0:
            report["warnings"].append(f"no {split} episodes; corresponding scientific evaluation unavailable")
    report["valid"] = not report["errors"]
    return report


def train_normalization(manifest_path: str | Path, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Population moments, streaming over training episodes only, before windowing."""
    path = Path(manifest_path)
    manifest = manifest or load_manifest(path)
    moments: dict[str, list[Any]] = {}
    for record in manifest["episodes"]:
        if record["split"] != "train":
            continue
        episode = load_episode(_episode_path(path.parent, record["path"]), record["length"])
        for key in ("proprio", "actions"):
            values = episode[key].astype(np.float64)
            n = len(values)
            mean = values.mean(axis=0)
            m2 = np.square(values - mean).sum(axis=0)
            if key not in moments:
                moments[key] = [n, mean, m2]
            else:
                count, old_mean, old_m2 = moments[key]
                delta = mean - old_mean
                total = count + n
                moments[key] = [total, old_mean + delta * n / total, old_m2 + m2 + delta**2 * count * n / total]
    if not moments:
        raise ValueError("training split is empty; cannot normalize")
    result: dict[str, Any] = {"source_split": "train", "manifest_sha256": manifest["manifest_sha256"], "method": "population_std_floor_1e-6"}
    for key, (count, mean, m2) in moments.items():
        result[key] = {"count": count, "mean": mean.tolist(), "std": np.maximum(np.sqrt(m2 / count), 1e-6).tolist()}
    return result


class WindowDataset(Dataset):
    """Fixed windows with action[t] mapping observation[t] to observation[t+1]."""

    def __init__(self, manifest_path: str | Path, split: str, context_length: int, normalize: bool = True, stride: int | None = None, *, cache_max_bytes: int = 0, rgb_transport: str = "float32"):
        self._episode_cache = _EpisodeCache(cache_max_bytes)
        self.rgb_transport = _check_rgb_transport(rgb_transport)
        self.path = Path(manifest_path)
        report = audit_manifest(self.path)
        if not report["valid"]:
            raise ValueError("manifest audit failed: " + "; ".join(report["errors"]))
        self.manifest = load_manifest(self.path)
        if split not in SPLITS or type(context_length) is not int or context_length < 1:
            raise ValueError("invalid split/context_length")
        stride = context_length if stride is None else stride
        if type(stride) is not int or stride < 1:
            raise ValueError("stride must be a positive integer")
        self.context_length, self.split, self.normalize = context_length, split, normalize
        self.manifest_hash = self.manifest["manifest_sha256"]
        self.normalization = train_normalization(self.path, self.manifest)
        self.windows = [(record, start) for record in self.manifest["episodes"] if record["split"] == split for start in range(0, record["length"] - context_length + 1, stride)]
        if not self.windows:
            raise ValueError(f"no complete {context_length}-transition windows in {split}")
        first = load_episode(_episode_path(self.path.parent, self.windows[0][0]["path"]))
        self.action_dim, self.proprio_dim = first["actions"].shape[-1], first["proprio"].shape[-1]

    def __len__(self) -> int:
        return len(self.windows)

    @property
    def cache_stats(self):
        """Snapshot counters for requested samples, excluding initial audit/stats."""
        return self._episode_cache.stats

    def __getitem__(self, index: int) -> dict[str, Any]:
        record, start = self.windows[index]
        arrays = self._episode_cache.get(_episode_path(self.path.parent, record["path"]), record)
        stop = start + self.context_length
        result: dict[str, Any] = {}
        for key in ARRAY_KEYS:
            end = stop + 1 if key in {"rgb", "proprio", "timestamps"} else stop
            value = arrays[key][start:end].copy()
            if key == "rgb":
                value = value if self.rgb_transport == "uint8" else value.astype(np.float32) / 255.0
            elif key in {"proprio", "actions"} and self.normalize:
                stats = self.normalization[key]
                value = (value - np.asarray(stats["mean"], dtype=np.float32)) / np.asarray(stats["std"], dtype=np.float32)
            result[key] = torch.from_numpy(np.ascontiguousarray(value))
        result.update(episode_id=record["episode_id"], start_index=start)
        return result


class ResetEpisodeDataset(Dataset):
    """Complete reset-origin histories with explicitly masked right padding.

    The caller supplies a fixed transition cap and the scripted prefix length.
    No episode is truncated or converted into a window that could omit a cue.
    Policy and prediction losses start at the first freely chosen action; prefix
    observations/actions remain available as causal history. Metadata is never
    added to the observation tensors. Statistics are fit on train episodes only.
    """

    def __init__(self, manifest_path: str | Path, split: str, context_length: int,
                 *, prefix_steps: int, normalize: bool = False,
                 normalize_proprio: bool | None = None,
                 normalize_actions: bool | None = None, cache_max_bytes: int = 0,
                 rgb_transport: str = "float32", cue_labels: dict[str, int] | None = None, pair_ids: dict[str, str] | None = None):
        self._episode_cache = _EpisodeCache(cache_max_bytes)
        self.rgb_transport = _check_rgb_transport(rgb_transport)
        self.cue_labels = None if cue_labels is None else {str(k): int(v) for k, v in cue_labels.items()}
        self.pair_ids = None if pair_ids is None else {str(k): str(v) for k, v in pair_ids.items()}
        if split not in SPLITS or type(context_length) is not int or context_length < 1:
            raise ValueError("invalid split/context_length")
        if type(prefix_steps) is not int or not 0 <= prefix_steps < context_length:
            raise ValueError("prefix_steps must be a nonnegative integer below context_length")
        if type(normalize) is not bool or any(value is not None and type(value) is not bool
                                              for value in (normalize_proprio, normalize_actions)):
            raise ValueError("normalization flags must be boolean, with optional per-modality overrides")
        self.path = Path(manifest_path)
        report = audit_manifest(self.path)
        if not report["valid"]:
            raise ValueError("manifest audit failed: " + "; ".join(report["errors"]))
        self.manifest = load_manifest(self.path)
        self.manifest_hash = self.manifest["manifest_sha256"]
        self.context_length, self.prefix_steps = context_length, prefix_steps
        self.split, self.normalize = split, normalize
        self.normalize_proprio = normalize if normalize_proprio is None else normalize_proprio
        self.normalize_actions = normalize if normalize_actions is None else normalize_actions
        self.normalization = train_normalization(self.path, self.manifest)
        self.windows = [(record, 0) for record in self.manifest["episodes"] if record["split"] == split]
        if not self.windows:
            raise ValueError(f"no complete episodes in {split}")
        if any(record["length"] > context_length for record, _ in self.windows):
            raise ValueError("complete episode exceeds context_length; reset-origin histories cannot be truncated")
        if any(record["length"] <= prefix_steps for record, _ in self.windows):
            raise ValueError("every episode must contain a post-prefix action target")
        if self.cue_labels is not None:
            missing = [record["episode_id"] for record, _ in self.windows if record["episode_id"] not in self.cue_labels]
            if missing:
                raise ValueError(f"cue labels missing for {len(missing)} episodes of the split")
        self.pairs = None
        if self.pair_ids is not None:
            if self.cue_labels is None:
                raise ValueError("pair_ids need cue_labels (the two sides of a pair are ordered by their cue index)")
            groups: dict[str, list] = {}
            for record, start in self.windows:
                if record["episode_id"] not in self.pair_ids:
                    raise ValueError(f"pair id missing for episode {record['episode_id']}")
                groups.setdefault(self.pair_ids[record["episode_id"]], []).append((record, start))
            ordered = []
            for pair_id in sorted(groups):
                members = sorted(groups[pair_id], key=lambda item: self.cue_labels[item[0]["episode_id"]])
                if len(members) != 2 or [self.cue_labels[m[0]["episode_id"]] for m in members] != [0, 1]:
                    raise ValueError(f"pair {pair_id} must hold exactly one episode per cue index (0 and 1) in the split")
                ordered.extend(members)
            # the two sides of every pair are adjacent rows (cue index 0 then 1) so that sequential and paired batches keep pairs whole
            self.windows = ordered
            self.pairs = [(2 * k, 2 * k + 1) for k in range(len(ordered) // 2)]
        first = load_episode(_episode_path(self.path.parent, self.windows[0][0]["path"]))
        self.action_dim, self.proprio_dim = first["actions"].shape[-1], first["proprio"].shape[-1]
        self.training_contract = {
            "mode": "reset_episode", "version": 1, "context_length": context_length,
            "prefix_steps": prefix_steps, "history_origin": "episode_reset",
            "truncation": "reject", "padding": "right_zero_after_preprocessing",
            "policy_loss": "post_prefix_valid_transitions",
            "prediction_loss": "post_prefix_valid_transitions",
            "sigreg": "common_valid_observation_times_across_batch",
            "previous_actions": "zero_at_reset_then_executed_action_shift",
            "normalize_proprio": self.normalize_proprio,
            "normalize_actions": self.normalize_actions,
            "cue_labels": self.cue_labels is not None,
            "paired_windows": self.pair_ids is not None,
        }

    def __len__(self):
        return len(self.windows)

    @property
    def cache_stats(self):
        """Snapshot counters for requested samples, excluding initial audit/stats."""
        return self._episode_cache.stats

    def __getitem__(self, index):
        record, start = self.windows[index]
        arrays = self._episode_cache.get(_episode_path(self.path.parent, record["path"]), record)
        length = record["length"]
        result = {}
        for key in ARRAY_KEYS:
            value = arrays[key]
            if key == "rgb":
                value = value if self.rgb_transport == "uint8" else value.astype(np.float32) / 255.0
            elif ((key == "proprio" and self.normalize_proprio)
                  or (key == "actions" and self.normalize_actions)):
                stats = self.normalization[key]
                value = ((value - np.asarray(stats["mean"], dtype=np.float32))
                         / np.asarray(stats["std"], dtype=np.float32))
            padded_length = self.context_length + int(key in {"rgb", "proprio", "timestamps"})
            padded = np.zeros((padded_length, *value.shape[1:]), dtype=value.dtype)
            padded[:len(value)] = value
            result[key] = torch.from_numpy(padded)
        steps = torch.arange(self.context_length)
        result["transition_mask"] = steps < length
        result["observation_mask"] = torch.arange(self.context_length + 1) <= length
        result["policy_loss_mask"] = (steps >= self.prefix_steps) & result["transition_mask"]
        result["prediction_loss_mask"] = result["policy_loss_mask"].clone()
        if self.cue_labels is not None:
            result["cue_index"] = torch.tensor(self.cue_labels[record["episode_id"]], dtype=torch.int64)
        if self.pair_ids is not None:
            result["pair_id"] = self.pair_ids[record["episode_id"]]
        result.update(episode_id=record["episode_id"], start_index=start, valid_length=length)
        return result


def inspect_libero_hdf5(path: str | Path) -> dict[str, Any]:
    """Read dataset shapes only; no download and no license inference."""
    import h5py

    path = Path(path)
    report: dict[str, Any] = {"file_name": path.name, "sha256": file_sha256(path), "datasets": {}}
    with h5py.File(path, "r") as handle:
        def visitor(name: str, item: Any) -> None:
            if isinstance(item, h5py.Dataset):
                report["datasets"][name] = {"shape": list(item.shape), "dtype": str(item.dtype)}
        handle.visititems(visitor)
    return report


def convert_libero_hdf5(source_path: str | Path, output_dir: str | Path, *, split_map: dict[str, dict[str, str]], source_url: str, source_revision: str, license: str, dt: float, rgb_key: str = "agentview_rgb", proprio_keys: tuple[str, ...] = ("robot0_joint_pos", "robot0_gripper_qpos"), license_notes: str = "User supplied; verify dataset and code licenses separately.", evidence_tier: str = "public_data") -> Path:
    """Conservative local LIBERO/robomimic conversion; obs T drops last action.

    The caller supplies groups/splits, acquisition provenance, license statement,
    and control period. Missing final observations are never fabricated.
    """
    import h5py

    source_path, output_dir = Path(source_path), Path(output_dir)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be explicitly supplied, finite, and positive")
    if evidence_tier not in {"engineering_fixture", "public_data"}:
        raise ValueError("unsupported evidence_tier")
    for name, value in (("source_url", source_url), ("source_revision", source_revision), ("license", license)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"explicit {name} is required")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("conversion output directory must be new or empty")
    prepared = []
    with h5py.File(source_path, "r") as handle:
        if "data" not in handle:
            raise ValueError("expected HDF5 data/demo_*/obs hierarchy")
        demos = sorted(name for name in handle["data"] if isinstance(handle["data"][name], h5py.Group))
        if not demos or set(demos) != set(split_map):
            raise ValueError("split_map must cover exactly all HDF5 demo groups")
        for demo_name in demos:
            mapping = split_map[demo_name]
            if mapping.get("split") not in SPLITS or not mapping.get("group_id"):
                raise ValueError("every demo needs an explicit group_id and split")
            demo = handle["data"][demo_name]
            actions = np.asarray(demo["actions"], dtype=np.float32)
            rgb = np.asarray(demo[f"obs/{rgb_key}"])
            if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3:
                raise ValueError("LIBERO RGB must be uint8 [N,H,W,3]; implicit scaling is prohibited")
            proprio_parts = [np.asarray(demo[f"obs/{key}"], dtype=np.float32) for key in proprio_keys]
            if any(part.ndim != 2 or len(part) != len(rgb) for part in proprio_parts):
                raise ValueError("proprio/RGB observation lengths must match")
            if len(rgb) not in {len(actions), len(actions) + 1}:
                raise ValueError("observations must have T or T+1 entries for T actions")
            dropped = int(len(rgb) == len(actions))
            length = len(actions) - dropped
            if length < 1:
                raise ValueError("no valid transitions after final-observation check")
            terminated = np.zeros(length, dtype=np.bool_)
            if "dones" in demo:
                dones = np.asarray(demo["dones"])
                if dones.shape not in {(len(actions),), (len(actions), 1)} or not np.all(np.isin(dones, [0, 1])):
                    raise ValueError("dones must be binary [T] or [T,1]")
                terminated = dones.reshape(-1)[:length].astype(np.bool_)
            truncated = np.zeros(length, dtype=np.bool_)
            truncated[-1] = not terminated[-1]
            arrays = {"rgb": np.ascontiguousarray(rgb[:length + 1].transpose(0, 3, 1, 2)), "proprio": np.concatenate(proprio_parts, axis=1)[:length + 1], "actions": actions[:length], "timestamps": np.arange(length + 1, dtype=np.float64) * dt, "terminated": terminated, "truncated": truncated}
            if np.any(terminated[:-1]):
                raise ValueError(f"{demo_name}: done before end; segment source episodes explicitly")
            prepared.append((demo_name, mapping, arrays, dropped))
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes = []
    for index, (demo_name, mapping, arrays, dropped) in enumerate(prepared):
        name = f"episode_{index:06d}.npz"
        episode_path = output_dir / name
        with episode_path.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
        load_episode(episode_path)
        episodes.append({"path": name, "sha256": file_sha256(episode_path), "episode_id": demo_name, "group_id": mapping["group_id"], "split": mapping["split"], "length": len(arrays["actions"]), "source_demo": demo_name, "dropped_last_transitions_missing_final_observation": dropped})
    manifest = {"schema_version": SCHEMA_VERSION, "dataset_id": f"libero-local-{file_sha256(source_path)[:12]}", "source_url": source_url, "source_revision": source_revision, "license": license, "license_notes": license_notes, "evidence_tier": evidence_tier, "source_file_sha256": file_sha256(source_path), "timestamp_provenance": {"kind": "synthetic_control_clock", "dt_seconds": dt, "source": "explicit converter argument; not measured acquisition timestamps"}, "conversion": {"rgb_key": rgb_key, "proprio_keys": list(proprio_keys), "missing_final_observation_policy": "drop_last_transition_and_record"}, "episodes": episodes}
    result = write_manifest(output_dir / "manifest.json", manifest)
    audit = audit_manifest(result)
    if not audit["valid"]:
        raise ValueError("converted manifest failed audit: " + "; ".join(audit["errors"]))
    return result
