"""Inspect pinned public LeRobot PushT and export conservative episode NPZs.

No network calls. Run after explicit acquisition; source files are never changed.
This internal episode split is not the official PushT benchmark evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import cv2
import numpy as np
import pyarrow
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.data import SCHEMA_VERSION, audit_manifest, file_sha256, load_episode, write_manifest

REVISION = "7628202a2180972f291ba1bc6723834921e72c19"
SOURCE_URL = f"https://huggingface.co/datasets/lerobot/pusht/tree/{REVISION}"
EXPECTED = {
    "data/chunk-000/file-000.parquet": "9abc0431f12d10c33b5b37b1bf1e6e557c8ae1c8c29fb86658969e48fcbbbf01",
    "videos/observation.image/chunk-000/file-000.mp4": "f58d11857651dad5983c021b56a50a68a6ce19068834c1fb5cac099219fb3a78",
    "meta/episodes/chunk-000/file-000.parquet": "bc1226f33d3d1635ec1954f9942073709be8e106fde5f4f16b9d52edc4e0ebc4",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def rank_splits(episode_ids: list[int]) -> dict[int, str]:
    """Assign full episodes by hash rank before windows; no outcome stratification."""
    require(len(episode_ids) >= 6, "at least six episodes required for three internal splits")
    ordered = sorted(episode_ids, key=lambda value: hashlib.sha256(f"pusht-episode-v1:{value}".encode()).hexdigest())
    train_end, dev_end = int(len(ordered) * 0.7), int(len(ordered) * 0.85)
    return {value: "train" if i < train_end else "dev" if i < dev_end else "test" for i, value in enumerate(ordered)}


def convert(source: Path, output: Path, report_path: Path, count: int, image_size: int, decoder: str = 'opencv') -> dict:
    require(image_size >= 16, "image size must be at least 16")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("output must be a new or empty directory")
    if report_path.exists():
        raise FileExistsError("report already exists; choose a versioned new path")
    fingerprints = {}
    for relative, expected in EXPECTED.items():
        actual = file_sha256(source / relative)
        require(actual == expected, f"source SHA256 mismatch: {relative}")
        fingerprints[relative] = {"sha256": actual, "bytes": (source / relative).stat().st_size}
    for relative in ("meta/info.json", "README.md", "gym_pusht_source.py", "gym_pusht_source_provenance.json"):
        fingerprints[relative] = {"sha256": file_sha256(source / relative), "bytes": (source / relative).stat().st_size}
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8-sig"))
    geometry_source = json.loads((source / "gym_pusht_source_provenance.json").read_text(encoding="utf-8-sig"))
    geometry_text = (source / "gym_pusht_source.py").read_text(encoding="utf-8")
    require("spaces.Box(low=0, high=512, shape=(2,), dtype=np.float32)" in geometry_text, "expected official action bound missing")
    require(info["codebase_version"] == "v3.0" and info["fps"] == 10, "unsupported source version/FPS")
    require(info["features"]["observation.image"]["shape"] == [96, 96, 3], "unexpected source image schema")
    table = pq.read_table(source / "data/chunk-000/file-000.parquet")
    meta = pq.read_table(source / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    require(table.num_rows == info["total_frames"] and len(meta) == info["total_episodes"], "source totals mismatch")
    columns = {key: table[key].to_numpy() for key in ("episode_index", "frame_index", "timestamp", "index", "next.done", "next.success")}
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    proprio = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    for label, values in (("action", actions), ("proprio", proprio)):
        require(values.shape == (table.num_rows, 2), f"{label} dimensions differ")
        require(bool(np.all(np.isfinite(values)) and np.all(values >= 0) and np.all(values <= 512)), f"{label} outside official geometry")
    require(np.array_equal(columns["index"], np.arange(table.num_rows)), "noncontiguous source global row index")
    meta = sorted(meta, key=lambda record: record["episode_index"])
    require(6 <= count <= len(meta), "episode count outside supported range")
    # Validate all source episode grouping/time offsets before selecting first N.
    previous_stop = 0
    timestamp_error = 0.0
    for record in meta:
        start, stop, length = record["dataset_from_index"], record["dataset_to_index"], record["length"]
        require(start == previous_stop and stop - start == length and length >= 2, "invalid episode row bounds")
        require(record["data/chunk_index"] == record["data/file_index"] == 0, "unsupported sharded data")
        require(record["videos/observation.image/chunk_index"] == record["videos/observation.image/file_index"] == 0, "unsupported sharded video")
        require(bool(np.all(columns["episode_index"][start:stop] == record["episode_index"])), "row episode ID mismatch")
        require(np.array_equal(columns["frame_index"][start:stop], np.arange(length)), "episode frame index discontinuity")
        times = columns["timestamp"][start:stop].astype(np.float64)
        require(bool(np.all(np.diff(times) > 0)), "nonmonotonic source observation timestamps")
        timestamp_error = max(timestamp_error, float(np.max(np.abs(times - np.arange(length) / info["fps"]))))
        absolute = record["videos/observation.image/from_timestamp"] + times
        require(bool(np.max(np.abs(absolute * info["fps"] - np.arange(start, stop))) < 0.001), "video/row timestamp alignment mismatch")
        require(abs(record["videos/observation.image/to_timestamp"] * info["fps"] - stop) < 0.001, "video end offset mismatch")
        require(not bool(np.any(columns["next.done"][start:stop - 2])), "done appears before supported final two rows")
        previous_stop = stop
    require(previous_stop == table.num_rows, "meta does not cover full row table")
    selected = meta[:count]
    split_map = rank_splits([record["episode_index"] for record in selected])
    video = source / "videos/observation.image/chunk-000/file-000.mp4"
    if decoder == 'opencv':
        cap = cv2.VideoCapture(str(video))
        decoder_info = {'backend': decoder, 'version': cv2.__version__}
    elif decoder == 'ffmpeg-libdav1d':
        from video_decode import FFmpegVideoCapture
        cap = FFmpegVideoCapture(video)
        decoder_info = {'backend': decoder, 'version': cap.version, 'timestamps': 'ffprobe source frame PTS'}
    else:
        raise ValueError('unknown explicit decoder')
    decoded, pts_error = [], 0.0
    try:
        require(cap.isOpened(), "selected decoder cannot open source AV1 video")
        frame_count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        require(frame_count == table.num_rows and abs(fps - info["fps"]) < 1e-6, "video frame count/FPS mismatch")
        for frame_id in range(selected[-1]["dataset_to_index"]):
            ok, frame = cap.read()
            require(ok and frame.shape == (96, 96, 3), f"video decode failed at {frame_id}")
            observed_pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            pts_error = max(pts_error, abs(observed_pts - frame_id / fps))
            require(abs(observed_pts - frame_id / fps) < 0.0001, "decoder timestamp does not match metadata")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            decoded.append(cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA).transpose(2, 0, 1))
    finally:
        cap.release()
    output.mkdir(parents=True, exist_ok=True)
    episodes = []
    for record in selected:
        start, stop, episode_id = record["dataset_from_index"], record["dataset_to_index"], record["episode_index"]
        length = stop - start - 1
        # Last observation is real. Final action has no following observation and is dropped.
        terminated = np.zeros(length, dtype=np.bool_)
        truncated = np.zeros(length, dtype=np.bool_)
        truncated[-1] = True  # Explicit ingestion boundary; source done does not expose termination subtype.
        arrays = {
            "rgb": np.ascontiguousarray(np.stack(decoded[start:stop])),
            "proprio": np.ascontiguousarray(proprio[start:stop] / np.float32(256) - np.float32(1)),
            "actions": np.ascontiguousarray(actions[start:stop - 1] / np.float32(256) - np.float32(1)),
            "timestamps": columns["timestamp"][start:stop].astype(np.float64),
            "terminated": terminated, "truncated": truncated,
            # Auxiliary arrays are excluded by the canonical load_episode allowlist.
            "source_next_done": columns["next.done"][start:stop].astype(np.bool_),
            "source_next_success": columns["next.success"][start:stop].astype(np.bool_),
        }
        target = output / f"episode_{episode_id:06d}.npz"
        with target.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
        load_episode(target, length)
        episodes.append({"path": target.name, "sha256": file_sha256(target), "episode_id": f"pusht-{episode_id:06d}", "group_id": f"pusht-source-episode-{episode_id:06d}", "split": split_map[episode_id], "length": length, "source_episode_index": episode_id, "source_row_range_half_open": [start, stop], "source_video_time_range_half_open": [record["videos/observation.image/from_timestamp"], record["videos/observation.image/to_timestamp"]], "dropped_final_action_missing_next_observation": 1, "source_next_done_indices": np.flatnonzero(arrays["source_next_done"]).tolist(), "source_tasks": record["tasks"]})
    manifest = {
        "schema_version": SCHEMA_VERSION, "dataset_id": f"lerobot-pusht-{REVISION[:12]}-first{count}-rgb{image_size}-v1",
        "source_url": SOURCE_URL, "source_revision": REVISION, "license": "MIT (source dataset card declaration)",
        "evidence_tier": "public_data", "scientific_claim": "none; real public-data intake and execution validation only",
        "source_fingerprints": fingerprints,
        "split_provenance": {"official_source_split": info["splits"], "internal_only": True, "selection": f"first {count} source episodes in episode_index order, without outcome filtering", "method": "sort SHA256('pusht-episode-v1:'+episode_index); ranks <floor(N*.7) train, <floor(N*.85) dev, rest test", "grouping": "whole source episode; collection/session identities unavailable", "not_official_benchmark": True},
        "control_contract": {"domain": "gym-pusht", "control_mode": "absolute_target_xy", "raw_units": "environment coordinates, 512x512 workspace", "dt_seconds": 0.1, "action_repeat": None, "coordinate_affine": "normalized = raw / 256 - 1", "inverse": "raw = (normalized + 1) * 256", "proprio_semantics": "agent xy, not block pose", "normalization_from_geometry_not_test_statistics": True, "loader_normalize": False, "geometry_source": geometry_source},
        "conversion": {"image_operation": f"OpenCV BGR->RGB then INTER_AREA 96x96->{image_size}x{image_size}", "timestamp_provenance": "source float32 observation timestamp promoted to float64 without alteration; video offset checked", "temporal_resampling": False, "last_observation_fabricated": False, "missing_final_observation_policy": "drop final action only", "done_policy": "canonical truncated marks ingestion boundary; no termination subtype inferred from source next.done; raw flags kept in auxiliary arrays", "actor_excluded": ["next.reward", "next.done", "next.success", "source_next_done", "source_next_success", "meta statistics"], "goal": "single fixed task; no hidden goal labels supplied"},
        "episodes": episodes,
    }
    manifest['conversion']['decoder'] = decoder_info
    manifest_path = write_manifest(output / "manifest.json", manifest)
    audit = audit_manifest(manifest_path)
    require(audit["valid"], "canonical audit failed: " + "; ".join(audit["errors"]))
    report = {"status": "public intake and canonical conversion completed", "source_url": SOURCE_URL, "source_fingerprints": fingerprints, "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pyarrow": pyarrow.__version__, "opencv": cv2.__version__}, "source_totals": {"episodes": len(meta), "rows": table.num_rows, "video_frames": frame_count, "fps": fps}, "full_source_checks": {"episode_groups_contiguous": True, "timestamps_match_video_offsets": True, "max_source_timestamp_error_seconds": timestamp_error, "action_xy_min": actions.min(axis=0).tolist(), "action_xy_max": actions.max(axis=0).tolist(), "proprio_xy_min": proprio.min(axis=0).tolist(), "proprio_xy_max": proprio.max(axis=0).tolist()}, "selected_decode": {"frames": len(decoded), "max_decoder_pts_error_seconds": pts_error, "resolution": [3, image_size, image_size]}, "manifest_path": str(manifest_path.resolve()), "manifest_sha256": audit["manifest_sha256"], "audit": audit, "limitations": ["No closed-loop success or research hypothesis result.", "Internal first-N episode split is not official PushT evaluation and does not establish OOD transfer.", "The Aistheion partial-observation task and simulator replay are not validated here.", "No terminal observation invented; final source action dropped once per episode.", "Canonical truncation is an ingestion boundary, not an inferred environment timeout.", "Dataset card embeds stale v2 example; actual immutable meta/info.json is v3."]}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--decoder", choices=('opencv','ffmpeg-libdav1d'), default='opencv')
    args = parser.parse_args()
    report = convert(args.source, args.output, args.report, args.episodes, args.image_size, args.decoder)
    print(json.dumps({"status": report["status"], "manifest_path": report["manifest_path"], "split_counts": report["audit"]["split_counts"], "transitions": sum(x["transitions"] for x in report["audit"]["episodes"]), "audit_valid": report["audit"]["valid"]}, indent=2))


if __name__ == "__main__":
    main()
