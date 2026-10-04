from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from aistheion.data import (
    WindowDataset,
    audit_manifest,
    canonical_manifest_hash,
    convert_libero_hdf5,
    file_sha256,
    inspect_libero_hdf5,
    load_episode,
    load_manifest,
    train_normalization,
)
from aistheion.fixtures import CueReachEnv, generate_fixture_dataset


@pytest.fixture
def manifest_path(tmp_path: Path) -> Path:
    return generate_fixture_dataset(tmp_path / "fixture", episodes=6, horizon=8, seed=12)


def save_manifest(path: Path, manifest: dict) -> None:
    manifest["manifest_sha256"] = canonical_manifest_hash(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def replace_episode(path: Path, index: int, arrays: dict) -> None:
    manifest = load_manifest(path)
    record = manifest["episodes"][index]
    episode_path = path.parent / record["path"]
    np.savez_compressed(episode_path, **arrays)
    record["sha256"] = file_sha256(episode_path)
    save_manifest(path, manifest)


def test_fixture_is_deterministic_audited_and_refuses_overwrite(manifest_path: Path, tmp_path: Path) -> None:
    report = audit_manifest(manifest_path)
    assert report["valid"], report
    assert report["split_counts"] == {"train": 3, "dev": 1, "test": 2}
    second = generate_fixture_dataset(tmp_path / "second", episodes=6, horizon=8, seed=12)
    assert [r["content_sha256"] for r in report["episodes"]] == [r["content_sha256"] for r in audit_manifest(second)["episodes"]]
    with pytest.raises(FileExistsError):
        generate_fixture_dataset(manifest_path.parent, episodes=6, horizon=8)


def test_golden_action_timing_clipping_and_no_hidden_actor_fields() -> None:
    env = CueReachEnv(horizon=8)
    first = env.reset(seed=7)
    assert set(first) == {"rgb", "proprio", "timestamp"}
    assert first["rgb"].shape == (3, 32, 32)
    action = np.array([0.5, -0.25], dtype=np.float32)
    second, _, terminated, truncated, info = env.step(action)
    np.testing.assert_allclose(second["proprio"], np.clip(first["proprio"] + 0.12 * action, -0.95, 0.95), atol=1e-7)
    assert second["timestamp"] == pytest.approx(0.1)
    assert not terminated and not truncated
    assert "hidden_target" in info and "hidden_target" not in second
    for _ in range(7):
        second, _, _, truncated, _ = env.step(np.array([100, -100], dtype=np.float32))
    expected = np.clip(first["proprio"] + 0.12 * action + np.array([0.84, -0.84], dtype=np.float32), -0.95, 0.95)
    np.testing.assert_allclose(second["proprio"], expected, atol=2e-7)
    assert truncated
    with pytest.raises(RuntimeError):
        env.step(np.zeros(2))


def test_fixture_actions_are_aligned_to_observations(manifest_path: Path) -> None:
    record = load_manifest(manifest_path)["episodes"][0]
    arrays = load_episode(manifest_path.parent / record["path"])
    np.testing.assert_allclose(arrays["proprio"][1:], np.clip(arrays["proprio"][:-1] + 0.12 * arrays["actions"], -0.95, 0.95), atol=1e-7)
    assert arrays["truncated"][-1] and not arrays["truncated"][:-1].any()


def test_window_shapes_boundary_and_private_allowlist(manifest_path: Path) -> None:
    record = load_manifest(manifest_path)["episodes"][0]
    arrays = load_episode(manifest_path.parent / record["path"])
    arrays["hidden_target"] = np.ones((9, 2), dtype=np.float32)
    arrays["private_metadata"] = np.array({"secret": "must not be loaded"}, dtype=object)
    replace_episode(manifest_path, 0, arrays)
    dataset = WindowDataset(manifest_path, "train", 3, normalize=False)
    assert len(dataset) == 6  # 3 episodes * floor(8/3); no crossing/padding.
    first, second = dataset[0], dataset[1]
    assert first["rgb"].shape == (4, 3, 32, 32)
    assert first["actions"].shape == (3, 2)
    assert first["proprio"].shape == (4, 2)
    assert first["rgb"].min() >= 0 and first["rgb"].max() <= 1
    assert "hidden_target" not in first and "private_metadata" not in first
    assert first["episode_id"] == second["episode_id"] and second["start_index"] == 3
    np.testing.assert_array_equal(first["proprio"][-1], second["proprio"][0])


def test_group_leakage_and_canonical_tamper_rejected(manifest_path: Path) -> None:
    manifest = load_manifest(manifest_path)
    manifest["episodes"][3]["group_id"] = manifest["episodes"][0]["group_id"]
    save_manifest(manifest_path, manifest)
    report = audit_manifest(manifest_path)
    assert not report["valid"] and "group leakage" in report["errors"][0]
    manifest["episodes"][3]["group_id"] = "new-group"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert "canonical SHA256 mismatch" in audit_manifest(manifest_path)["errors"][0]


def test_file_and_content_leakage_cannot_be_hidden_by_container_metadata(manifest_path: Path) -> None:
    manifest = load_manifest(manifest_path)
    arrays = load_episode(manifest_path.parent / manifest["episodes"][0]["path"])
    arrays["timestamps"] += 100  # Different NPZ file hash; same learning content.
    replace_episode(manifest_path, 3, arrays)
    report = audit_manifest(manifest_path)
    assert not report["valid"]
    assert any("content duplicate leakage" in error for error in report["errors"])


def test_byte_identical_episode_in_another_split_is_rejected(manifest_path: Path) -> None:
    manifest = load_manifest(manifest_path)
    source, destination = manifest["episodes"][0], manifest["episodes"][3]
    (manifest_path.parent / destination["path"]).write_bytes((manifest_path.parent / source["path"]).read_bytes())
    destination["sha256"] = source["sha256"]
    save_manifest(manifest_path, manifest)
    report = audit_manifest(manifest_path)
    assert not report["valid"] and any("file duplicate leakage" in error for error in report["errors"])


@pytest.mark.parametrize("bad_path", ["../outside.npz", "C:/private.npz", "/root.npz", "sub\\episode.npz"])
def test_path_traversal_is_rejected(manifest_path: Path, bad_path: str) -> None:
    manifest = load_manifest(manifest_path)
    manifest["episodes"][0]["path"] = bad_path
    save_manifest(manifest_path, manifest)
    assert not audit_manifest(manifest_path)["valid"]


@pytest.mark.parametrize("fault", ["short_rgb", "nan_action", "bad_timestamp", "early_done", "both_done", "wrong_dtype", "object_actions"])
def test_malformed_arrays_rejected(manifest_path: Path, fault: str) -> None:
    record = load_manifest(manifest_path)["episodes"][0]
    arrays = load_episode(manifest_path.parent / record["path"])
    if fault == "short_rgb":
        arrays["rgb"] = arrays["rgb"][:-1]
    elif fault == "nan_action":
        arrays["actions"][2, 0] = np.nan
    elif fault == "bad_timestamp":
        arrays["timestamps"][2] = arrays["timestamps"][1]
    elif fault == "early_done":
        arrays["terminated"][1] = True
    elif fault == "both_done":
        arrays["terminated"][-1] = True
    elif fault == "wrong_dtype":
        arrays["proprio"] = arrays["proprio"].astype(np.float64)
    elif fault == "object_actions":
        arrays["actions"] = arrays["actions"].astype(object)
    replace_episode(manifest_path, 0, arrays)
    assert not audit_manifest(manifest_path)["valid"]


def test_train_normalization_ignores_held_out_values_and_window_overlap(manifest_path: Path) -> None:
    initial = train_normalization(manifest_path)
    manifest = load_manifest(manifest_path)
    arrays = load_episode(manifest_path.parent / manifest["episodes"][3]["path"])
    arrays["proprio"] += 10000
    arrays["actions"] -= 10000
    replace_episode(manifest_path, 3, arrays)
    changed = train_normalization(manifest_path)
    assert initial["proprio"] == changed["proprio"]
    assert initial["actions"] == changed["actions"]
    assert changed["proprio"]["count"] == 3 * 9
    assert changed["actions"]["count"] == 3 * 8
    overlap = WindowDataset(manifest_path, "train", 3, stride=1)
    disjoint = WindowDataset(manifest_path, "train", 3)
    assert overlap.normalization == disjoint.normalization
    raw = WindowDataset(manifest_path, "train", 3, normalize=False)[0]
    normalized = disjoint[0]
    np.testing.assert_allclose(normalized["proprio"], (raw["proprio"].numpy() - np.array(changed["proprio"]["mean"], dtype=np.float32)) / np.array(changed["proprio"]["std"], dtype=np.float32), atol=1e-6)


def make_hdf5(path: Path, final_obs: bool) -> None:
    """Surrogate schema fixture; not a downloaded or verified LIBERO payload."""
    with h5py.File(path, "w") as handle:
        for index in range(3):
            demo = handle.create_group(f"data/demo_{index}")
            n = 5 if final_obs else 4
            demo.create_dataset("actions", data=np.full((4, 2), index + 0.1, dtype=np.float32))
            demo.create_dataset("obs/agentview_rgb", data=np.full((n, 8, 8, 3), index + 1, dtype=np.uint8))
            demo.create_dataset("obs/robot0_joint_pos", data=np.full((n, 2), index + 1, dtype=np.float32))
            demo.create_dataset("obs/robot0_gripper_qpos", data=np.full((n, 1), index + 1, dtype=np.float32))
            demo.create_dataset("dones", data=np.array([0, 0, 0, 1], dtype=np.uint8))


@pytest.mark.parametrize("final_obs", [False, True])
def test_libero_surrogate_conversion_never_invents_final_observation(tmp_path: Path, final_obs: bool) -> None:
    source = tmp_path / "surrogate.hdf5"
    make_hdf5(source, final_obs)
    inspection = inspect_libero_hdf5(source)
    assert inspection["datasets"]["data/demo_0/actions"]["shape"] == [4, 2]
    mapping = {f"demo_{index}": {"group_id": f"task_{index}", "split": split} for index, split in enumerate(("train", "dev", "test"))}
    result = convert_libero_hdf5(source, tmp_path / "converted", split_map=mapping, source_url="local://test-surrogate", source_revision="test-v1", license="Engineering test only; not LIBERO license evidence", dt=0.05, evidence_tier="engineering_fixture")
    manifest = load_manifest(result)
    assert audit_manifest(result)["valid"]
    assert manifest["timestamp_provenance"]["kind"] == "synthetic_control_clock"
    record = manifest["episodes"][0]
    assert record["length"] == (4 if final_obs else 3)
    assert record["dropped_last_transitions_missing_final_observation"] == (0 if final_obs else 1)
    arrays = load_episode(result.parent / record["path"])
    assert arrays["terminated"][-1] == final_obs
    assert arrays["truncated"][-1] != final_obs
    assert len(arrays["rgb"]) == len(arrays["actions"]) + 1


def test_libero_conversion_requires_explicit_groups(tmp_path: Path) -> None:
    source = tmp_path / "surrogate.hdf5"
    make_hdf5(source, False)
    with pytest.raises(ValueError, match="split_map"):
        convert_libero_hdf5(source, tmp_path / "converted", split_map={}, source_url="local://surrogate", source_revision="v1", license="unresolved", dt=0.05)
    assert not (tmp_path / "converted").exists()
