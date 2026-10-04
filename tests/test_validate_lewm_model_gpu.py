"""Offline checks for the bounded author-source GPU probe's data and safety gates."""
import importlib.util
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "lewm_gpu_probe", Path(__file__).parents[1] / "scripts" / "validate_lewm_model_gpu.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.fixture
def hdf(tmp_path):
    path = tmp_path / "author_schema.h5"
    with h5py.File(path, "w") as f:
        f["ep_len"] = np.array([24, 18, 27], dtype=np.int64)
        f["ep_offset"] = np.array([0, 24, 42], dtype=np.int64)
        f["pixels"] = np.arange(69, dtype=np.uint8)[:, None, None, None] * np.ones((69, 4, 4, 3), dtype=np.uint8)
        actions = np.arange(138, dtype=np.float32).reshape(69, 2)
        actions[-1] = np.nan
        f["action"] = actions
        f["proprio"] = np.ones((69, 4), dtype=np.float32)
        f["state"] = np.ones((69, 7), dtype=np.float32)
    return path


def test_clip_index_exact_upstream_sequence():
    lengths = [24, 18, 27]
    expected = [(episode, start) for episode, length in enumerate(lengths)
                for start in range(max(0, length - 20 + 1))]
    assert [probe.clip_index(lengths, i) for i in range(len(expected))] == expected
    for index in (-1, len(expected)):
        with pytest.raises(ValueError):
            probe.clip_index(lengths, index)


def test_full_column_stats_and_raw_action_normalization_before_stack(hdf):
    with h5py.File(hdf) as f:
        mean, std, report = probe.action_statistics(f)
        original = torch.from_numpy(f["action"][:])
        finite = original[~torch.isnan(original).any(dim=1)]
        assert torch.equal(mean, finite.mean(0, keepdim=True))
        assert torch.equal(std, finite.std(0, keepdim=True))
        assert report["finite_rows"] == 68
        sample, provenance = probe.read_window(f, 2, 3, mean, std)
        expected = ((original[45:65] - mean) / std).reshape(4, 10)
        assert torch.equal(sample["action"], expected)
        assert sample["pixels"][:, 0, 0, 0].tolist() == [45, 50, 55, 60]
        assert provenance["raw_row_end_exclusive"] == 65
        assert provenance["action_offsets"] == list(range(20))
        with pytest.raises(ValueError, match="boundary"):
            probe.read_window(f, 0, 5, mean, std)


def test_degenerate_stats_do_not_add_unreported_epsilon(hdf):
    with h5py.File(hdf, "r+") as f:
        f["action"][:] = 1
        with pytest.raises(ValueError, match="degenerate"):
            probe.action_statistics(f)


@pytest.mark.skipif(os.environ.get("LEWM_PROBE_TEST_TORCHVISION") != "1",
                    reason="optional torchvision runtime integration; enable on a verified matching Torch/torchvision host")
def test_image_preprocessing_order_matches_published_ops():
    from torchvision import tv_tensors
    from torchvision.transforms import v2
    pixels = torch.randint(0, 255, (4, 31, 31, 3), dtype=torch.uint8).permute(0, 3, 1, 2)
    expected = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        v2.Resize(224, interpolation=2, antialias=True),
    ])(tv_tensors.Image(pixels))
    actual = probe.preprocess_pixels(pixels)
    assert actual.shape == (4, 3, 224, 224)
    assert torch.equal(actual, expected)


def acquisition_record(hdf):
    return {"status": "acquisition_complete", "dataset": {
        "repo_id": "quentinll/lewm-pusht", "revision": probe.fidelity.DATASET_REVISION,
        "archive": {"sha256": probe.fidelity.DATASET_SHA256,
                    "bytes": probe.fidelity.DATASET_COMPRESSED_BYTES},
        "hdf5": {"bytes": hdf.stat().st_size, "sha256": "a" * 64},
        "audit": {"upstream_schema_valid": True}}}


def test_acquisition_identity_reaudits_current_data_but_does_not_rehash(hdf, tmp_path):
    path = tmp_path / "acquisition.json"
    path.write_text(json.dumps(acquisition_record(hdf)), encoding="utf-8")
    identity = probe.acquisition_identity(path, hdf)
    assert identity["current_bounded_audit"]["upstream_schema_valid"]
    assert not identity["hdf5_full_hash_recomputed"]
    assert not identity["recovered_after_original_audit_failure"]
    with h5py.File(hdf, "r+") as f:
        f["ep_len"][0] = 500
    with pytest.raises(ValueError):
        probe.acquisition_identity(path, hdf)


def test_explicit_recovery_after_codec_failure_keeps_original_record(hdf, tmp_path):
    original = acquisition_record(hdf)["dataset"]
    record = {"status": "failed", "hdf5_audit": {"errors": ["pixels: decode failed"]},
              "failure": {"stage": "dataset_hdf5_written"}, "events": [
                  {"status": "dataset_archive_verified", **original["archive"]},
                  {"status": "dataset_hdf5_written", **original["hdf5"]}]}
    path = tmp_path / "failed_acquisition.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    before = path.read_bytes()
    identity = probe.acquisition_identity(path, hdf)
    assert identity["recovered_after_original_audit_failure"]
    assert before == path.read_bytes()
    record["events"][0]["sha256"] = "wrong"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        probe.acquisition_identity(path, hdf)


def test_unverified_source_is_rejected_before_import(tmp_path):
    (tmp_path / "module.py").write_text("raise RuntimeError('must never execute')")
    with pytest.raises(ValueError, match="identity"):
        probe.load_author_parts(tmp_path)


def test_metadata_never_overwrites_existing_file(tmp_path):
    path = tmp_path / "result.json"
    path.write_text("preserve")
    with pytest.raises(FileExistsError):
        probe.Report(path)
    assert path.read_text() == "preserve"


def test_no_cuda_is_a_failed_probe_not_cpu_measurement(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    metadata = tmp_path / "result.json"
    result = probe.main(["--source-dir", str(tmp_path), "--hdf5", str(tmp_path / "missing.h5"),
                         "--acquisition-report", str(tmp_path / "missing.json"), "--metadata", str(metadata)])
    record = json.loads(metadata.read_text())
    assert result == 2 and record["status"] == "probe_failed"
    assert "CUDA is required" in record["failure"]["reason"]
    assert record["steps"] == [] and not record["tensor_files_written"]


@pytest.mark.parametrize("option,value", [("--updates", "100"), ("--batch-size", "129"), ("--max-seconds", "3600")])
def test_probe_bounds_cannot_be_used_for_full_training(tmp_path, option, value):
    with pytest.raises(SystemExit):
        probe.main(["--source-dir", ".", "--hdf5", "data.h5", "--acquisition-report", "acquisition.json",
                    "--metadata", str(tmp_path / "untouched.json"), option, value])
    assert not list(tmp_path.iterdir())
