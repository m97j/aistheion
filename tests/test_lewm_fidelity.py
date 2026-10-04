"""Offline source, archive and temporal-provenance fidelity checks."""
import importlib.util
import json
from pathlib import Path
import tarfile

import h5py
import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "lewm_fidelity_script", Path(__file__).parents[1] / "scripts" / "lewm_fidelity.py")
fidelity = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fidelity)


def make_hdf(path):
    lengths = np.array([24, 30, 18], dtype=np.int64)
    with h5py.File(path, "w") as source:
        source["ep_len"] = lengths
        source["ep_offset"] = np.array([0, 24, 54], dtype=np.int64)
        source["pixels"] = np.zeros((72, 8, 8, 3), dtype=np.uint8)
        source["action"] = np.arange(144, dtype=np.float32).reshape(72, 2)
        source["proprio"] = np.ones((72, 2), dtype=np.float32)
        source["state"] = np.ones((72, 5), dtype=np.float32)
    return path


def test_real_published_zstd_header_size_is_not_decoding_evidence():
    header = bytes.fromhex("28b52ffdc4680000c0c70a00000074c1051e")
    report = fidelity.zstd_header(header)
    assert report["declared_frame_content_bytes"] == 46_300_921_856
    assert report["checksum_present"]
    assert not report["decoded_length_verified"]


@pytest.mark.parametrize("suffix,expected", [
    (bytes([0, 0]), None),
    (bytes([0x20, 17]), 17),
    (bytes([0x60, 1, 0]), 257),
    (bytes([0xA0, 1, 0, 0, 0]), 1),
])
def test_zstd_frame_size_encodings(suffix, expected):
    assert fidelity.zstd_header(fidelity.ZSTD_MAGIC + suffix)["declared_frame_content_bytes"] == expected


@pytest.mark.parametrize("header", [b"", b"wrong", fidelity.ZSTD_MAGIC + b"\xc4", fidelity.ZSTD_MAGIC + b"\x08\0"])
def test_zstd_malformed_header_rejected(header):
    with pytest.raises(ValueError):
        fidelity.zstd_header(header)


def test_archive_magic_overrides_extension_and_never_extracts(tmp_path):
    path = tmp_path / "misleading.tar.zst"
    path.write_bytes(fidelity.HDF5_MAGIC + bytes(1024))
    report = fidelity.audit_archive(path)
    assert report["compression"] == "none"
    assert report["payload"]["kind"] == "hdf5"
    assert not report["extracted"] and report["sha256"] is None
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_tar_member_is_inspected_not_followed():
    member = tarfile.TarInfo("../../outside.h5")
    member.size = 100
    report = fidelity.payload_header(member.tobuf())
    assert report["kind"] == "tar"
    assert report["first_member_unsafe_path"]
    assert report["first_member_bytes"] == 100


def test_hdf_schema_and_upstream_action_blocks(tmp_path):
    path = make_hdf(tmp_path / "data.h5")
    report = fidelity.audit_hdf5(path)
    assert report["upstream_schema_valid"] and report["errors"] == []
    assert report["episode_count"] == 3 and report["stored_rows"] == 72
    contract = report["upstream_window_contract"]
    assert contract["raw_span"] == 20 and contract["clip_count"] == 16
    assert contract["observation_row_offsets"] == [0, 5, 10, 15]
    assert "retain all raw actions" in contract["action_mode"]
    assert report["columns"]["action"]["sample_status"] == "read"
    assert not report["scientific_split_ready"]
    assert not report["full_payload_scanned"] and report["sha256"] is None


@pytest.mark.parametrize("lengths,offsets,rows", [
    ([2, 2], [0, 1], 4),
    ([2, 2], [0, 3], 5),
    ([0, 4], [0, 0], 4),
    ([2, 2], [0, 2], 5),
    ([2., 2.], [0, 2], 4),
    ([], [], 0),
])
def test_overlap_gap_zero_or_incomplete_episode_coverage_is_invalid(lengths, offsets, rows):
    assert fidelity.validate_episode_metadata(lengths, offsets, rows)


def test_hdf_external_links_are_not_followed(tmp_path):
    path = make_hdf(tmp_path / "data.h5")
    with h5py.File(path, "a") as source:
        source["external"] = h5py.ExternalLink("unavailable.h5", "/secret")
    report = fidelity.audit_hdf5(path)
    assert report["errors"] == ["unsupported HDF5 link: external"]
    assert not report["upstream_schema_valid"]


def test_sampled_infinity_is_rejected(tmp_path):
    path = make_hdf(tmp_path / "data.h5")
    with h5py.File(path, "a") as source:
        source["action"][0, 0] = np.inf
    report = fidelity.audit_hdf5(path)
    assert "action: sampled infinity" in report["errors"]
    assert not report["upstream_schema_valid"]


def test_episode_disjoint_manifest_does_not_prove_family_independence(tmp_path):
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"episode_splits": {"train": [0], "dev": [1], "test": [2]}}))
    split = fidelity.audit_split(manifest, 3)
    assert split["episode_disjoint_verified"]
    assert not split["source_group_independence_verified"]
    path = make_hdf(tmp_path / "data.h5")
    assert not fidelity.audit_hdf5(path, split_manifest=manifest)["scientific_split_ready"]


def test_cross_split_episode_duplicate_rejected(tmp_path):
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"episode_splits": {"train": [0, 1], "dev": [1], "test": [2]}}))
    assert fidelity.audit_split(manifest, 3)["status"] == "invalid"


def test_source_changed_content_is_not_called_exact(tmp_path, monkeypatch):
    source = tmp_path / "upstream"
    source.mkdir()
    path = source / "train.py"
    path.write_text("original\n")
    monkeypatch.setitem(fidelity.SOURCE_HASHES, "hdf5", {"train.py": fidelity.sha256_file(path)})
    assert fidelity.audit_source(source)["verified_recipe_files"]
    path.write_text("changed\n")
    report = fidelity.audit_source(source)
    assert report["mismatches"] == ["train.py"]
    assert report["dependency_runtime_compatible"] is None


def test_unverified_reference_module_is_never_imported(tmp_path):
    (tmp_path / "module.py").write_text("raise RuntimeError('must not execute')\n")
    with pytest.raises(ValueError, match="pinned official"):
        fidelity.compare_sigreg(tmp_path)


def test_commands_are_argument_arrays_and_not_ready():
    report = fidelity.prepare_commands(Path("code with spaces"), Path("data with spaces"))
    assert not report["executed"] and not report["training_ready"]
    assert report["environment"]["STABLEWM_HOME"] == "data with spaces"
    assert "+trainer.max_steps=2" in report["bounded_smoke_argv"]
    assert "--resolve" in report["config_inspection_argv"]


def test_cli_preserves_existing_report_and_marks_incomplete(tmp_path):
    path = make_hdf(tmp_path / "data.h5")
    report = tmp_path / "audit.json"
    assert fidelity.main(["--hdf5", str(path), "--report", str(report)]) == 0
    original = report.read_bytes()
    assert not json.loads(original)["scientific_reproduction_complete"]
    with pytest.raises(SystemExit):
        fidelity.main(["--hdf5", str(path), "--report", str(report)])
    assert report.read_bytes() == original


def test_full_hash_is_explicit_and_correct(tmp_path):
    path = make_hdf(tmp_path / "data.h5")
    report = fidelity.audit_hdf5(path, full_hash=True)
    assert report["full_hash_computed"]
    assert report["sha256"] == fidelity.sha256_file(path)
