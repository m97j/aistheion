from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from aistheion.data import audit_manifest, file_sha256, load_manifest, write_manifest
from aistheion.environments.po_audit import POAuditContract
from aistheion.po_manifest import build_developer_manifest, make_family_record, validate_episode_bindings

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "merge_po_corpora.py"
spec = importlib.util.spec_from_file_location("merge_po_corpora", SCRIPT)
merge_po_corpora = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge_po_corpora)


def family(index=0, **updates):
    shift = 5.0 * index
    fields = dict(family_id=f"family-{index}", initial_state=[80 + shift, 80, 240, 240, 0, 0, 0],
                  targets=[[380 + shift, 80, 240, 240, 0, 0, 0], [80 + shift, 380, 240, 240, 0, 0, 0]],
                  prefix_commands=np.zeros((18, 2), dtype=np.float32), native_source_sha256="a" * 64, producer_sha256="b" * 64,
                  cue_assets_sha256=["c" * 64, "d" * 64], family_seed=101 + index)
    fields.update(updates)
    return make_family_record(**fields)


def corpus(directory: Path, families, *, dev: int, rng: np.random.Generator, dataset_id: str) -> Path:
    """A tiny PO corpus: a family manifest, one small episode per descriptor, a bound episode manifest."""
    manifest = build_developer_manifest(families, treatments={"retained": POAuditContract(), "conflict": POAuditContract(cue_windows=((0, 2), (4, 6)))},
                                        split_counts={"train": len(families) - dev, "dev": dev, "test": 0}, split_seed=19, cue_root=71)
    (directory / "episodes").mkdir(parents=True)
    (directory / "family_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    records = []
    for row in manifest["episodes"]:
        length = 3
        arrays = {"rgb": rng.integers(0, 255, size=(length + 1, 3, 4, 4), dtype=np.uint8), "proprio": rng.normal(size=(length + 1, 2)).astype(np.float32),
                  "actions": rng.normal(size=(length, 2)).astype(np.float32), "timestamps": np.arange(length + 1, dtype=np.float64),
                  "terminated": np.zeros(length, dtype=bool), "truncated": np.zeros(length, dtype=bool)}
        path = directory / "episodes" / f"{row['episode_id']}.npz"
        np.savez_compressed(path, **arrays)
        records.append({"episode_id": row["episode_id"], "group_id": row["group_id"], "split": row["split"], "path": f"episodes/{row['episode_id']}.npz", "length": length,
                        "sha256": file_sha256(path), "po_record_sha256": row["record_sha256"], "evaluator_sha256": "e" * 64})
    episode_manifest = {"schema_version": "sensorimotor.episode.v1", "dataset_id": dataset_id, "source_url": "https://example.test/source", "source_revision": "f" * 64, "license": "test",
                        "evidence_tier": "engineering_fixture", "po_family_manifest_sha256": manifest["manifest_sha256"], "teacher": "scripted", "normalization_policy": "fit_complete_train_episodes_only",
                        "image_shape": [3, 4, 4], "episodes": records}
    write_manifest(directory / "manifest.json", episode_manifest)
    validate_episode_bindings(manifest, load_manifest(directory / "manifest.json"))
    return directory


def test_merge_keeps_base_splits_adds_train_only_extensions_and_drops_physical_aliases(tmp_path):
    rng = np.random.default_rng(3)
    base = corpus(tmp_path / "base", [family(0), family(1), family(2)], dev=1, rng=rng, dataset_id="base")
    ext1 = corpus(tmp_path / "ext1", [family(10), family(11)], dev=0, rng=rng, dataset_id="ext1")
    ext2 = corpus(tmp_path / "ext2", [family(0, family_id="ext-dup-of-family-0"), family(20)], dev=0, rng=rng, dataset_id="ext2")
    report = merge_po_corpora.merge(base, [ext1, ext2], tmp_path / "merged", dataset_id="merged-test")
    assert report["status"] == "passed"
    merged = load_manifest(tmp_path / "merged" / "manifest.json")
    base_records = {r["episode_id"]: r for r in load_manifest(base / "manifest.json")["episodes"]}
    assert all(merged_record["split"] == base_records[merged_record["episode_id"]]["split"] for merged_record in merged["episodes"] if merged_record["episode_id"] in base_records)
    assert len(merged["episodes"]) == 12 + 8 + 4
    assert report["split_counts"] == {"train": 20, "dev": 4, "test": 0}
    assert [d["family_id"] for d in report["dropped_families"]] == ["ext-dup-of-family-0"]
    assert [s["role"] for s in report["sources"]] == ["base", "extension_train_only", "extension_train_only"]
    assert report["sources"][2]["families_kept"] == 1 and report["sources"][2]["episodes"] == 4
    assert audit_manifest(tmp_path / "merged" / "manifest.json")["valid"]
    assert sorted(p.name for p in (tmp_path / "merged" / "family_manifests").iterdir()) == ["base.json", "ext1.json", "ext2.json"]
    assert len(merged["po_family_manifests"]) == 3 and merged["dataset_id"] == "merged-test"
    normalization = json.loads((tmp_path / "merged" / "normalization.json").read_text(encoding="utf-8"))
    assert normalization["proprio"]["count"] == 20 * 4 and normalization["manifest_sha256"] == merged["manifest_sha256"]
    # byte-identical copies: the base file hashes still verify in the merged corpus
    for record in merged["episodes"]:
        assert file_sha256(tmp_path / "merged" / record["path"]) == record["sha256"]


def test_merge_refuses_developer_episodes_in_an_extension_and_existing_output(tmp_path):
    rng = np.random.default_rng(4)
    base = corpus(tmp_path / "base", [family(0), family(1), family(2)], dev=1, rng=rng, dataset_id="base")
    with_dev = corpus(tmp_path / "with_dev", [family(30), family(31)], dev=1, rng=rng, dataset_id="with_dev")
    with pytest.raises(ValueError, match="training episodes only"):
        merge_po_corpora.merge(base, [with_dev], tmp_path / "out", dataset_id="x")
    assert not (tmp_path / "out").exists()
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError):
        merge_po_corpora.merge(base, [with_dev], tmp_path / "taken", dataset_id="x")
