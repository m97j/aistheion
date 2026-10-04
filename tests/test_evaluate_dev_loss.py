"""The offline developer-loss script reproduces the trainer's logged developer row and refuses foreign corpora."""
import json
import sys
from pathlib import Path

import pytest

from test_po_training_workflow import po_data, run_config  # noqa: F401  (fixture and builder)
from aistheion.data import file_sha256, write_manifest
from aistheion.training.run import run_experiment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_dev_loss  # noqa: E402


def test_offline_developer_loss_matches_logged_row_and_scores_every_item(po_data, tmp_path):
    cfg = run_config(po_data)
    cfg["train"].update(eval_every=3, eval_batches=1)
    output, _ = run_experiment(cfg, tmp_path / "run")
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines() if line.strip()]
    logged = [row for row in rows if row.get("dev/bc") is not None][-1]
    snapshot = output / "checkpoints/step_00000003"
    report = tmp_path / "dev_loss_8.json"
    evaluate_dev_loss.main(["--snapshot", str(snapshot), "--manifest", po_data["manifest"], "--output", str(report), "--max-batches", "1", "--batch-size", "2", "--threads", "2"])
    result = json.loads(report.read_text())
    assert result["status"] == "passed" and result["items_scored"] == 2
    assert result["metrics"]["dev/bc"] == pytest.approx(logged["dev/bc"], rel=1e-5)
    dense = tmp_path / "dev_loss_all.json"
    evaluate_dev_loss.main(["--snapshot", str(snapshot), "--manifest", po_data["manifest"], "--output", str(dense), "--max-batches", "0", "--batch-size", "2", "--threads", "2"])
    full = json.loads(dense.read_text())
    assert full["items_scored"] == full["dataset_items"] == 2 and full["max_batches"] == 1
    assert full["model_sha256"] == file_sha256(snapshot / "model.safetensors")
    with pytest.raises(FileExistsError):
        evaluate_dev_loss.main(["--snapshot", str(snapshot), "--manifest", po_data["manifest"], "--output", str(dense), "--threads", "2"])


def test_offline_developer_loss_rejects_a_foreign_corpus(po_data, tmp_path):
    cfg = run_config(po_data)
    output, _ = run_experiment(cfg, tmp_path / "run")
    manifest = json.loads(Path(po_data["manifest"]).read_text())
    manifest["dataset_id"] = "another-corpus"
    foreign = write_manifest(tmp_path / "foreign.json", manifest)
    with pytest.raises(ValueError, match="differs from the snapshot's training corpus"):
        evaluate_dev_loss.main(["--snapshot", str(output / "checkpoints/step_00000003"), "--manifest", str(foreign), "--output", str(tmp_path / "x.json"), "--threads", "2"])
