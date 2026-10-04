"""Offline provenance and contract guards for the original evaluator launcher."""
from pathlib import Path
import hashlib
import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/validate_lewm_upstream_eval.py"
spec = importlib.util.spec_from_file_location("lewm_upstream_eval_validation", SCRIPT)
upstream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upstream)


def receipt_fixture(tmp_path):
    checkpoint = tmp_path / "lewm_epoch_1_object.ckpt"
    checkpoint.write_bytes(b"hash-only fixture, never loaded")
    payload = {"status": "upstream_bounded_training_complete",
        "source": {"commit": upstream.fidelity.PINS["hdf5"], "verified_recipe_files": True},
        "dataset": {"revision": upstream.fidelity.DATASET_REVISION,
                    "archive_sha256": upstream.fidelity.DATASET_SHA256},
        "model": {"unique_parameters": 18_034_478, "pretrained_weights_loaded": False},
        "end_global_step": 24, "environment": {"script_sha256": "recorded-in-test"},
        "original_object_callback": {"files": [{"filename": checkpoint.name,
            "bytes": checkpoint.stat().st_size,
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "own_object_roundtrip_equal": True}]}}
    receipt = tmp_path / "trainer.json"
    receipt.write_text(json.dumps(payload))
    return checkpoint, receipt, payload


def test_accepts_exact_recorded_generation_and_rejects_changed_bytes(tmp_path):
    checkpoint, receipt, _ = receipt_fixture(tmp_path)
    evidence = upstream.verify_own_checkpoint(checkpoint, receipt)
    assert evidence["training_updates"] == 24
    assert evidence["own_object_roundtrip_verified"]
    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="differs"):
        upstream.verify_own_checkpoint(checkpoint, receipt)


@pytest.mark.parametrize("change", ["failed", "wrong_source", "wrong_data", "unverified_pickle", "wrong_model"])
def test_rejects_untrusted_or_incomplete_generation_receipt(tmp_path, change):
    checkpoint, receipt, payload = receipt_fixture(tmp_path)
    if change == "failed":
        payload["status"] = "upstream_bounded_training_failed"
    elif change == "wrong_source":
        payload["source"]["commit"] = "different"
    elif change == "wrong_data":
        payload["dataset"]["revision"] = "different"
    elif change == "unverified_pickle":
        payload["original_object_callback"]["files"][0]["own_object_roundtrip_equal"] = False
    else:
        payload["model"]["unique_parameters"] = 1
    receipt.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        upstream.verify_own_checkpoint(checkpoint, receipt)


def test_evaluator_bound_and_collection_isolation(tmp_path):
    args = SimpleNamespace(num_eval=2, scratch=tmp_path / "remote", metadata=tmp_path / "metrics.json")
    upstream.validate_arguments(args)
    args.num_eval = 50
    with pytest.raises(ValueError, match="two episodes"):
        upstream.validate_arguments(args)
    args.num_eval = 2
    args.metadata = args.scratch / "metrics.json"
    with pytest.raises(ValueError, match="separate"):
        upstream.validate_arguments(args)


def test_numpy_metrics_are_json_safe_and_nonfinite_values_fail():
    result = upstream.json_value({"success_rate": np.float64(50), "episode_successes": np.array([True, False])})
    assert result == {"success_rate": 50.0, "episode_successes": [True, False]}
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    with pytest.raises(ValueError, match="nonfinite"):
        upstream.json_value({"bad": np.array([np.nan])})


def test_cem_reduction_cannot_be_mislabeled_as_original_contract():
    cfg = SimpleNamespace(plan_config=dict(horizon=5, receding_horizon=5, action_block=5),
        solver=dict(batch_size=1, num_samples=300, var_scale=1.0, n_steps=30, topk=30, device="cuda", seed=42),
        eval=SimpleNamespace(goal_offset_steps=25, eval_budget=50, img_size=224, num_eval=2), seed=42)
    upstream.assert_original_planning_config(cfg)
    cfg.solver["num_samples"] = 8
    with pytest.raises(ValueError, match="CEM"):
        upstream.assert_original_planning_config(cfg)
