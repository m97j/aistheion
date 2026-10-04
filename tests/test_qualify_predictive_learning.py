"""Independent numerical checks and developer-only safe-loading boundaries."""
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from aistheion.data import (
    SCHEMA_VERSION, file_sha256, load_manifest, train_normalization, write_manifest,
)
from aistheion.models import ModelConfig, AistheionModel
from aistheion.training.checkpoints import export_inference, save_snapshot


SPEC = importlib.util.spec_from_file_location(
    "qualify_predictive_learning", Path(__file__).resolve().parents[1] / "scripts/qualify_predictive_learning.py")
qualification = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qualification)


@pytest.fixture(autouse=True)
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_constant_predictor_and_persistence_have_hand_derived_errors():
    # Targets 2 and 4; prediction always 1: (1 + 9)/2 = 5.
    # Persistence 1 and 2: (1 + 4)/2 = 2.5. No action dependence.
    prediction = torch.tensor([[[1.], [1.]]])
    report = qualification.error_statistics(prediction, torch.tensor([[[2.], [4.]]]),
                                            torch.tensor([[[1.], [2.]]]), prediction, prediction)
    assert report["latent_elements"] == report["transition_exposures"] == 2
    assert report["mse"]["prediction"] == 5
    assert report["mse"]["persistence"] == 2.5
    assert report["ratios"]["prediction_over_persistence"] == 2
    assert report["mse"]["zero_sensitivity"] == report["mse"]["shuffled_sensitivity"] == 0
    assert report["ratios"]["zero_over_prediction"] == report["ratios"]["shuffle_over_prediction"] == 1


def test_zero_denominators_are_explicit_nulls():
    zero = torch.zeros(1, 2, 3)
    report = qualification.error_statistics(zero, zero, zero, zero, zero)
    assert all(value is None for value in report["ratios"].values())
    assert report["zero_denominators"] == {"persistence": True, "prediction": True}
    json.dumps(report, allow_nan=False)


def test_aggregate_reduces_sums_not_batch_ratios():
    # One element has SSE 4; three have total SSE 3: aggregate MSE is 7/4.
    keys = ("prediction", "persistence", "zero_candidate", "shuffled_candidate",
            "zero_sensitivity", "shuffled_sensitivity")
    report = qualification.summarize_errors(dict.fromkeys(keys, 7.), 4, 4)
    assert report["mse"]["prediction"] == 1.75
    assert report["mse"]["prediction"] != (4 + 1) / 2


def test_streamed_embedding_covariance_matches_square_corners():
    corners = torch.tensor([[[0., 0.], [2., 0.]], [[0., 2.], [2., 2.]]])
    one, streamed = qualification.EmbeddingMoments(), qualification.EmbeddingMoments()
    one.add(corners)
    streamed.add(corners[:1])
    streamed.add(corners[1:])
    assert one.report() == streamed.report()
    report = one.report()
    assert report["population_std_mean"] == 1
    assert report["covariance_trace"] == 2
    assert report["covariance_effective_rank"] == pytest.approx(2)
    assert report["low_std_fraction_at_0_1"] == 0
    collapsed = qualification.EmbeddingMoments()
    collapsed.add(torch.ones(3, 4, 2))
    assert collapsed.report()["covariance_effective_rank"] == 0
    assert collapsed.report()["population_std_mean"] == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_outputs_fail_hard(bad):
    valid = torch.zeros(1, 1, 1)
    with pytest.raises(ValueError, match="finite"):
        qualification.error_statistics(valid + bad, valid, valid, valid, valid)
    with pytest.raises(ValueError, match="finite"):
        qualification.EmbeddingMoments().add(valid + bad)


def test_rng_and_deterministic_settings_restore_even_after_failure():
    random.seed(8)
    np.random.seed(9)
    torch.manual_seed(10)
    python_before, numpy_before, torch_before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    settings = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark,
                torch.backends.cuda.matmul.allow_tf32)
    with pytest.raises(RuntimeError, match="intentional"):
        with qualification.deterministic_rng(21, torch.device("cpu")):
            random.random()
            np.random.rand()
            torch.rand(3)
            raise RuntimeError("intentional")
    assert random.getstate() == python_before
    after = np.random.get_state()
    assert after[0] == numpy_before[0]
    np.testing.assert_array_equal(after[1], numpy_before[1])
    assert after[2:] == numpy_before[2:]
    torch.testing.assert_close(torch.get_rng_state(), torch_before, rtol=0, atol=0)
    assert settings == (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark,
                        torch.backends.cuda.matmul.allow_tf32)


@pytest.fixture
def saved_public_schema_example(tmp_path):
    # Synthetic bytes exercise the public manifest schema; no upstream data or
    # empirical public-dataset results are manufactured by this unit test.
    root = tmp_path / "synthetic-schema-test"
    root.mkdir()
    records = []
    for index, split in enumerate(("train", "train", "train", "dev", "dev", "test")):
        path = root / f"episode{index}.npz"
        rng = np.random.default_rng(index)
        np.savez_compressed(path, rgb=rng.integers(0, 256, (4, 3, 8, 8), dtype=np.uint8),
                            proprio=rng.normal(size=(4, 2)).astype(np.float32),
                            actions=rng.uniform(-1, 1, (3, 2)).astype(np.float32),
                            timestamps=np.arange(4, dtype=np.float64),
                            terminated=np.zeros(3, dtype=np.bool_),
                            truncated=np.array([False, False, True], dtype=np.bool_))
        records.append({"episode_id": f"episode{index}", "group_id": f"group{index}",
                        "path": path.name, "length": 3, "split": split, "sha256": file_sha256(path)})
    manifest = write_manifest(root / "manifest.json", {
        "schema_version": SCHEMA_VERSION, "dataset_id": "synthetic-unit-test-only",
        "source_url": "https://example.invalid/unit-test-only", "source_revision": "synthetic-v1",
        "license": "Synthetic unit test; no external corpus", "evidence_tier": "public_data",
        "episodes": records})
    config = ModelConfig(image_size=8, patch_size=8, width=8, heads=1, temporal_layers=1,
                         spatial_layers=1, vision_pool="mean", latent_dim=4, latent_hidden_dim=8)
    model = AistheionModel(config)
    contract = {"model": asdict(config), "dataset_hash": load_manifest(manifest)["manifest_sha256"],
                "dataset_split": "train", "context_length": 2, "normalize": False,
                "normalization": train_normalization(manifest), "prediction_weight": 1.,
                "objective": {"name": "latent_sigreg", "action_conditioning": True}}
    initial = export_inference(tmp_path / "initial", step=0, model=model, config=contract)
    trained = save_snapshot(tmp_path / "trained", step=3, model=model, config=contract,
                           trainer_state={"step": 3, "contract": contract})
    return manifest, config, model, contract, initial, trained


def test_safe_deterministic_qualification_does_not_read_test_or_unpickle(saved_public_schema_example, monkeypatch):
    manifest, _, _, _, initial, trained = saved_public_schema_example
    # A full-manifest audit would now fail. The evaluator must never open this.
    (manifest.parent / "episode5.npz").write_bytes(b"test data must not be read")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("trainer pickle was loaded"))
    first = qualification.qualify(trained, manifest, initial_snapshot=initial, batch_size=1, max_batches=2)
    second = qualification.qualify(trained, manifest, initial_snapshot=initial, batch_size=1, max_batches=2)
    assert first == second
    assert first["scientific_gate_passed"] is None
    assert first["data"]["test_payloads_read"] is False
    assert first["data"]["scored_split"] == "dev"
    assert set(first["snapshots"]) == {"trained", "initial"}
    assert first["snapshots"]["trained"]["aggregate"] == first["snapshots"]["initial"]["aggregate"]
    assert first["snapshots"]["trained"]["aggregate"]["transition_exposures"] == 4
    assert not list(manifest.parent.glob(".predictive-dev-view-*"))
    json.dumps(first, allow_nan=False)


def test_corrupted_developer_payload_fails_and_removes_temporary_view(saved_public_schema_example):
    manifest, _, _, contract, _, _ = saved_public_schema_example
    (manifest.parent / "episode3.npz").write_bytes(b"corrupt developer data")
    with pytest.raises(ValueError, match="audit failed"):
        qualification.developer_dataset(manifest, contract, 2)
    assert not list(manifest.parent.glob(".predictive-dev-view-*"))


def test_normalization_and_original_manifest_binding_fail_closed(saved_public_schema_example):
    manifest, _, _, contract, _, _ = saved_public_schema_example
    with pytest.raises(ValueError, match="identity"):
        qualification.developer_dataset(manifest, {**contract, "dataset_hash": "f" * 64}, 2)
    wrong = json.loads(json.dumps(contract))
    wrong["normalization"]["actions"]["mean"][0] += .01
    with pytest.raises(ValueError, match="normalization differs"):
        qualification.developer_dataset(manifest, wrong, 2)
    with pytest.raises(ValueError, match="reset WindowDataset"):
        qualification.developer_dataset(manifest, {**contract, "sequence_contract": {}}, 2)


def test_ema_persistence_uses_target_coordinates(saved_public_schema_example):
    manifest, config, _, contract, _, _ = saved_public_schema_example
    dataset, _ = qualification.developer_dataset(manifest, contract, 2)
    model = AistheionModel(replace(config, target_mode="ema"))
    with torch.no_grad():
        for parameter in model.latent_projector.parameters():
            parameter.zero_()
        for parameter in model.target_projector.parameters():
            parameter.zero_()
        model.target_projector.net[-1].bias.fill_(1)
    report = qualification.measure_model(model, dataset, batch_size=2, max_batches=1,
                                         seed=4, device="cpu")
    assert report["target_coordinate_system"] == "ema-target"
    # Online embeddings are zero, EMA embeddings one. Correct persistence is
    # one predicting one (MSE 0), not online zero predicting EMA one (MSE 1).
    assert report["aggregate"]["mse"]["persistence"] == 0
    assert report["representation"]["population_std_mean"] == 0


def test_constant_latent_head_is_action_invariant_on_actual_model(saved_public_schema_example):
    manifest, _, model, contract, _, _ = saved_public_schema_example
    dataset, _ = qualification.developer_dataset(manifest, contract, 2)
    with torch.no_grad():
        for parameter in model.latent_predictor.parameters():
            parameter.zero_()
        model.latent_predictor.net[-1].bias.fill_(1)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    report = qualification.measure_model(model, dataset, batch_size=2, max_batches=1,
                                         seed=4, device="cpu")
    assert model.training
    assert report["aggregate"]["mse"]["zero_sensitivity"] == 0
    assert report["aggregate"]["mse"]["shuffled_sensitivity"] == 0
    assert report["aggregate"]["ratios"]["zero_over_prediction"] == 1
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_initial_snapshot_architecture_must_match(saved_public_schema_example, tmp_path):
    manifest, config, _, contract, _, trained = saved_public_schema_example
    changed = replace(config, temporal="gru")
    initial = export_inference(tmp_path / "wrong-initial", step=0,
                               model=AistheionModel(changed), config={**contract, "model": asdict(changed)})
    with pytest.raises(ValueError, match="architecture differs"):
        qualification.qualify(trained, manifest, initial_snapshot=initial, max_batches=1)
