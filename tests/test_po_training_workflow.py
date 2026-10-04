"""PO runner, resumable training and exposure-counter integration checks."""
from copy import deepcopy
import json
from pathlib import Path

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import pytest
from safetensors.torch import load_file
import torch
from torch.utils.data import default_collate

from aistheion.data import ResetEpisodeDataset, file_sha256, write_manifest
from aistheion.models import ModelConfig, AistheionModel
from aistheion.training.engine import Trainer, seed_all
from aistheion.training.run import evaluate_developer, make_dataset, run_experiment


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(2)
    seed_all(41)


@pytest.fixture
def po_data(tmp_path):
    rng = np.random.default_rng(19)
    records = []
    for index, length in enumerate((5, 8, 7, 6, 5, 8)):
        path = tmp_path / f"episode_{index}.npz"
        np.savez_compressed(path,
            rgb=rng.integers(0, 256, (length + 1, 3, 24, 16), dtype=np.uint8),
            proprio=rng.normal(8, 3, (length + 1, 2)).astype(np.float32),
            actions=rng.uniform(-.5, .5, (length, 2)).astype(np.float32),
            timestamps=np.arange(length + 1, dtype=np.float64) / 10.,
            terminated=np.array([False] * (length - 1) + [True]),
            truncated=np.zeros(length, dtype=np.bool_))
        records.append({"episode_id": str(index), "group_id": str(index),
                        "split": "train" if index < 4 else "dev", "length": length,
                        "path": path.name, "sha256": file_sha256(path)})
    manifest = write_manifest(tmp_path / "manifest.json", {
        "schema_version": "sensorimotor.episode.v1", "dataset_id": "po-workflow-fixture",
        "source_url": "generated-test-fixture", "source_revision": "v1", "license": "test",
        "evidence_tier": "engineering_fixture", "episodes": records})
    return {"mode": "reset_episode", "manifest": str(manifest), "context_length": 8,
            "prefix_steps": 2, "normalize": False, "normalize_proprio": True,
            "normalize_actions": False}


def model_config(temporal="attention"):
    return ModelConfig(image_size=16, image_height=24, patch_size=8, width=16,
                       heads=2, vision_pool="mean", temporal_layers=2, temporal=temporal,
                       latent_dim=8, latent_hidden_dim=16)


def run_config(po_data, *, latent=False, save_initial=False):
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
        cfg = OmegaConf.to_container(compose(config_name="train", overrides=[
            "model=po_developer", "data=po_developer",
            "stage=latent_pretrain" if latent else "stage=behavior_cloning",
            "objective=latent_sigreg" if latent else "objective=pixel"]), resolve=True)
    cfg["data"] = deepcopy(po_data)
    cfg["model"].update(image_size=16, image_height=24, patch_size=8, width=16,
                         heads=2, proprio_dim=2, spatial_layers=1, temporal_layers=2,
                         latent_dim=8, latent_hidden_dim=16, target_mode="online")
    cfg["objective"]["sigreg_projections"] = 8
    cfg["train"].update(steps=3, batch_size=2, accumulation_steps=1,
                         eval_every=1, checkpoint_every=1, eval_batches=1,
                         profile_warmup=0, save_initial=save_initial)
    cfg["scheduler"]["warmup_steps"] = 1
    cfg["precision"] = "fp32"
    cfg["device"] = "cpu"
    return cfg


def test_factory_and_trainer_bind_full_sequence_contract(po_data):
    dataset = make_dataset(po_data, "train")
    assert isinstance(dataset, ResetEpisodeDataset)
    trainer = Trainer(AistheionModel(model_config()), dataset,
                      batch_size=2, prediction_weight=0., policy_weight=1.)
    assert trainer.contract["sequence_contract"] == dataset.training_contract
    assert trainer.contract["sequence_contract"]["prefix_steps"] == 2
    assert trainer.contract["sequence_contract"]["normalize_proprio"] is True
    assert trainer.contract["sequence_contract"]["normalize_actions"] is False
    assert trainer.contract["sequence_contract"]["context_length"] == 8
    assert trainer.contract["normalization"]["source_split"] == "train"
    with pytest.raises(ValueError, match="data.mode"):
        make_dataset({**po_data, "mode": "implicit"}, "train")


def test_valid_physics_and_target_counts_are_distinct_from_padded_compute(po_data):
    dataset = make_dataset(po_data, "train")
    trainer = Trainer(AistheionModel(model_config()), dataset, seed=22,
                      batch_size=2, accumulation_steps=2,
                      prediction_weight=0., policy_weight=1.)
    row = trainer.step()
    assert row["window_exposures"] == 4
    assert row["processed_transition_slots"] == 32
    assert row["transition_frames"] == 26
    assert row["policy_target_transitions"] == 18
    assert row["prediction_target_transitions"] == 18
    assert row["active_policy_target_transitions"] == 18
    assert row["active_prediction_target_transitions"] == 0
    assert row["retried_transition_frames"] == 0


@pytest.mark.parametrize("prediction_weight,policy_weight", [(0., 1.), (1., 0.), (.5, .25)])
def test_active_exposure_counts_follow_objective_not_only_eligible_masks(po_data, prediction_weight, policy_weight):
    trainer = Trainer(AistheionModel(model_config()), make_dataset(po_data, "train"),
                      batch_size=2, accumulation_steps=2, seed=11,
                      prediction_weight=prediction_weight, policy_weight=policy_weight)
    row = trainer.step()
    # One complete permutation contains 26 real transitions, eight scripted
    # prefix actions, and six padding slots across four independent episodes.
    assert row["transition_frames"] == 26
    assert row["processed_transition_slots"] == 32
    assert row["policy_target_transitions"] == row["prediction_target_transitions"] == 18
    assert row["active_policy_target_transitions"] == (18 if policy_weight else 0)
    assert row["active_prediction_target_transitions"] == (18 if prediction_weight else 0)
    assert any(parameter.grad is not None for parameter in trainer.model.policy.parameters()) == bool(policy_weight)
    assert any(parameter.grad is not None for parameter in trainer.model.transition.parameters()) == bool(prediction_weight)


@pytest.mark.parametrize("mode", ["window", "reset_episode"])
def test_factory_forwards_cache_budget_and_trainer_binds_it(po_data, mode):
    settings = {**po_data, "mode": mode, "cache_max_bytes": 1_000_000}
    if mode == "window":
        settings.update(context_length=4, stride=4)
    dataset = make_dataset(settings, "train")
    assert dataset.cache_stats["max_bytes"] == 1_000_000
    assert dataset.cache_stats["entries"] == 0
    dataset[0]
    dataset[0]
    assert dataset.cache_stats["loads"] == dataset.cache_stats["hits"] == 1
    trainer = Trainer(AistheionModel(model_config()), dataset,
                      batch_size=2, prediction_weight=0., policy_weight=1.)
    assert trainer.contract["loader_cache_max_bytes"] == 1_000_000
    assert "resident_bytes" not in trainer.contract


def test_exact_resume_rejects_changed_registered_cache_budget(po_data, tmp_path):
    original = Trainer(AistheionModel(model_config()), make_dataset(po_data, "train"),
                       batch_size=2, prediction_weight=0., policy_weight=1.)
    checkpoint = tmp_path / "cache-contract.pt"
    original.save(checkpoint)
    altered = Trainer(AistheionModel(model_config()),
                      make_dataset({**po_data, "cache_max_bytes": 1_000_000}, "train"),
                      batch_size=2, prediction_weight=0., policy_weight=1.)
    assert original.contract["loader_cache_max_bytes"] == 0
    with pytest.raises(ValueError, match="resume contract"):
        altered.resume(checkpoint)


def test_cache_profiles_and_cold_resume_preserve_uncached_learning(po_data, tmp_path):
    base_cfg = run_config(po_data)
    baseline, baseline_profile = run_experiment(base_cfg, tmp_path / "uncached")
    cached_cfg = deepcopy(base_cfg)
    cached_cfg["data"]["cache_max_bytes"] = 1_000_000
    cached, cached_profile = run_experiment(cached_cfg, tmp_path / "cached")
    assert baseline_profile["contract"]["loader_cache_max_bytes"] == 0
    assert baseline_profile["train_episode_cache"]["resident_bytes"] == 0
    assert cached_profile["contract"]["loader_cache_max_bytes"] == 1_000_000
    for split, entries in (("train", 4), ("dev", 2)):
        stats = cached_profile[f"{split}_episode_cache"]
        assert stats["entries"] == stats["loads"] == entries
        assert stats["hits"] > 0
        assert 0 < stats["resident_bytes"] <= stats["max_bytes"] == 1_000_000
    expected = load_file(str(baseline / "checkpoints/step_00000003/model.safetensors"))
    actual = load_file(str(cached / "checkpoints/step_00000003/model.safetensors"))
    for key in expected:
        torch.testing.assert_close(expected[key], actual[key], atol=0, rtol=0)
    assert baseline_profile["best_dev_total"] == cached_profile["best_dev_total"]
    resumed_cfg = deepcopy(cached_cfg)
    resumed_cfg["resume"] = str(cached / "checkpoints/step_00000001")
    restored, restored_profile = run_experiment(resumed_cfg, tmp_path / "restored-cold-cache")
    recovered = load_file(str(restored / "checkpoints/step_00000003/model.safetensors"))
    for key in expected:
        torch.testing.assert_close(expected[key], recovered[key], atol=0, rtol=0)
    assert restored_profile["best_dev_total"] == cached_profile["best_dev_total"]
    assert restored_profile["train_episode_cache"]["misses"] > 0


def test_bc_developer_mse_is_independent_of_variable_length_batch_partition(po_data):
    trainer = Trainer(AistheionModel(model_config()), make_dataset(po_data, "train"),
                      batch_size=2, prediction_weight=0., policy_weight=1.)
    dev = make_dataset(po_data, "dev")
    first = evaluate_developer(trainer, dev, max_batches=2, batch_size=1)
    second = evaluate_developer(trainer, dev, max_batches=1, batch_size=2)
    batch = default_collate([dev[0], dev[1]])
    with torch.no_grad():
        out = trainer.model.forward_policy(batch["rgb"], batch["proprio"], batch["actions"])
        selected = batch["policy_loss_mask"]
        expected = (out["policy"][selected] - batch["actions"][selected]).square().mean().item()
    assert first["dev/bc"] == pytest.approx(expected, abs=1e-7)
    assert second["dev/bc"] == pytest.approx(expected, abs=1e-7)
    assert first["dev/total"] == pytest.approx(second["dev/total"], abs=1e-7)


@pytest.mark.parametrize("temporal,latent,precision", [
    ("attention", False, "fp32"), ("hybrid", True, "bf16")])
def test_exact_resume_restores_masked_variable_length_training(po_data, tmp_path, temporal, latent, precision):
    dataset = make_dataset(po_data, "train")
    kwargs = {"seed": 13, "batch_size": 2, "accumulation_steps": 2, "precision": precision,
              "prediction_weight": float(latent), "policy_weight": float(not latent),
              "objective": {"name": "latent_sigreg" if latent else "pixel", "sigreg_projections": 8}}
    first = Trainer(AistheionModel(model_config(temporal)), dataset, **kwargs)
    first.step()
    checkpoint = tmp_path / "resume.pt"
    first.save(checkpoint)
    expected = [first.step(), first.step()]
    expected_rng = torch.rand(7)
    seed_all(999)
    resumed = Trainer(AistheionModel(model_config(temporal)), dataset, **kwargs)
    resumed.resume(checkpoint)
    actual = [resumed.step(), resumed.step()]
    for before, after in zip(expected, actual):
        for key in ("total", "bc", "gradient_norm", "transition_frames", "processed_transition_slots",
                    "policy_target_transitions", "prediction_target_transitions", "epoch"):
            assert before[key] == after[key], key
    for before, after in zip(first.model.parameters(), resumed.model.parameters()):
        torch.testing.assert_close(before, after, atol=0, rtol=0)
    assert first.stream.cursor == resumed.stream.cursor
    assert first.stream.epoch == resumed.stream.epoch
    assert torch.equal(expected_rng, torch.rand(7))


@pytest.mark.parametrize("change", [{"prefix_steps": 1}, {"normalize_proprio": False},
                                      {"normalize_actions": True}, {"context_length": 9}])
def test_resume_rejects_changed_history_mask_or_normalization(po_data, tmp_path, change):
    original = Trainer(AistheionModel(model_config()), make_dataset(po_data, "train"),
                       batch_size=2, prediction_weight=0., policy_weight=1.)
    checkpoint = tmp_path / "snapshot.pt"
    original.save(checkpoint)
    altered = Trainer(AistheionModel(model_config()), make_dataset({**po_data, **change}, "train"),
                      batch_size=2, prediction_weight=0., policy_weight=1.)
    with pytest.raises(ValueError, match="resume contract"):
        altered.resume(checkpoint)


def test_runner_rejects_height_mismatch_even_when_width_matches(po_data, tmp_path):
    cfg = run_config(po_data)
    cfg["model"]["image_height"] = 16
    with pytest.raises(ValueError, match="dataset dimensions"):
        run_experiment(cfg, tmp_path / "wrong-height")


@pytest.mark.parametrize("latent", [False, True])
def test_initial_snapshot_and_eval_do_not_perturb_training_or_resume(po_data, tmp_path, latent):
    cfg = run_config(po_data, latent=latent)
    baseline, _ = run_experiment(cfg, tmp_path / "baseline")
    with_initial = deepcopy(cfg)
    with_initial["train"]["save_initial"] = True
    saved, profile = run_experiment(with_initial, tmp_path / "with-initial")
    assert (saved / "initial_developer.json").is_file()
    initial = load_file(str(saved / "checkpoints/step_00000000/model.safetensors"))
    seed_all(cfg["seed"])
    fresh = AistheionModel(ModelConfig(**cfg["model"])).state_dict()
    for key in initial:
        torch.testing.assert_close(initial[key], fresh[key], atol=0, rtol=0)
    expected = load_file(str(baseline / "checkpoints/step_00000003/model.safetensors"))
    actual = load_file(str(saved / "checkpoints/step_00000003/model.safetensors"))
    assert expected.keys() == actual.keys()
    for key in expected:
        torch.testing.assert_close(expected[key], actual[key], atol=0, rtol=0)
    resumed_cfg = deepcopy(with_initial)
    resumed_cfg["resume"] = str(saved / "checkpoints/step_00000000")
    resumed, resumed_profile = run_experiment(resumed_cfg, tmp_path / "resumed-zero")
    assert not (resumed / "initial_developer.json").exists()
    recovered = load_file(str(resumed / "checkpoints/step_00000003/model.safetensors"))
    for key in expected:
        torch.testing.assert_close(expected[key], recovered[key], atol=0, rtol=0)
    assert profile["best_dev_total"] == resumed_profile["best_dev_total"]
    contract = json.loads((saved / "checkpoints/step_00000000/config.json").read_text())
    assert contract["sequence_contract"]["history_origin"] == "episode_reset"
