"""The cue availability probe reads linearly separable information and nothing else, on whole groups."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

spec = importlib.util.spec_from_file_location("probe_cue_availability", Path(__file__).resolve().parents[1] / "scripts" / "probe_cue_availability.py")
probe = importlib.util.module_from_spec(spec); spec.loader.exec_module(probe)


def test_grouped_folds_keep_groups_whole_and_cover_every_fold():
    groups = np.array([f"g{i // 2}" for i in range(40)])
    folds = probe.grouped_folds(groups, 8, seed=3)
    assert folds.shape == (40,) and set(folds.tolist()) == set(range(8))
    for g in set(groups):
        assert len(set(folds[groups == g].tolist())) == 1


def test_probe_reads_a_separable_direction_and_not_random_labels():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(160, 32)); y = np.where(X[:, 3] > 0, 1.0, -1.0)
    groups = np.array([f"f{i // 2}" for i in range(160)]); strata = np.array(["a", "b"] * 80)
    good = probe.ridge_probe_cv(X, y, groups, strata=strata)
    assert good["accuracy"] >= 0.9 and good["n"] == 160 and set(good["by_stratum"]) == {"a", "b"}
    assert good["wilson95"][0] > 0.8
    bad = probe.ridge_probe_cv(X, rng.permutation(y), groups)
    assert bad["accuracy"] <= 0.68
    with pytest.raises(ValueError):
        probe.ridge_probe_cv(X, np.zeros(160), groups)


def test_pair_contrast_probe_and_separation_read_a_consistent_pair_direction():
    rng = np.random.RandomState(5)
    n_pairs = 60; base = rng.normal(size=(n_pairs, 16)) * 3.0; cue = np.zeros(16); cue[2] = 1.0
    features = np.zeros((2 * n_pairs, 16)); pairs = []; families = []
    for k in range(n_pairs):
        features[2 * k] = base[k] - 0.5 * cue + rng.normal(size=16) * 0.01
        features[2 * k + 1] = base[k] + 0.5 * cue + rng.normal(size=16) * 0.01
        pairs.append((2 * k, 2 * k + 1, f"fam{k}", "t")); families += [f"fam{k}", f"fam{k}"]
    consistent = probe.pair_contrast_probe(features, pairs, strata=True)
    assert consistent["accuracy"] >= 0.95 and consistent["n"] == 2 * n_pairs and "t" in consistent["by_stratum"]
    sep = probe.separation_statistics(features, pairs, families)
    assert 0.9 < sep["within_pair_median"] < 1.1 and sep["within_over_across"] < 0.5 and sep["within_pair_relative_median"] > 0.05
    # the same magnitude of difference in a family-specific direction is not linearly available
    scrambled = features.copy()
    for k in range(n_pairs):
        direction = rng.normal(size=16); direction /= np.linalg.norm(direction)
        scrambled[2 * k] = base[k] - 0.5 * direction; scrambled[2 * k + 1] = base[k] + 0.5 * direction
    assert probe.pair_contrast_probe(scrambled, pairs)["accuracy"] <= 0.7
    # identical sides: separation at zero
    same = np.repeat(base, 2, axis=0)
    assert probe.separation_statistics(same, pairs, families)["within_pair_median"] == 0.0


def test_random_init_overrides_and_initial_standardization_calibration(tmp_path):
    import json
    from aistheion.models import ModelConfig
    base = ModelConfig(image_size=32, image_height=48, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1,
                       proprio_dim=2, action_dim=2, latent_dim=16, latent_hidden_dim=32, pixel_head="linear", vision_pool="attention")
    from dataclasses import asdict
    snapshot = tmp_path / "snap"; snapshot.mkdir()
    (snapshot / "config.json").write_text(json.dumps({"model": asdict(base)}), encoding="utf-8")
    assert probe.parse_overrides("vision_standardization=initial;fusion_normalization=rms;width=16") == {"vision_standardization": "initial", "fusion_normalization": "rms", "width": 16}
    plain, _ = probe.random_model(snapshot, 7)
    variant, cfg = probe.random_model(snapshot, 7, {"vision_standardization": "initial"})
    assert cfg["model"]["vision_standardization"] == "initial" and int(variant.vision.initial_standardized) == 0
    frames = [torch.rand(1, 5, 3, 48, 32) for _ in range(3)]
    assert probe.calibrate_initial_standardization(plain, frames) is False
    assert probe.calibrate_initial_standardization(variant, frames) is True and not variant.training
    pooled = variant.encode(torch.cat(frames, dim=0))[:, :, :].reshape(-1, 16)
    # after the fold the pooled feature has unit spread per dimension over the calibration observations
    assert torch.allclose(pooled.std(dim=0, unbiased=False), torch.ones(16), atol=0.2)
    assert probe.calibrate_initial_standardization(variant, frames) is False


def test_episode_features_have_the_documented_shapes():
    from aistheion.models import ModelConfig, AistheionModel
    config = ModelConfig(image_size=32, image_height=48, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1,
                         proprio_dim=2, action_dim=2, latent_dim=16, latent_hidden_dim=32, pixel_head="linear")
    torch.manual_seed(0)
    model = AistheionModel(config).eval()
    cfg = {"sequence_contract": {"normalize_proprio": True, "normalize_actions": False}, "normalization": {"proprio": {"mean": [0.0, 0.0], "std": [1.0, 1.0]}}}
    rgb = np.random.RandomState(1).randint(0, 256, size=(12, 3, 48, 32), dtype=np.uint8)
    proprio = np.random.RandomState(2).normal(size=(12, 2)).astype(np.float32); actions = np.random.RandomState(3).uniform(-1, 1, size=(11, 2)).astype(np.float32)
    vectors = probe.episode_features(model, cfg, rgb, proprio, actions, decision_tick=8, panel_rows=16)
    assert vectors["pixels_panel_tick0"].shape == (3 * 16 * 32,)
    assert vectors["encoder_ticks_0_1"].shape == (32,) and vectors["encoder_tick_blank"].shape == (16,) and vectors["_encoder_tick0"].shape == (16,)
    assert vectors["belief_tick_1"].shape == (16,) and vectors["belief_tick_5"].shape == (16,) and vectors["belief_tick_decision"].shape == (16,)
    assert np.isfinite(vectors["belief_tick_decision"]).all()


def test_pair_label_can_be_the_first_or_last_cue_value():
    conflict = {"required_target": 0, "cue_values": [1, 0]}
    assert probe.label_of(conflict, "required_target") == 0
    assert probe.label_of(conflict, "first_cue_value") == 1
    assert probe.label_of(conflict, "last_cue_value") == 0
    retained = {"required_target": 1, "cue_values": [1]}
    assert probe.label_of(retained, "first_cue_value") == probe.label_of(retained, "last_cue_value") == 1
    with pytest.raises(KeyError):
        probe.label_of(retained, "missing")
