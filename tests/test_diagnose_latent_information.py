"""Offline checks for the information-content diagnostic: no data, no network."""
import importlib.util
import math
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("diagnose_latent_information",
                                               ROOT / "scripts" / "diagnose_latent_information.py")
diagnose = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diagnose)
import qualify_predictive_learning as qualify  # noqa: E402
from aistheion.models import ModelConfig, AistheionModel, unique_parameters  # noqa: E402

CONFIG = ModelConfig(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1,
                     mlp_ratio=2, vision_pool="attention", latent_dim=4, latent_hidden_dim=8)
OBJECTIVE = {"name": "latent_sigreg", "sigreg_weight": .09, "sigreg_knots": 5, "sigreg_projections": 8,
             "action_conditioning": True, "variance_weight": 1., "variance_target_std": 1.,
             "variance_epsilon": 1e-4}


def make(seed=0):
    torch.manual_seed(seed)
    model = AistheionModel(CONFIG).eval()
    batch = {"rgb": torch.rand(3, 5, 3, 16, 16), "proprio": torch.randn(3, 5, 2),
             "actions": torch.randn(3, 4, 2)}
    return model, batch


def test_stage_replay_matches_forward_latent():
    model, batch = make()
    with torch.no_grad():
        stages = diagnose.forward_stages(model, batch["rgb"], batch["proprio"], batch["actions"])
        out = model.forward_latent(batch["rgb"], batch["proprio"], batch["actions"])
    for key in ("belief", "embeddings", "next_latent", "target_latent"):
        assert torch.equal(stages[key], out[key])
    assert stages["tokens"].shape == (3, 5, 4, 8)


def test_candidate_intervention_matches_qualify_predictor_and_keeps_belief():
    model, batch = make()
    zeros = torch.zeros_like(batch["actions"])
    with torch.no_grad():
        fact = diagnose.forward_stages(model, batch["rgb"], batch["proprio"], batch["actions"])
        zero = diagnose.forward_stages(model, batch["rgb"], batch["proprio"], batch["actions"], candidate=zeros)
        expected = qualify.predict_candidate(model, fact["belief"], zeros)
    assert torch.equal(zero["next_latent"], expected)
    assert torch.equal(zero["belief"], fact["belief"])
    with pytest.raises(ValueError):
        diagnose.forward_stages(model, batch["rgb"], batch["proprio"], batch["actions"], previous=zeros[:, :1])


def test_uniform_query_gives_maximal_attention_entropy():
    model, batch = make()
    with torch.no_grad():
        model.vision.spatial_pool.query.zero_()
        weights = diagnose.pool_attention_weights(model, model.vision.tokens(batch["rgb"]))
    entropy = diagnose.AttentionEntropy()
    entropy.add(weights)
    report = entropy.report()
    assert (report["tokens_per_frame"], report["heads"], report["frame_head_count"]) == (4, 2, 30)
    assert report["normalized_entropy"] == pytest.approx(1., abs=1e-6)
    assert report["mean_max_weight"] == pytest.approx(.25, abs=1e-6)
    assert diagnose.AttentionEntropy().report() is None


def test_element_moments_and_accumulator():
    moments = diagnose.ElementMoments()
    constant = torch.ones(6, 3)
    moments.add(constant[:3])
    moments.add(constant[3:])
    report = moments.report()
    assert report["observation_exposures"] == 6 and report["elements"] == 3
    assert report["across_observation_std_mean"] == 0.
    moments = diagnose.ElementMoments()
    moments.add(torch.tensor([[0., 0.], [2., 2.]]))
    assert moments.report()["across_observation_std_mean"] == pytest.approx(1.)
    accumulator = diagnose.Accumulator()
    accumulator.add(4, a=2., b=6.)
    assert accumulator.mse() == {"a": .5, "b": 1.5}
    with pytest.raises(ValueError):
        accumulator.add(1, a=float("nan"))


def test_diagnostics_report_is_internally_consistent():
    model, batch = make()
    diagnostics = diagnose.Diagnostics(model, (1, 2))
    permutation = torch.randperm(12, generator=torch.Generator().manual_seed(0))
    diagnostics.add_batch(batch, permutation)
    report = diagnostics.report()
    assert report["horizons"]["1"]["mse"] == pytest.approx(report["factual"]["mse"])
    assert report["horizons"]["2"]["elements"] == 3 * 3 * 4
    position = report["per_position"]
    weighted = sum(p * e for p, e in zip(position["prediction_mse"], position["elements_per_position"]))
    assert weighted / sum(position["elements_per_position"]) == pytest.approx(report["factual"]["mse"]["prediction"])
    assert set(report["interventions"]) == set(diagnose.INTERVENTIONS)
    assert report["interventions"]["candidate_zero"]["mse"]["belief_shift"] == 0.
    assert report["interventions"]["rgb_roll_batch"]["mse"]["belief_shift"] > 0.
    assert report["interventions"]["candidate_shuffle"]["prediction_shift_over_prediction_variance"] >= 0.
    assert report["stages"]["belief"]["dimension"] == 8 and report["tokens"]["elements"] == 4 * 8
    assert report["pool_attention"]["tokens_per_frame"] == 4
    assert 0 <= report["candidate_shuffle_changed_fraction_mean"] <= 1
    with pytest.raises(ValueError):
        diagnose.Diagnostics(model, (1,)).report()


def test_gradient_groups_cover_parameters_and_separate_terms():
    model, batch = make()
    directions = torch.randn(4, 8, generator=torch.Generator().manual_seed(1))
    with torch.enable_grad():
        result = diagnose.gradient_norms(model, batch, OBJECTIVE, 1., directions)
    assert sum(result["parameter_counts"].values()) == unique_parameters(model)
    assert set(result["gradient_norms"]) == {"prediction", "sigreg", "variance_floor", "proprio", "pixel", "reconstruction", "objective_total"}
    for term, norms in result["gradient_norms"].items():
        assert math.isfinite(norms["total_l2"])
        assert norms["other"]["l2"] == 0.
        assert norms["other"]["parameters_without_gradient"] == norms["other"]["parameter_tensors"]
        if term not in ("proprio", "pixel", "reconstruction"):  # the head terms do not act through the projector
            assert norms["latent_projector"]["l2"] > 0.
    assert result["gradient_norms"]["proprio"]["proprio_head"]["l2"] > 0.
    assert result["gradient_norms"]["proprio"]["latent_projector"]["l2"] == 0.
    assert result["gradient_norms"]["pixel"]["pixel_head"]["l2"] > 0.
    assert result["gradient_norms"]["pixel"]["latent_projector"]["l2"] == 0.
    assert result["gradient_norms"]["prediction"]["pixel_head"]["l2"] == 0.
    assert result["gradient_norms"]["reconstruction"]["pixel_head"]["l2"] > 0.
    assert result["gradient_norms"]["reconstruction"]["transition"]["l2"] == 0.
    assert result["gradient_norms"]["reconstruction"]["backbone"]["l2"] == 0.
    assert result["gradient_norms"]["reconstruction"]["vision.patch"]["l2"] > 0.
    assert result["gradient_norms"]["variance_floor"]["transition"]["l2"] == 0.
    assert result["gradient_norms"]["sigreg"]["backbone"]["l2"] == 0.
    assert result["gradient_norms"]["prediction"]["transition"]["l2"] > 0.
    assert all(parameter.grad is None for parameter in model.parameters())
    mean = diagnose._mean_gradient_norms([result, result])
    assert mean["prediction"]["total_l2"] == pytest.approx(result["gradient_norms"]["prediction"]["total_l2"])
    assert diagnose._mean_gradient_norms([]) is None


def test_ema_targets_use_target_coordinates_and_skip_frozen_parameters():
    torch.manual_seed(1)
    config = ModelConfig(**{**CONFIG.__dict__, "target_mode": "ema"})
    model = AistheionModel(config).eval()
    batch = {"rgb": torch.rand(3, 5, 3, 16, 16), "proprio": torch.randn(3, 5, 2), "actions": torch.randn(3, 4, 2)}
    with torch.no_grad():
        stages = diagnose.forward_stages(model, batch["rgb"], batch["proprio"], batch["actions"])
        out = model.forward_latent(batch["rgb"], batch["proprio"], batch["actions"])
    assert torch.equal(stages["target_latent"], out["target_latent"])
    assert torch.equal(stages["target_all"][:, 1:], out["target_latent"])
    diagnostics = diagnose.Diagnostics(model, (1,))
    diagnostics.add_batch(batch, torch.randperm(12, generator=torch.Generator().manual_seed(0)))
    report = diagnostics.report()
    assert report["target_coordinate_system"] == "ema-target"
    assert "target_embeddings" in report["stages"]
    expected = float((stages["target_all"][:, :-1] - stages["target_all"][:, 1:]).double().square().mean())
    assert report["factual"]["mse"]["persistence"] == pytest.approx(expected)
    directions = torch.randn(4, 8, generator=torch.Generator().manual_seed(2))
    with torch.enable_grad():
        result = diagnose.gradient_norms(model, batch, OBJECTIVE, 1., directions)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert sum(result["parameter_counts"].values()) == trainable < unique_parameters(model)


def test_snapshot_argument_parsing():
    label, path = diagnose.parse_snapshot("initial=some/dir")
    assert label == "initial" and path == Path("some/dir")
    for bad in ("nolabel", "=path", "label="):
        with pytest.raises(Exception):
            diagnose.parse_snapshot(bad)
