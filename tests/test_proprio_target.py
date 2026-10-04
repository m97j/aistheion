"""Explicit proprioception target: objective term, model outputs and diagnostic reporting."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("diagnose_latent_information", ROOT / "scripts" / "diagnose_latent_information.py")
diagnose = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diagnose)
from aistheion.models import ModelConfig, AistheionModel, loss_terms  # noqa: E402
from aistheion.models.objectives import ObjectiveConfig  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="attention", latent_dim=4, latent_hidden_dim=8)


def batch(seed=0, b=3, t=6):
    g = torch.Generator().manual_seed(seed)
    return {"rgb": torch.rand(b, t + 1, 3, 16, 16, generator=g), "proprio": torch.randn(b, t + 1, 2, generator=g),
            "actions": torch.randn(b, t, 2, generator=g)}


def test_objective_validation():
    ObjectiveConfig(name="latent_sigreg", proprio_weight=1.)
    assert ObjectiveConfig(name="latent_sigreg").proprio_weight == 0.
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", proprio_weight=-1.)
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", proprio_weight=float("inf"))
    with pytest.raises(ValueError):
        ObjectiveConfig(name="pixel", proprio_weight=1.)


@pytest.mark.parametrize("horizon", [1, 3])
def test_model_returns_the_rolled_position_prediction(horizon):
    torch.manual_seed(1)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=horizon)).eval()
    data = batch(seed=2)
    with torch.no_grad():
        out = model.forward_latent(**data)
        rolled = model.rollout_belief(out["belief"], data["actions"], horizon)
    b, t = data["actions"].shape[:2]
    assert out["next_proprio"].shape == (b, t - horizon + 1, 2)
    assert torch.equal(out["next_proprio"], model.proprio_head(rolled))
    assert torch.equal(out["next_latent"], model.latent_predictor(rolled))


def test_loss_adds_a_masked_position_term_only_when_weighted():
    torch.manual_seed(3)
    config = ModelConfig(**BASE, prediction_horizon=2)
    data = batch(seed=4, b=2, t=6)
    transition = torch.tensor([[True] * 6, [True, True, True, False, False, False]])
    observation = torch.cat((torch.ones(2, 1, dtype=torch.bool), transition), 1)
    data.update(transition_mask=transition, observation_mask=observation, policy_loss_mask=transition, prediction_loss_mask=transition)
    plain, weighted = ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8), ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8, proprio_weight=2.)
    torch.manual_seed(5)
    model = AistheionModel(config).train()
    total_plain, metrics_plain = loss_terms(model, data, 1., 0., plain)
    torch.manual_seed(5)
    model = AistheionModel(config).train()
    total_weighted, metrics_weighted = loss_terms(model, data, 1., 0., weighted)
    assert "proprio_prediction" not in metrics_plain and "proprio_prediction" in metrics_weighted
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"], observation_mask=observation)
        window = transition.unfold(1, 2, 1).all(-1)
        expected = torch.nn.functional.mse_loss(out["next_proprio"][window].float(), data["proprio"][:, 2:][window].float())
    torch.testing.assert_close(metrics_weighted["proprio_prediction"], expected)
    torch.testing.assert_close(total_weighted, total_plain + 2. * expected, rtol=1e-4, atol=1e-5)
    total_weighted.backward()
    assert model.proprio_head.weight.grad is not None and model.transition[0].weight.grad is not None


def test_diagnostic_reports_the_position_prediction_and_its_interventions():
    torch.manual_seed(6)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).eval()
    data = batch(seed=7, t=5)
    with torch.no_grad():
        stages = diagnose.forward_stages(model, data["rgb"], data["proprio"], data["actions"])
    assert stages["next_proprio"].shape == (3, 4, 2)
    diagnostics = diagnose.Diagnostics(model, (1, 2))
    diagnostics.add_batch(data, torch.randperm(15, generator=torch.Generator().manual_seed(0)))
    report = diagnostics.report()
    section = report["proprio_prediction"]
    assert section["elements"] == 3 * 4 * 2 and section["prediction_over_persistence"] > 0
    assert set(section["interventions"]) == set(diagnose.INTERVENTIONS)
    assert section["interventions"]["candidate_zero"]["prediction_shift_over_persistence"] >= 0
    objective = {"name": "latent_sigreg", "sigreg_weight": .09, "sigreg_knots": 5, "sigreg_projections": 8,
                 "action_conditioning": True, "variance_weight": 0., "proprio_weight": 1.}
    directions = torch.randn(4, 8)
    with torch.enable_grad():
        measured = diagnose.gradient_norms(model, data, objective, 1., directions)
    assert "proprio" in measured["term_values"] and measured["objective_weights"]["proprio_weight"] == 1.
    assert measured["gradient_norms"]["proprio"]["transition"]["l2"] > 0
