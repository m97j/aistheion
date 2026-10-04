"""Reconstruction of the current frame from the pooled feature: objective term, model output and diagnostic."""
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
            vision_pool="attention", latent_dim=4, latent_hidden_dim=8, pixel_head="conv")


def batch(seed=0, b=3, t=6):
    g = torch.Generator().manual_seed(seed)
    return {"rgb": torch.rand(b, t + 1, 3, 16, 16, generator=g), "proprio": torch.randn(b, t + 1, 2, generator=g),
            "actions": torch.randn(b, t, 2, generator=g)}


def test_objective_validation():
    ObjectiveConfig(name="latent_sigreg", reconstruction_weight=3.)
    assert ObjectiveConfig(name="latent_sigreg").reconstruction_weight == 0.
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", reconstruction_weight=-1.)
    with pytest.raises(ValueError):
        ObjectiveConfig(name="pixel", reconstruction_weight=1.)


def test_model_returns_the_pooled_feature():
    torch.manual_seed(1)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).eval()
    data = batch(seed=2)
    with torch.no_grad():
        out = model.forward_latent(**data)
        pooled = model.vision.pool(model.vision.tokens(data["rgb"]))
    assert out["pooled"].shape == (3, 7, 8)
    assert torch.equal(out["pooled"], pooled)


def test_loss_adds_a_masked_reconstruction_term_only_when_weighted_and_bypasses_the_belief_path():
    torch.manual_seed(3)
    config = ModelConfig(**BASE, prediction_horizon=2)
    data = batch(seed=4, b=2, t=6)
    transition = torch.tensor([[True] * 6, [True, True, True, False, False, False]])
    observation = torch.cat((torch.ones(2, 1, dtype=torch.bool), transition), 1)
    data.update(transition_mask=transition, observation_mask=observation, policy_loss_mask=transition, prediction_loss_mask=transition)
    plain = ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8)
    weighted = ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8, reconstruction_weight=3.)
    torch.manual_seed(5)
    model = AistheionModel(config).train()
    total_plain, metrics_plain = loss_terms(model, data, 1., 0., plain)
    torch.manual_seed(5)
    model = AistheionModel(config).train()
    total_weighted, metrics_weighted = loss_terms(model, data, 1., 0., weighted)
    assert "reconstruction" not in metrics_plain and "reconstruction" in metrics_weighted
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"], observation_mask=observation)
        rendered = model.pixel_head(out["pooled"]).sigmoid().reshape(2, 7, 3, 16, 16)
        expected = torch.nn.functional.mse_loss(rendered[observation].float(), data["rgb"][observation].float())
    torch.testing.assert_close(metrics_weighted["reconstruction"], expected)
    torch.testing.assert_close(total_weighted, total_plain + 3. * expected, rtol=1e-4, atol=1e-5)
    # The term alone reaches the encoder and the head but not the belief path.
    model.zero_grad(set_to_none=True)
    (3. * metrics_weighted["reconstruction"]).backward(retain_graph=True)
    assert model.vision.patch.weight.grad is not None and model.pixel_head.stem.weight.grad is not None
    assert model.transition[0].weight.grad is None and model.latent_projector.net[0].weight.grad is None if hasattr(model.latent_projector, "net") else True


def test_diagnostic_reports_the_reconstruction_and_its_interventions():
    torch.manual_seed(6)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).eval()
    data = batch(seed=7, t=5)
    with torch.no_grad():
        stages = diagnose.forward_stages(model, data["rgb"], data["proprio"], data["actions"])
    assert stages["reconstruction"].shape == (3, 6, 3, 16, 16)
    diagnostics = diagnose.Diagnostics(model, (1, 2))
    diagnostics.add_batch(data, torch.randperm(15, generator=torch.Generator().manual_seed(0)))
    report = diagnostics.report()
    section = report["reconstruction"]
    assert section["elements"] == 3 * 6 * 3 * 16 * 16 and section["prediction_over_mean_frame"] > 0
    assert set(section["interventions"]) == set(diagnose.INTERVENTIONS)
    assert section["interventions"]["candidate_zero"]["prediction_over_factual_prediction"] == pytest.approx(1.)
    assert section["interventions"]["rgb_roll_batch"]["prediction_shift_over_mean_frame"] >= 0
    objective = {"name": "latent_sigreg", "sigreg_weight": .09, "sigreg_knots": 5, "sigreg_projections": 8,
                 "action_conditioning": True, "variance_weight": 0., "proprio_weight": 0., "pixel_weight": 0., "reconstruction_weight": 4.}
    directions = torch.randn(4, 8)
    with torch.enable_grad():
        measured = diagnose.gradient_norms(model, data, objective, 1., directions)
    assert "reconstruction" in measured["term_values"] and measured["objective_weights"]["reconstruction_weight"] == 4.
    assert measured["gradient_norms"]["reconstruction"]["pixel_head"]["l2"] > 0
    assert measured["gradient_norms"]["reconstruction"]["transition"]["l2"] == 0
