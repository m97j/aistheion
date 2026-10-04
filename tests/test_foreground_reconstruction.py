"""Foreground-weighted reconstruction: weights, objective term and diagnostic reporting."""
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
from aistheion.models.objectives import ObjectiveConfig, foreground_weights  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="attention", latent_dim=4, latent_hidden_dim=8, pixel_head="conv")


def batch(seed=0, b=2, t=5):
    g = torch.Generator().manual_seed(seed)
    return {"rgb": torch.rand(b, t + 1, 3, 16, 16, generator=g), "proprio": torch.randn(b, t + 1, 2, generator=g),
            "actions": torch.randn(b, t, 2, generator=g)}


def test_validation():
    ObjectiveConfig(name="latent_sigreg", reconstruction_weight=1., reconstruction_weighting="foreground")
    assert ObjectiveConfig(name="latent_sigreg").reconstruction_weighting == "uniform"
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", reconstruction_weighting="objects")


def test_weights_follow_deviation_from_the_mean_frame_and_average_to_one():
    rgb = torch.ones(2, 3, 3, 16, 16)
    rgb[0, 0, :, 2:6, 2:6] = 0.  # one dark object in one frame
    mask = torch.ones(2, 3, dtype=torch.bool)
    w = foreground_weights(rgb, mask)
    assert w.shape == (6, 1, 16, 16)
    assert torch.isclose(w.mean(), torch.tensor(1.))
    assert w[0, 0, 3, 3] > w[0, 0, 10, 10] and w[1, 0, 10, 10] < 1e-6 or w[0, 0, 3, 3] > 10 * w[0, 0, 10, 10]


def test_foreground_term_differs_from_uniform_and_reaches_the_encoder():
    torch.manual_seed(1)
    config = ModelConfig(**BASE, prediction_horizon=2)
    data = batch(seed=2)
    uniform = ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8, reconstruction_weight=2.)
    foreground = ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8, reconstruction_weight=2., reconstruction_weighting="foreground")
    torch.manual_seed(3)
    model = AistheionModel(config).train()
    _, mu = loss_terms(model, data, 1., 0., uniform)
    torch.manual_seed(3)
    model = AistheionModel(config).train()
    total, mf = loss_terms(model, data, 1., 0., foreground)
    assert torch.isfinite(mf["reconstruction"]) and not torch.isclose(mf["reconstruction"], mu["reconstruction"])
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
        rendered = model.pixel_head(out["pooled"]).sigmoid().reshape(2, 6, 3, 16, 16)
        mask = torch.ones(2, 6, dtype=torch.bool)
        expected = ((rendered - data["rgb"]).square()[mask] * foreground_weights(data["rgb"], mask)).mean()
    torch.testing.assert_close(mf["reconstruction"], expected)
    total.backward()
    assert model.vision.patch.weight.grad is not None and model.transition[0].weight.grad is not None


def test_diagnostic_reports_the_foreground_weighted_reconstruction():
    torch.manual_seed(6)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).eval()
    data = batch(seed=7, b=3, t=5)
    diagnostics = diagnose.Diagnostics(model, (1, 2))
    diagnostics.add_batch(data, torch.randperm(15, generator=torch.Generator().manual_seed(0)))
    section = diagnostics.report()["reconstruction"]
    assert section["foreground_weighted_mse"]["prediction"] > 0 and section["foreground_weighted_mse"]["prediction_over_mean_frame"] > 0
    objective = {"name": "latent_sigreg", "sigreg_weight": .09, "sigreg_knots": 5, "sigreg_projections": 8, "action_conditioning": True,
                 "variance_weight": 0., "proprio_weight": 0., "pixel_weight": 0., "reconstruction_weight": 4., "reconstruction_weighting": "foreground"}
    with torch.enable_grad():
        measured = diagnose.gradient_norms(model, data, objective, 1., torch.randn(4, 8))
    assert measured["gradient_norms"]["reconstruction"]["pixel_head"]["l2"] > 0
