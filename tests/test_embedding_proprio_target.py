"""Explicit proprioception target on the projected embedding: head, objective term and diagnostic reporting."""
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
from aistheion.models.core import unique_parameters  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="attention", latent_dim=4, latent_hidden_dim=8)


def batch(seed=0, b=2, t=5):
    g = torch.Generator().manual_seed(seed)
    return {"rgb": torch.rand(b, t + 1, 3, 16, 16, generator=g), "proprio": torch.randn(b, t + 1, 2, generator=g),
            "actions": torch.randn(b, t, 2, generator=g)}


def test_validation():
    ObjectiveConfig(name="latent_sigreg", embedding_proprio_weight=1.)
    assert ObjectiveConfig(name="latent_sigreg").embedding_proprio_weight == 0.
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", embedding_proprio_weight=-1.)
    with pytest.raises(ValueError):
        ObjectiveConfig(name="pixel", embedding_proprio_weight=1.)
    with pytest.raises(ValueError):
        ModelConfig(**BASE, embedding_proprio_head="yes")
    with pytest.raises(ValueError):
        ModelConfig(**{**BASE, "latent_dim": 0}, embedding_proprio_head=True)
    with pytest.raises(ValueError):
        loss_terms(AistheionModel(ModelConfig(**BASE)), batch(), 1., 0., ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8, embedding_proprio_weight=1.))


def test_head_adds_only_its_own_parameters_and_keeps_the_seeded_initialization():
    torch.manual_seed(3)
    without = AistheionModel(ModelConfig(**BASE))
    torch.manual_seed(3)
    with_head = AistheionModel(ModelConfig(**BASE, embedding_proprio_head=True))
    assert unique_parameters(with_head) == unique_parameters(without) + 4 * 2 + 2
    for (name, a), (_, b) in zip(without.named_parameters(), [(n, p) for n, p in with_head.named_parameters() if not n.startswith("embedding_proprio_head")]):
        torch.testing.assert_close(a, b, msg=name)
    out = with_head.forward_latent(*[batch()[k] for k in ("rgb", "proprio", "actions")])
    assert out["embedding_proprio"].shape == (2, 6, 2) and "embedding_proprio" not in without.forward_latent(*[batch()[k] for k in ("rgb", "proprio", "actions")])


def test_term_matches_a_direct_computation_and_reaches_the_projector_and_encoder_but_not_the_transition():
    torch.manual_seed(1)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2, embedding_proprio_head=True)).train()
    data = batch(seed=2)
    objective = ObjectiveConfig(name="latent_sigreg", sigreg_weight=0., sigreg_knots=5, sigreg_projections=8, embedding_proprio_weight=3.)
    total, metrics = loss_terms(model, data, 1., 0., objective)
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
        expected = (out["embedding_proprio"] - data["proprio"]).square().mean()
    torch.testing.assert_close(metrics["embedding_proprio_prediction"], expected)
    torch.testing.assert_close(total, metrics["latent_prediction"] + 3. * metrics["embedding_proprio_prediction"])
    model.zero_grad()
    (3. * metrics["embedding_proprio_prediction"]).backward(retain_graph=True)
    assert model.embedding_proprio_head.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.latent_projector.parameters())
    assert model.vision.patch.weight.grad is not None and model.vision.patch.weight.grad.abs().sum() > 0
    assert model.transition[0].weight.grad is None or model.transition[0].weight.grad.abs().sum() == 0


def test_diagnostic_reports_the_embedding_position_term_and_its_gradient():
    torch.manual_seed(6)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2, embedding_proprio_head=True)).eval()
    data = batch(seed=7, b=3, t=5)
    diagnostics = diagnose.Diagnostics(model, (1, 2))
    diagnostics.add_batch(data, torch.randperm(15, generator=torch.Generator().manual_seed(0)))
    section = diagnostics.report()["embedding_proprio_prediction"]
    assert section["elements"] == 3 * 6 * 2 and section["prediction_over_batch_mean"] > 0
    plain = diagnose.Diagnostics(AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).eval(), (1, 2))
    plain.add_batch(data, torch.randperm(15, generator=torch.Generator().manual_seed(0)))
    assert plain.report()["embedding_proprio_prediction"] is None
    objective = {"name": "latent_sigreg", "sigreg_weight": .09, "sigreg_knots": 5, "sigreg_projections": 8, "action_conditioning": True,
                 "variance_weight": 0., "proprio_weight": 0., "pixel_weight": 0., "reconstruction_weight": 0., "embedding_proprio_weight": 1.}
    with torch.enable_grad():
        measured = diagnose.gradient_norms(model, data, objective, 1., torch.randn(4, 8))
    norms = measured["gradient_norms"]
    assert "embedding_proprio" in norms and norms["embedding_proprio"]["embedding_proprio_head"]["l2"] > 0
    assert norms["embedding_proprio"]["latent_projector"]["l2"] > 0 and norms["embedding_proprio"]["vision.patch"]["l2"] > 0
    assert norms["embedding_proprio"]["transition"]["l2"] == 0 and norms["embedding_proprio"]["backbone"]["l2"] == 0
    assert norms["prediction"]["embedding_proprio_head"]["l2"] == 0 and norms["objective_total"]["embedding_proprio_head"]["l2"] > 0
    assert sum(measured["parameter_counts"].values()) == unique_parameters(model)
