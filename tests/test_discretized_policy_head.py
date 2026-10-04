"""The discretized (classification) policy adapter: configuration, bounded decoded actions on every interface, the
cross-entropy objective with gradients to the head, the reported decoded MSE, and the unchanged deterministic head."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.models import ModelConfig, AistheionModel  # noqa: E402
from aistheion.models.objectives import loss_terms  # noqa: E402
from aistheion.models.core import DiscretizedPolicyHead  # noqa: E402

BASE = dict(image_size=16, image_height=24, patch_size=8, width=16, heads=2, vision_pool="mean", temporal_layers=2, latent_dim=8, latent_hidden_dim=16)


def batch(seed=0, b=2, t=5):
    g = torch.Generator().manual_seed(seed)
    return {"rgb": torch.rand(b, t + 1, 3, 24, 16, generator=g), "proprio": torch.rand(b, t + 1, 2, generator=g) - .5,
            "actions": (torch.rand(b, t, 2, generator=g) * 2 - 1), "policy_loss_mask": torch.ones(b, t, dtype=torch.bool), "prediction_loss_mask": torch.ones(b, t, dtype=torch.bool)}


def test_configuration_and_head_shapes():
    with pytest.raises(ValueError):
        ModelConfig(**BASE, policy_head="mixture")
    with pytest.raises(ValueError):
        ModelConfig(**BASE, policy_head="discretized", policy_bins=2)
    head = DiscretizedPolicyHead(16, 2, 21)
    logits = head(torch.randn(3, 4, 16))
    assert logits.shape == (3, 4, 2, 21)
    actions = head.decode(logits)
    assert actions.shape == (3, 4, 2) and float(actions.abs().max()) <= 1
    targets = head.targets(torch.tensor([[-1., 1.], [0., 0.05], [2., -2.]]))
    assert targets.tolist() == [[0, 20], [10, 10], [20, 0]]


def test_every_interface_returns_bounded_decoded_actions_and_logits_only_where_trained():
    torch.manual_seed(3)
    model = AistheionModel(ModelConfig(**BASE, policy_head="discretized", policy_bins=11)).eval()
    data = batch()
    out = model.forward_policy(data["rgb"], data["proprio"], data["actions"])
    assert out["policy"].shape == (2, 5, 2) and out["policy_logits"].shape == (2, 5, 2, 11) and float(out["policy"].abs().max()) <= 1
    torch.testing.assert_close(out["policy"], model.policy.decode(out["policy_logits"]))
    belief, actions, _ = model.observe(data["rgb"][:, :1], data["proprio"][:, :1], torch.zeros(2, 1, 2))
    assert actions.shape == (2, 1, 2) and float(actions.abs().max()) <= 1
    latent = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
    assert latent["policy_logits"].shape == (2, 5, 2, 11) and float(latent["policy"].abs().max()) <= 1
    plain = AistheionModel(ModelConfig(**BASE)).eval()
    assert "policy_logits" not in plain.forward_policy(data["rgb"], data["proprio"], data["actions"])
    assert plain.forward_latent(data["rgb"], data["proprio"], data["actions"])["policy_logits"] is None


def test_cross_entropy_objective_trains_the_head_and_reports_decoded_mse():
    torch.manual_seed(4)
    model = AistheionModel(ModelConfig(**BASE, policy_head="discretized", policy_bins=11))
    data = batch()
    total, metrics = loss_terms(model, data, prediction_weight=0., policy_weight=1.)
    assert set(metrics) >= {"total", "bc", "bc_mse", "belief_std"} and float(metrics["bc"]) > 0 and float(metrics["bc_mse"]) >= 0
    total.backward()
    assert model.policy.net[-1].weight.grad is not None and float(model.policy.net[-1].weight.grad.abs().sum()) > 0
    # The trained term is the cross-entropy of the bins, not the MSE; masking selects before reduction.
    masked = dict(data); masked["policy_loss_mask"] = data["policy_loss_mask"].clone(); masked["policy_loss_mask"][:, -2:] = False
    _, metrics_masked = loss_terms(model, masked, prediction_weight=0., policy_weight=1.)
    assert float(metrics_masked["bc"]) != float(metrics["bc"])
    plain = AistheionModel(ModelConfig(**BASE))
    _, plain_metrics = loss_terms(plain, data, prediction_weight=0., policy_weight=1.)
    assert float(plain_metrics["bc"]) == float(plain_metrics["bc_mse"])
    # Latent and pixel objectives carry the same terms.
    _, latent_metrics = loss_terms(model, data, prediction_weight=1., policy_weight=1., objective={"name": "latent_sigreg", "sigreg_projections": 8, "sigreg_weight": 0.})
    assert "bc_mse" in latent_metrics and float(latent_metrics["bc"]) > 0
    _, pixel_metrics = loss_terms(model, data, prediction_weight=1., policy_weight=1.)
    assert "bc_mse" in pixel_metrics


def test_deterministic_head_state_dict_is_unchanged_by_the_option():
    torch.manual_seed(5)
    keys = set(AistheionModel(ModelConfig(**BASE)).state_dict())
    assert "policy.0.weight" in keys and not any(k.startswith("policy.net") for k in keys)
    discretized = set(AistheionModel(ModelConfig(**BASE, policy_head="discretized")).state_dict())
    assert "policy.centers" in discretized and "policy.net.2.weight" in discretized
