"""Multi-tick prediction horizon: rollout semantics, loss masking and diagnostic agreement."""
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
import qualify_predictive_learning as qualify  # noqa: E402
from aistheion.models import ModelConfig, AistheionModel, loss_terms, unique_parameters  # noqa: E402
from aistheion.models.objectives import ObjectiveConfig  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="flatten", latent_dim=4, latent_hidden_dim=8)
OBJECTIVE = ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8)


def batch(seed=0, b=3, t=6):
    g = torch.Generator().manual_seed(seed)
    return {"rgb": torch.rand(b, t + 1, 3, 16, 16, generator=g), "proprio": torch.randn(b, t + 1, 2, generator=g),
            "actions": torch.randn(b, t, 2, generator=g)}


def test_configuration_validation_and_no_parameter_change():
    assert ModelConfig(**BASE).prediction_horizon == 1
    ModelConfig(**BASE, prediction_horizon=4)
    for bad in (0, -1, 2.0, True):
        with pytest.raises(ValueError):
            ModelConfig(**BASE, prediction_horizon=bad)
    torch.manual_seed(1)
    plain = AistheionModel(ModelConfig(**BASE))
    torch.manual_seed(1)
    long = AistheionModel(ModelConfig(**BASE, prediction_horizon=4))
    assert unique_parameters(plain) == unique_parameters(long)
    for key, value in plain.state_dict().items():
        assert torch.equal(value, long.state_dict()[key])


def test_horizon_one_is_the_adjacent_tick_prediction():
    torch.manual_seed(2)
    model = AistheionModel(ModelConfig(**BASE)).eval()
    data = batch(seed=3)
    with torch.no_grad():
        out = model.forward_latent(**data)
        belief = out["belief"]
        manual = model.latent_predictor(belief + model.transition(torch.cat((belief, data["actions"]), -1)))
    assert out["horizon"] == 1 and torch.equal(out["next_latent"], manual)
    assert torch.equal(out["target_latent"], out["embeddings"][:, 1:])


@pytest.mark.parametrize("horizon", [2, 4])
def test_multi_tick_rollout_matches_manual_open_loop(horizon):
    torch.manual_seed(4)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=horizon)).eval()
    data = batch(seed=5, t=6)
    with torch.no_grad():
        out = model.forward_latent(**data)
        b, t = data["actions"].shape[:2]
        assert out["next_latent"].shape == (b, t - horizon + 1, 4)
        assert torch.equal(out["target_latent"], out["embeddings"][:, horizon:])
        for start in range(t - horizon + 1):
            h = out["belief"][:, start]
            for j in range(horizon):
                h = h + model.transition(torch.cat((h, data["actions"][:, start + j]), -1))
            torch.testing.assert_close(out["next_latent"][:, start], model.latent_predictor(h))
        # Only the actions inside the window matter for a given start position.
        altered = dict(data, actions=data["actions"].clone())
        altered["actions"][:, -1] += 1.
        other = model.forward_latent(**altered)
        torch.testing.assert_close(other["next_latent"][:, :-1], out["next_latent"][:, :-1])
        assert not torch.allclose(other["next_latent"][:, -1], out["next_latent"][:, -1])
    with pytest.raises(ValueError):
        model.predict_horizon(out["belief"], data["actions"], horizon=t + 1)
    with pytest.raises(ValueError):
        AistheionModel(ModelConfig(**BASE, prediction_horizon=7)).forward_latent(**data)


def test_loss_mask_windows_over_the_horizon():
    torch.manual_seed(6)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=3)).train()
    data = batch(seed=7, b=2, t=6)
    transition = torch.tensor([[True] * 6, [True, True, True, True, False, False]])
    observation = torch.cat((torch.ones(2, 1, dtype=torch.bool), transition), 1)
    data.update(transition_mask=transition, observation_mask=observation, policy_loss_mask=transition,
                prediction_loss_mask=transition)
    total, metrics = loss_terms(model, data, 1., 0., OBJECTIVE)
    assert torch.isfinite(total)
    with torch.no_grad():
        out = model.forward_latent(**{k: data[k] for k in ("rgb", "proprio", "actions")}, observation_mask=observation)
        window = transition.unfold(1, 3, 1).all(-1)
        assert window.tolist() == [[True] * 4, [True, True, False, False]]
        expected = torch.nn.functional.mse_loss(out["next_latent"][window].float(), out["target_latent"][window].float())
    torch.testing.assert_close(metrics["latent_prediction"], expected)


def test_diagnostics_follow_the_configured_horizon():
    torch.manual_seed(8)
    model = AistheionModel(ModelConfig(**{**BASE, "vision_pool": "attention"}, prediction_horizon=2)).eval()
    data = batch(seed=9, t=5)
    with torch.no_grad():
        stages = diagnose.forward_stages(model, data["rgb"], data["proprio"], data["actions"])
        out = model.forward_latent(**data)
        zeros = torch.zeros_like(data["actions"])
        zero_stage = diagnose.forward_stages(model, data["rgb"], data["proprio"], data["actions"], candidate=zeros)
        expected = qualify.predict_candidate(model, stages["belief"], zeros)
    assert stages["horizon"] == 2
    for key in ("belief", "embeddings", "next_latent", "target_latent"):
        assert torch.equal(stages[key], out[key])
    assert torch.equal(zero_stage["next_latent"], expected)
    assert expected.shape == (3, 4, 4)
    diagnostics = diagnose.Diagnostics(model, (1, 2))
    permutation = torch.randperm(15, generator=torch.Generator().manual_seed(0))
    diagnostics.add_batch(data, permutation)
    report = diagnostics.report()
    assert diagnostics.position is not None and len(diagnostics.position["elements"]) == 4
    assert report["factual"]["prediction_over_persistence"] > 0
