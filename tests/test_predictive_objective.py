from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from safetensors.torch import load_file

from aistheion.models import ModelConfig, AistheionModel, unique_parameters
from aistheion.models.objectives import ObjectiveConfig, loss_terms
from aistheion.models.predictive import sigreg, representation_diagnostics
from aistheion.data import WindowDataset
from aistheion.fixtures import generate_fixture_dataset
from aistheion.training.engine import Trainer, precision_context, seed_all
from aistheion.training.run import run_experiment


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(2)
    seed_all(17)


def config(target="online", temporal="attention"):
    return ModelConfig(width=16, heads=2, spatial_layers=1, temporal_layers=2,
                       latent_dim=12, latent_hidden_dim=24, target_mode=target,
                       temporal=temporal)


def batch():
    return {"rgb": torch.rand(4, 5, 3, 32, 32), "proprio": torch.rand(4, 5, 2),
            "actions": torch.rand(4, 4, 2) * 2 - 1}


def objective(**kwargs):
    return ObjectiveConfig(name="latent_sigreg", sigreg_projections=24, **kwargs)


def test_sigreg_matches_independent_quadrature_and_vjp():
    x = torch.randn(5, 3, 4, requires_grad=True)
    directions = torch.randn(4, 7)
    actual = sigreg(x, knots=9, projections=7, directions=directions)
    unit = directions / directions.norm(dim=0)
    frequencies = torch.linspace(0, 3, 9)
    target = (-frequencies.square() / 2).exp()
    terms = []
    for time in range(x.shape[1]):
        for column in unit.unbind(1):
            angles = (x[:, time] @ column).unsqueeze(1) * frequencies
            error = (angles.cos().mean(0) - target).square() + angles.sin().mean(0).square()
            # Trapezoid on [-3,3] is twice [0,3] by evenness.
            terms.append(2 * x.shape[0] * torch.trapezoid(error * target, frequencies))
    expected = torch.stack(terms).mean()
    torch.testing.assert_close(actual, expected)
    ga = torch.autograd.grad(actual, x, retain_graph=True)[0]
    ge = torch.autograd.grad(expected, x)[0]
    torch.testing.assert_close(ga, ge, atol=1e-6, rtol=2e-5)


def test_regularizer_penalizes_collapse_and_preserves_time_marginals():
    gaussian = torch.randn(256, 3, 8)
    collapsed = torch.zeros_like(gaussian)
    directions = torch.randn(8, 32)
    assert sigreg(collapsed, projections=32, directions=directions) > 10 * sigreg(gaussian, projections=32, directions=directions)
    metrics = representation_diagnostics(collapsed)
    assert metrics["latent_std"] == 0 and metrics["latent_effective_rank"] == 0
    assert metrics["latent_low_std_fraction"] == 1
    # Diverse times cannot rescue a representation identical across episodes.
    time_only = torch.randn(1, 8, 8).expand(256, -1, -1)
    assert sigreg(time_only, projections=32, directions=directions) > sigreg(gaussian, projections=32, directions=directions)


@pytest.mark.parametrize("target", ["online", "stopgrad", "ema"])
def test_target_gradient_contract_and_inactive_heads(target):
    model = AistheionModel(config(target))
    data = batch()
    out = model.forward_latent(**data)
    assert out["target_latent"].requires_grad == (target == "online")
    loss, terms = loss_terms(model, data, 1., 0., objective())
    loss.backward()
    assert terms["sigreg"] > 0
    for name, parameter in model.named_parameters():
        if name.startswith(("policy.", "pixel_head.", "proprio_head.", "target_")):
            assert parameter.grad is None, name
        else:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    if target == "ema":
        assert not model.target_vision.training and not model.target_projector.training


@pytest.mark.parametrize("temporal", ["attention", "hybrid"])
def test_current_action_and_future_target_cannot_leak_into_actor(temporal):
    model = AistheionModel(config(temporal=temporal)).eval()
    data = batch()
    original = model.forward_latent(**data)
    changed = {key: value.clone() for key, value in data.items()}
    changed["rgb"][:, 2:] = torch.rand_like(changed["rgb"][:, 2:])
    changed["proprio"][:, 2:] += 5
    changed["actions"][:, 1:] *= -1
    altered = model.forward_latent(**changed)
    torch.testing.assert_close(original["policy"][:, :2], altered["policy"][:, :2], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(original["next_latent"][:, 1], altered["next_latent"][:, 1])
    # Frame-local normalization also prevents another sample's target leaking.
    changed = {key: value.clone() for key, value in data.items()}
    changed["rgb"][1:, 1:] += 2
    altered = model.forward_latent(**changed)
    torch.testing.assert_close(original["policy"][0], altered["policy"][0], atol=1e-6, rtol=1e-6)


def test_candidate_action_ablation_leaves_past_action_history_intact():
    model = AistheionModel(config())
    data = batch()
    first = model.forward_latent(**data, action_conditioning=False)
    changed = {key: value.clone() for key, value in data.items()}
    changed["actions"][:, -1] *= -1
    second = model.forward_latent(**changed, action_conditioning=False)
    torch.testing.assert_close(first["next_latent"], second["next_latent"])
    assert not torch.allclose(model.forward_latent(**data)["next_latent"][:, -1],
                              model.forward_latent(**changed)["next_latent"][:, -1])


def test_zero_regularizer_does_not_decay_disconnected_online_projector():
    model = AistheionModel(config("ema"))
    loss_terms(model, batch(), 1., 0., objective(sigreg_weight=0.))[0].backward()
    assert all(parameter.grad is None for parameter in model.latent_projector.parameters())
    assert all(parameter.grad is not None for parameter in model.latent_predictor.parameters())


def test_sigreg_rejects_singleton_batch_instead_of_treating_time_as_batch():
    with pytest.raises(ValueError, match="B >= 2"):
        sigreg(torch.randn(1, 100, 8))


def test_sigreg_runs_in_fp32_under_autocast_and_model_gradients_agree():
    model, data = AistheionModel(config()), batch()
    seed_all(90)
    full, _ = loss_terms(model, data, 1., 0., objective())
    full.backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    model.zero_grad(set_to_none=True)
    seed_all(90)
    with precision_context("cpu", "bf16"):
        reduced, terms = loss_terms(model, data, 1., 0., objective())
    assert reduced.dtype == terms["sigreg"].dtype == torch.float32
    reduced.backward()
    low_grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    assert torch.isfinite(low_grads).all()
    torch.testing.assert_close(full, reduced, atol=.01, rtol=.025)
    assert (grads - low_grads).norm() / grads.norm() < .08


def test_ema_counts_frozen_parameters_and_updates_after_optimizer_only(tmp_path):
    model = AistheionModel(config("ema"))
    online = AistheionModel(config("online"))
    frozen_count = sum(p.numel() for name, p in model.named_parameters() if name.startswith("target_"))
    assert unique_parameters(model) == unique_parameters(online) + frozen_count
    with pytest.raises(ValueError, match="cap"):
        AistheionModel(replace(config("ema"), max_parameters=unique_parameters(online)))
    manifest = generate_fixture_dataset(tmp_path / "data", episodes=10, horizon=8, seed=9)
    dataset = WindowDataset(manifest, "train", 4, normalize=False)
    trainer = Trainer(model, dataset, batch_size=2, accumulation_steps=3,
                      objective=objective(), prediction_weight=1., policy_weight=0.)
    before = {key: value.clone() for key, value in model.target_vision.state_dict().items()}
    trainer.step()
    assert model.target_updates.item() == 1
    for key, actual in model.target_vision.state_dict().items():
        expected = before[key].lerp(model.vision.state_dict()[key], 1 - model.config.ema_decay)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("target,precision", [("online", "fp32"), ("ema", "bf16")])
def test_hydra_latent_snapshot_resume_and_bc_stage_transfer(tmp_path, target, precision):
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
        cfg = OmegaConf.to_container(compose(config_name="train", overrides=[
            "model=predictive_small", "objective=latent_sigreg", "stage=latent_pretrain"]), resolve=True)
    manifest = generate_fixture_dataset(tmp_path / "data", episodes=10, horizon=8, seed=7)
    cfg["data"].update(manifest=str(manifest), context_length=4, stride=4)
    cfg["model"].update(image_size=32, width=16, heads=2, spatial_layers=1, temporal_layers=2,
                         latent_dim=12, latent_hidden_dim=24, target_mode=target)
    cfg["objective"]["sigreg_projections"] = 24
    cfg["precision"] = precision
    cfg["train"].update(steps=4, batch_size=2, accumulation_steps=2, eval_every=2,
                         checkpoint_every=2, eval_batches=2, profile_warmup=1)
    cfg["scheduler"]["warmup_steps"] = 1
    first, _ = run_experiment(cfg, tmp_path / "first")
    resumed_cfg = deepcopy(cfg)
    resumed_cfg["resume"] = str(first / "checkpoints" / "step_00000002")
    resumed, _ = run_experiment(resumed_cfg, tmp_path / "resumed")
    expected = load_file(str(first / "checkpoints" / "step_00000004" / "model.safetensors"))
    actual = load_file(str(resumed / "checkpoints" / "step_00000004" / "model.safetensors"))
    assert expected.keys() == actual.keys()
    assert all(torch.equal(expected[key], actual[key]) for key in expected)
    if target == "ema":
        assert actual["target_updates"].item() == 4
    cfg["stage"].update(name="behavior_cloning", prediction_weight=0., policy_weight=1.)
    cfg["objective"]["name"] = "pixel"
    cfg["weights_from"] = str(first / "checkpoints" / "step_00000004")
    bc, profile = run_experiment(cfg, tmp_path / "bc")
    assert profile["start_step"] == 0
    updated = load_file(str(bc / "checkpoints" / "step_00000004" / "model.safetensors"))
    for key in expected:
        if key.startswith(("target_", "latent_", "transition.", "pixel_head.", "proprio_head.")):
            assert torch.equal(expected[key], updated[key]), key


@pytest.mark.parametrize("kwargs", [{"sigreg_knots": 1}, {"sigreg_projections": True},
                                     {"sigreg_weight": float("nan")}, {"action_conditioning": 1}])
def test_malformed_objective_config_rejected(kwargs):
    with pytest.raises(ValueError):
        ObjectiveConfig(**kwargs)
