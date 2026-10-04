"""Running standardization of the projected embedding: semantics and integration."""
from copy import deepcopy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.models import ModelConfig, AistheionModel, loss_terms, unique_parameters  # noqa: E402
from aistheion.models.objectives import ObjectiveConfig  # noqa: E402
from aistheion.models.predictive import LatentProjector, RunningStandardizer  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="attention", latent_dim=4, latent_hidden_dim=8)
OBJECTIVE = ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8)


def batch(seed=0, b=3, t=4):
    g = torch.Generator().manual_seed(seed)
    return {"rgb": torch.rand(b, t + 1, 3, 16, 16, generator=g), "proprio": torch.randn(b, t + 1, 2, generator=g),
            "actions": torch.randn(b, t, 2, generator=g)}


def test_configuration_validation():
    assert ModelConfig(**BASE).latent_standardization == "none"
    ModelConfig(**BASE, latent_standardization="running")
    ModelConfig(**BASE, latent_standardization="batch")
    with pytest.raises(ValueError):
        ModelConfig(**BASE, latent_standardization="window")
    with pytest.raises(ValueError):
        ModelConfig(**BASE, latent_standardization="running", latent_standardization_momentum=0.)
    with pytest.raises(ValueError):
        ModelConfig(**BASE, latent_standardization="running", latent_standardization_momentum=1.5)
    with pytest.raises(ValueError):
        ModelConfig(**BASE, latent_standardization="running", latent_standardization_epsilon=0.)
    with pytest.raises(ValueError):
        ModelConfig(**{**BASE, "latent_dim": 0}, latent_standardization="running")
    with pytest.raises(ValueError):
        RunningStandardizer(4, momentum=2.)
    with pytest.raises(ValueError):
        LatentProjector(4, 8, 4, standardization="window")


def test_first_batch_initializes_and_later_batches_use_pre_update_statistics():
    torch.manual_seed(0)
    module = RunningStandardizer(3, momentum=.5).train()
    first = torch.randn(4, 5, 3) * 0.001 + 2.
    out = module(first)
    flat = first.reshape(-1, 3)
    assert torch.allclose(module.running_mean, flat.mean(0)) and torch.allclose(module.running_var, flat.var(0, unbiased=False))
    assert int(module.initialized) == 1 and int(module.updates) == 1
    # FP32 centering of values near 2 with std 1e-3 leaves a residual of order 1e-4.
    assert torch.allclose(out.reshape(-1, 3).mean(0), torch.zeros(3), atol=1e-3)
    assert torch.allclose(out.reshape(-1, 3).var(0, unbiased=False), torch.ones(3), atol=2e-2)
    mean_before, var_before = module.running_mean.clone(), module.running_var.clone()
    second = torch.randn(4, 5, 3) * 3. - 1.
    out = module(second)
    expected = (second - mean_before) / torch.sqrt(var_before + module.epsilon)
    assert torch.allclose(out, expected)
    flat = second.reshape(-1, 3)
    assert torch.allclose(module.running_mean, .5 * mean_before + .5 * flat.mean(0))
    assert torch.allclose(module.running_var, .5 * var_before + .5 * flat.var(0, unbiased=False))
    assert int(module.updates) == 2
    module.eval()
    frozen_mean, frozen_var = module.running_mean.clone(), module.running_var.clone()
    third = torch.randn(2, 5, 3)
    assert torch.allclose(module(third), (third - frozen_mean) / torch.sqrt(frozen_var + module.epsilon))
    assert torch.equal(module.running_mean, frozen_mean) and torch.equal(module.running_var, frozen_var)


def test_mask_excludes_padded_observations_and_singletons_do_not_update():
    module = RunningStandardizer(2).train()
    x = torch.randn(2, 3, 2)
    valid = torch.tensor([[True, True, False], [True, False, False]])
    module(x, valid)
    kept = x[valid]
    assert torch.allclose(module.running_mean, kept.mean(0)) and torch.allclose(module.running_var, kept.var(0, unbiased=False))
    fresh = RunningStandardizer(2).train()
    fresh(torch.randn(1, 1, 2))
    assert int(fresh.initialized) == 0 and int(fresh.updates) == 0
    with pytest.raises(ValueError):
        module(x, valid[:, :2])
    with pytest.raises(ValueError):
        module(torch.randn(2, 3, 5))


def test_no_cross_example_gradient_coupling():
    module = RunningStandardizer(3).train()
    module(torch.randn(6, 3) * 0.1)  # initialize buffers
    x = (torch.randn(5, 3) * 0.1).requires_grad_(True)
    out = module(x)
    module.eval()  # buffers are constants of the forward map; evaluation freezes them for the Jacobian
    jacobian = torch.autograd.functional.jacobian(lambda v: module(v), x)
    off_diagonal = jacobian.clone()
    for i in range(5):
        off_diagonal[i, :, i, :] = 0.
    assert torch.count_nonzero(off_diagonal) == 0
    scale = 1. / torch.sqrt(module.running_var + module.epsilon)
    for i in range(5):
        assert torch.allclose(jacobian[i, :, i, :], torch.diag(scale))
    assert out.shape == x.shape


def test_model_integration_targets_and_predictor():
    torch.manual_seed(1)
    config = ModelConfig(**BASE, latent_standardization="running", latent_standardization_momentum=.2)
    model = AistheionModel(config)
    assert model.latent_projector.standardizer is not None and model.latent_predictor.standardizer is None
    keys = set(model.state_dict())
    assert {"latent_projector.standardizer.running_mean", "latent_projector.standardizer.running_var",
            "latent_projector.standardizer.initialized", "latent_projector.standardizer.updates"} <= keys
    plain = AistheionModel(ModelConfig(**BASE))
    assert unique_parameters(model) == unique_parameters(plain)
    model.train()
    total, metrics = loss_terms(model, batch(), 1., 0., OBJECTIVE)
    total.backward()
    standardizer = model.latent_projector.standardizer
    assert int(standardizer.initialized) == 1 and int(standardizer.updates) == 1
    assert torch.isfinite(total) and all(p.grad is not None for p in model.latent_projector.net.parameters())
    model.eval()
    with torch.no_grad():
        out = model.forward_latent(**batch(seed=2))
        embeddings = model.latent_projector(model.vision(batch(seed=2)["rgb"]))
    assert torch.equal(out["target_latent"], embeddings[:, 1:])
    assert int(standardizer.updates) == 1
    with pytest.raises(ValueError):
        model.forward_latent(**batch(), observation_mask=torch.ones(3, 5))


def test_masked_statistics_flow_from_the_objective():
    torch.manual_seed(3)
    config = ModelConfig(**BASE, latent_standardization="running")
    model = AistheionModel(config).train()
    data = batch(seed=4)
    transition = torch.tensor([[True, True, True, True], [True, True, False, False], [True, False, False, False]])
    observation = torch.cat((torch.ones(3, 1, dtype=torch.bool), transition), 1)
    data.update(transition_mask=transition, observation_mask=observation, policy_loss_mask=transition,
                prediction_loss_mask=transition)
    loss_terms(model, data, 1., 0., OBJECTIVE)
    with torch.no_grad():
        raw = model.latent_projector.net(model.vision(data["rgb"]))
    kept = raw[observation]
    standardizer = model.latent_projector.standardizer
    assert torch.allclose(standardizer.running_mean, kept.mean(0), atol=1e-6)
    assert torch.allclose(standardizer.running_var, kept.var(0, unbiased=False), atol=1e-6)


def test_initial_fold_standardizes_first_batch_then_is_a_plain_projector():
    torch.manual_seed(7)
    projector = LatentProjector(6, 8, 3, standardization="initial").train()
    assert "initial_standardized" in dict(projector.named_buffers()) and projector.standardizer is None
    x = torch.randn(4, 5, 6) * 0.01 + 1.
    with torch.no_grad():
        raw = projector.net(x.reshape(-1, 6))
    before = projector.net[-1].weight.clone()
    out = projector(x)
    flat = out.reshape(-1, 3)
    assert int(projector.initial_standardized) == 1
    assert torch.allclose(flat.mean(0), torch.zeros(3), atol=1e-3)
    assert torch.allclose(flat.var(0, unbiased=False), torch.ones(3), atol=2e-2)
    expected = (raw - raw.mean(0)) / torch.sqrt(raw.var(0, unbiased=False) + projector.epsilon)
    assert torch.allclose(flat, expected, atol=1e-4)
    assert not torch.allclose(projector.net[-1].weight, before)
    after = projector.net[-1].weight.clone()
    second = torch.randn(4, 5, 6) * 3.
    with torch.no_grad():
        again = projector(second)
    assert torch.equal(projector.net[-1].weight, after)
    assert torch.equal(again, projector.net(second))
    projector.eval()
    with torch.no_grad():
        assert torch.equal(projector(second), projector.net(second))
    fresh = LatentProjector(6, 8, 3, standardization="initial").train()
    fresh(torch.randn(1, 1, 6))
    assert int(fresh.initial_standardized) == 0
    masked = LatentProjector(6, 8, 3, standardization="initial").train()
    data = torch.randn(2, 3, 6)
    valid = torch.tensor([[True, True, False], [True, False, False]])
    with torch.no_grad():
        kept = masked.net(data)[valid]
    masked(data, valid)
    with torch.no_grad():
        folded = masked.net(data)[valid]
    assert torch.allclose(folded.mean(0), torch.zeros(3), atol=1e-4)
    assert torch.allclose(folded, (kept - kept.mean(0)) / torch.sqrt(kept.var(0, unbiased=False) + masked.epsilon), atol=1e-4)


def test_initial_fold_in_model_and_ema_copy():
    torch.manual_seed(8)
    config = ModelConfig(**BASE, latent_standardization="initial")
    model = AistheionModel(config)
    assert unique_parameters(model) == unique_parameters(AistheionModel(ModelConfig(**BASE)))
    assert "latent_projector.initial_standardized" in model.state_dict()
    model.train()
    total, _ = loss_terms(model, batch(seed=9), 1., 0., OBJECTIVE)
    assert int(model.latent_projector.initial_standardized) == 1 and torch.isfinite(total)
    assert not hasattr(model.latent_predictor, "initial_standardized")
    ema = AistheionModel(ModelConfig(**BASE, latent_standardization="initial", target_mode="ema")).train()
    loss_terms(ema, batch(seed=10), 1., 0., OBJECTIVE)
    assert int(ema.target_projector.initial_standardized) == 1
    assert torch.equal(ema.target_projector.net[-1].weight, ema.latent_projector.net[-1].weight)


def test_batch_mode_standardizes_with_current_statistics_and_couples_examples():
    torch.manual_seed(21)
    module = RunningStandardizer(3, momentum=.5, mode="batch").train()
    first = torch.randn(4, 5, 3) * 0.01 + 2.
    out = module(first)
    flat = first.reshape(-1, 3)
    assert torch.allclose(out.reshape(-1, 3).mean(0), torch.zeros(3), atol=1e-3)
    assert torch.allclose(out.reshape(-1, 3).var(0, unbiased=False), torch.ones(3), atol=2e-2)
    assert torch.allclose(module.running_mean, flat.mean(0)) and torch.allclose(module.running_var, flat.var(0, unbiased=False))
    assert int(module.initialized) == 1 and int(module.updates) == 1
    mean_before, var_before = module.running_mean.clone(), module.running_var.clone()
    second = torch.randn(4, 5, 3) * 3. - 1.
    out = module(second)
    flat = second.reshape(-1, 3)
    # Training output uses the current batch, not the pre-update buffers.
    assert torch.allclose(out.reshape(-1, 3).mean(0), torch.zeros(3), atol=1e-5)
    assert torch.allclose(out.reshape(-1, 3).var(0, unbiased=False), torch.ones(3), atol=1e-4)
    assert torch.allclose(module.running_mean, .5 * mean_before + .5 * flat.mean(0))
    assert torch.allclose(module.running_var, .5 * var_before + .5 * flat.var(0, unbiased=False))
    # Gradients flow through the batch statistics: examples are coupled by design.
    x = (torch.randn(5, 3) * 0.1).requires_grad_(True)
    jacobian = torch.autograd.functional.jacobian(lambda v: module(v), x)
    off_diagonal = jacobian.clone()
    for i in range(5):
        off_diagonal[i, :, i, :] = 0.
    assert torch.count_nonzero(off_diagonal) > 0
    # Evaluation reads the buffers only and decouples the examples.
    module.eval()
    frozen_mean, frozen_var = module.running_mean.clone(), module.running_var.clone()
    third = torch.randn(2, 5, 3)
    assert torch.allclose(module(third), (third - frozen_mean) / torch.sqrt(frozen_var + module.epsilon))
    assert torch.equal(module.running_mean, frozen_mean) and torch.equal(module.running_var, frozen_var)
    masked = RunningStandardizer(2, mode="batch").train()
    data = torch.randn(2, 3, 2)
    valid = torch.tensor([[True, True, False], [True, False, False]])
    out = masked(data, valid)
    kept_out = out[valid]
    assert torch.allclose(kept_out.mean(0), torch.zeros(2), atol=1e-5)
    assert torch.allclose(masked.running_mean, data[valid].mean(0))
    with pytest.raises(ValueError):
        RunningStandardizer(2, mode="batch").train()(torch.randn(1, 1, 2))
    with pytest.raises(ValueError):
        RunningStandardizer(2, mode="window")


def test_batch_mode_model_integration_and_ema_copy():
    torch.manual_seed(22)
    config = ModelConfig(**BASE, latent_standardization="batch")
    model = AistheionModel(config)
    assert model.latent_projector.standardizer.mode == "batch" and model.latent_predictor.standardizer is None
    assert unique_parameters(model) == unique_parameters(AistheionModel(ModelConfig(**BASE)))
    model.train()
    total, _ = loss_terms(model, batch(seed=23), 1., 0., OBJECTIVE)
    total.backward()
    standardizer = model.latent_projector.standardizer
    assert int(standardizer.initialized) == 1 and int(standardizer.updates) == 1 and torch.isfinite(total)
    with torch.no_grad():
        model.train()
        raw = model.latent_projector.net(model.vision(batch(seed=23)["rgb"]))
        flat = raw.reshape(-1, 4)
    assert torch.allclose(standardizer.running_mean, flat.mean(0), atol=1e-6)
    model.eval()
    with torch.no_grad():
        out = model.forward_latent(**batch(seed=24))
        embeddings = model.latent_projector(model.vision(batch(seed=24)["rgb"]))
    assert torch.equal(out["target_latent"], embeddings[:, 1:]) and int(standardizer.updates) == 1
    ema = AistheionModel(ModelConfig(**BASE, latent_standardization="batch", target_mode="ema")).train()
    loss_terms(ema, batch(seed=25), 1., 0., OBJECTIVE)
    assert int(ema.target_projector.standardizer.initialized) == 0
    ema.update_target()
    assert torch.equal(ema.target_projector.standardizer.running_mean, ema.latent_projector.standardizer.running_mean)
    with pytest.raises(ValueError):
        ModelConfig(**BASE, latent_standardization="window")


def test_ema_target_copies_standardizer_buffers():
    torch.manual_seed(5)
    config = ModelConfig(**BASE, latent_standardization="running", target_mode="ema")
    model = AistheionModel(config).train()
    loss_terms(model, batch(), 1., 0., OBJECTIVE)
    online = model.latent_projector.standardizer
    target = model.target_projector.standardizer
    assert int(online.initialized) == 1 and int(target.initialized) == 0
    model.update_target()
    assert torch.equal(target.running_mean, online.running_mean) and int(target.initialized) == 1
    frozen = deepcopy(target.running_mean)
    model.eval()
    with torch.no_grad():
        model.forward_latent(**batch(seed=6))
    assert torch.equal(target.running_mean, frozen)
