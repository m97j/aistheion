"""One-time fold of pooled visual-feature statistics into the pooling layer."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.models import ModelConfig, AistheionModel, loss_terms, unique_parameters  # noqa: E402
from aistheion.models.objectives import ObjectiveConfig  # noqa: E402
from aistheion.models.vision import VisionEncoder  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="attention", latent_dim=4, latent_hidden_dim=8)
OBJECTIVE = ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8)


def batch(seed=0, b=3, t=4):
    g = torch.Generator().manual_seed(seed)
    return {"rgb": torch.rand(b, t + 1, 3, 16, 16, generator=g), "proprio": torch.randn(b, t + 1, 2, generator=g),
            "actions": torch.randn(b, t, 2, generator=g)}


def test_configuration_validation():
    assert ModelConfig(**BASE).vision_standardization == "none"
    ModelConfig(**BASE, vision_standardization="initial")
    ModelConfig(**{**BASE, "vision_pool": "flatten"}, vision_standardization="initial")
    with pytest.raises(ValueError):
        ModelConfig(**BASE, vision_standardization="batch")
    with pytest.raises(ValueError):
        ModelConfig(**{**BASE, "vision_pool": "mean"}, vision_standardization="initial")
    with pytest.raises(ValueError):
        ModelConfig(**BASE, vision_standardization="initial", vision_standardization_epsilon=0.)
    with pytest.raises(ValueError):
        ModelConfig(**BASE, vision_standardization_epsilon=float("nan"))


def test_attention_pool_gains_a_zero_bias_without_disturbing_seeded_initialization():
    torch.manual_seed(11)
    plain = AistheionModel(ModelConfig(**BASE))
    torch.manual_seed(11)
    folded = AistheionModel(ModelConfig(**BASE, vision_standardization="initial"))
    assert plain.vision.spatial_pool.out.bias is None
    assert torch.equal(folded.vision.spatial_pool.out.bias, torch.zeros(8))
    assert unique_parameters(folded) == unique_parameters(plain) + 8
    assert "vision.initial_standardized" in folded.state_dict()
    assert "vision.spatial_pool.out.bias" in folded.state_dict()
    plain_state, folded_state = plain.state_dict(), folded.state_dict()
    for key, value in plain_state.items():
        assert torch.equal(value, folded_state[key]), key
    torch.manual_seed(11)
    flat = AistheionModel(ModelConfig(**{**BASE, "vision_pool": "flatten"}, vision_standardization="initial"))
    torch.manual_seed(11)
    flat_plain = AistheionModel(ModelConfig(**{**BASE, "vision_pool": "flatten"}))
    assert unique_parameters(flat) == unique_parameters(flat_plain)


@pytest.mark.parametrize("pool", ["attention", "flatten"])
def test_fold_standardizes_first_batch_then_is_a_plain_encoder(pool):
    torch.manual_seed(3)
    encoder = VisionEncoder(ModelConfig(**{**BASE, "vision_pool": pool}, vision_standardization="initial")).train()
    rgb = torch.rand(4, 5, 3, 16, 16)
    tokens = encoder.tokens(rgb)
    with torch.no_grad():
        raw = encoder._pool(tokens).reshape(-1, 8)
    layer = encoder._fold_layer()
    before = layer.weight.clone()
    pooled = encoder.pool(tokens)
    flat = pooled.reshape(-1, 8)
    assert int(encoder.initial_standardized) == 1
    assert torch.allclose(flat.mean(0), torch.zeros(8), atol=1e-4)
    assert torch.allclose(flat.var(0, unbiased=False), torch.ones(8), atol=2e-2)
    expected = (raw - raw.mean(0)) / torch.sqrt(raw.var(0, unbiased=False) + encoder.epsilon)
    assert torch.allclose(flat, expected, atol=1e-4)
    assert not torch.allclose(layer.weight, before)
    after_weight, after_bias = layer.weight.clone(), layer.bias.clone()
    second = encoder.tokens(torch.rand(2, 3, 3, 16, 16))
    with torch.no_grad():
        again = encoder.pool(second)
    assert torch.equal(layer.weight, after_weight) and torch.equal(layer.bias, after_bias)
    assert torch.equal(again, encoder._pool(second))
    encoder.eval()
    with torch.no_grad():
        assert torch.equal(encoder.pool(second), encoder._pool(second))
    fresh = VisionEncoder(ModelConfig(**{**BASE, "vision_pool": pool}, vision_standardization="initial")).train()
    fresh.pool(fresh.tokens(torch.rand(1, 1, 3, 16, 16)))
    assert int(fresh.initial_standardized) == 0
    plain = VisionEncoder(ModelConfig(**{**BASE, "vision_pool": pool})).eval()
    assert not hasattr(plain, "initial_standardized")
    with pytest.raises(ValueError):
        plain.pool(torch.zeros(2, 3, 8))


def test_fold_uses_only_the_valid_observations():
    torch.manual_seed(5)
    encoder = VisionEncoder(ModelConfig(**BASE, vision_standardization="initial")).train()
    tokens = encoder.tokens(torch.rand(2, 3, 3, 16, 16))
    valid = torch.tensor([[True, True, False], [True, False, False]])
    with torch.no_grad():
        kept = encoder._pool(tokens)[valid]
    encoder.pool(tokens, valid)
    with torch.no_grad():
        folded = encoder._pool(tokens)[valid]
    assert torch.allclose(folded.mean(0), torch.zeros(8), atol=1e-4)
    assert torch.allclose(folded, (kept - kept.mean(0)) / torch.sqrt(kept.var(0, unbiased=False) + encoder.epsilon), atol=1e-4)
    with pytest.raises(ValueError):
        VisionEncoder(ModelConfig(**BASE, vision_standardization="initial")).train().pool(tokens, valid[:, :2])


def test_model_integration_folds_the_fusion_input_and_copies_the_ema_target():
    torch.manual_seed(8)
    config = ModelConfig(**BASE, vision_standardization="initial")
    model = AistheionModel(config).train()
    data = batch(seed=9)
    total, _ = loss_terms(model, data, 1., 0., OBJECTIVE)
    total.backward()
    assert int(model.vision.initial_standardized) == 1 and torch.isfinite(total)
    assert model.vision.spatial_pool.out.bias.grad is not None
    assert not hasattr(model.latent_projector, "initial_standardized")
    model.eval()
    with torch.no_grad():
        features = model.vision(data["rgb"]).reshape(-1, 8)
        out = model.forward_latent(**data)
    assert torch.allclose(features.mean(0), torch.zeros(8), atol=1e-4)
    assert torch.allclose(features.var(0, unbiased=False), torch.ones(8), atol=2e-2)
    assert torch.equal(out["target_latent"], model.latent_projector(model.vision(data["rgb"]))[:, 1:])
    masked = AistheionModel(config).train()
    transition = torch.tensor([[True, True, True, True], [True, True, False, False], [True, False, False, False]])
    observation = torch.cat((torch.ones(3, 1, dtype=torch.bool), transition), 1)
    masked_data = dict(batch(seed=4), transition_mask=transition, observation_mask=observation,
                       policy_loss_mask=transition, prediction_loss_mask=transition)
    loss_terms(masked, masked_data, 1., 0., OBJECTIVE)
    with torch.no_grad():
        kept = masked.vision(masked_data["rgb"])[observation]
    assert torch.allclose(kept.mean(0), torch.zeros(8), atol=1e-4)
    assert torch.allclose(kept.var(0, unbiased=False), torch.ones(8), atol=2e-2)
    ema = AistheionModel(ModelConfig(**BASE, vision_standardization="initial", target_mode="ema")).train()
    assert int(ema.target_vision.initial_standardized) == 0
    loss_terms(ema, batch(seed=10), 1., 0., OBJECTIVE)
    assert int(ema.target_vision.initial_standardized) == 1
    assert torch.equal(ema.target_vision.spatial_pool.out.weight, ema.vision.spatial_pool.out.weight)
    assert torch.equal(ema.target_vision.spatial_pool.out.bias, ema.vision.spatial_pool.out.bias)
    both = AistheionModel(ModelConfig(**BASE, vision_standardization="initial", latent_standardization="initial",
                                         target_mode="ema")).train()
    loss_terms(both, batch(seed=12), 1., 0., OBJECTIVE)
    assert int(both.target_vision.initial_standardized) == 1 and int(both.target_projector.initial_standardized) == 1
