"""The reserved region channel of the pooled visual feature (P004)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.models import ModelConfig, AistheionModel, loss_terms, unique_parameters  # noqa: E402
from aistheion.models.objectives import ObjectiveConfig  # noqa: E402
from aistheion.models.vision import VisionEncoder, region_patch_mask  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="attention", latent_dim=4, latent_hidden_dim=8)
RESERVED = dict(pool_reserved_width=2, pool_reserved_region=(0, 8, 0, 8))


def test_configuration_validation():
    ModelConfig(**BASE, **RESERVED)
    assert ModelConfig(**BASE).pool_reserved_width == 0
    with pytest.raises(ValueError):
        ModelConfig(**BASE, pool_reserved_width=-1)
    with pytest.raises(ValueError):
        ModelConfig(**BASE, pool_reserved_width=True)
    with pytest.raises(ValueError):
        ModelConfig(**BASE, pool_reserved_width=2)  # no region
    with pytest.raises(ValueError):
        ModelConfig(**BASE, pool_reserved_region=(0, 8, 0, 8))  # no width
    with pytest.raises(ValueError):
        ModelConfig(**BASE, pool_reserved_width=8, pool_reserved_region=(0, 8, 0, 8))  # nothing left to the shared pool
    with pytest.raises(ValueError):
        ModelConfig(**{**BASE, "vision_pool": "mean"}, **RESERVED)
    with pytest.raises(ValueError):
        ModelConfig(**BASE, pool_reserved_width=2, pool_reserved_region=(8, 0, 0, 8))
    with pytest.raises(ValueError):
        ModelConfig(**BASE, pool_reserved_width=2, pool_reserved_region=(0, 32, 0, 8))  # outside the image
    with pytest.raises(ValueError):
        ModelConfig(**BASE, pool_reserved_width=2, pool_reserved_region=(0, 8, 0))


def test_region_patch_mask_follows_the_pixel_region():
    assert region_patch_mask((3, 16, 16), 8, (0, 8, 0, 8)).tolist() == [True, False, False, False]
    assert region_patch_mask((3, 16, 16), 8, (0, 4, 0, 16)).tolist() == [True, True, False, False]
    assert region_patch_mask((3, 16, 16), 8, (4, 12, 4, 12)).tolist() == [True] * 4


def test_reserved_dimensions_are_written_only_by_the_region_tokens():
    torch.manual_seed(5)
    encoder = VisionEncoder(ModelConfig(**BASE, **RESERVED)).eval()
    tokens = torch.randn(2, 3, 4, 8)
    with torch.no_grad():
        pooled = encoder.pool(tokens)
        shared = encoder.spatial_pool(tokens.reshape(6, 4, 8)).reshape(2, 3, 6)
        region = encoder.reserved.proj(encoder.reserved.norm(tokens[:, :, 0])).reshape(2, 3, 2)
    assert pooled.shape == (2, 3, 8)
    assert torch.allclose(pooled[..., :6], shared) and torch.allclose(pooled[..., 6:], region)
    outside = tokens.clone(); outside[:, :, 1:] = torch.randn(2, 3, 3, 8)
    inside = tokens.clone(); inside[:, :, 0] = torch.randn(2, 3, 8)
    with torch.no_grad():
        pooled_outside = encoder.pool(outside); pooled_inside = encoder.pool(inside)
    assert torch.allclose(pooled_outside[..., 6:], pooled[..., 6:])  # blind outside the region
    assert not torch.allclose(pooled_outside[..., :6], pooled[..., :6])  # the shared pool sees the change
    assert not torch.allclose(pooled_inside[..., 6:], pooled[..., 6:])  # the region writes the reserved slice
    with pytest.raises(ValueError):
        encoder.pool(torch.randn(1, 1, 9, 8))


def test_parameter_accounting_and_state_dict_keys():
    torch.manual_seed(11)
    plain = AistheionModel(ModelConfig(**BASE))
    torch.manual_seed(11)
    reserved = AistheionModel(ModelConfig(**BASE, **RESERVED))
    assert unique_parameters(reserved) == unique_parameters(plain) + 8  # the region norm; the projection rows move from the shared output
    keys = reserved.state_dict()
    assert "vision.reserved.proj.weight" in keys and "vision.reserved.norm.weight" in keys
    assert "vision.reserved.patches" not in keys  # rebuilt from the configuration
    assert keys["vision.spatial_pool.out.weight"].shape == (6, 8) and keys["vision.reserved.proj.weight"].shape == (2, 8)
    assert reserved.vision.reserved.patches.tolist() == [True, False, False, False]


def test_initial_standardization_folds_both_layers():
    torch.manual_seed(3)
    encoder = VisionEncoder(ModelConfig(**BASE, **RESERVED, vision_standardization="initial")).train()
    assert encoder.spatial_pool.out.bias.shape == (6,) and encoder.reserved.proj.bias.shape == (2,)
    tokens = encoder.tokens(torch.rand(4, 5, 3, 16, 16))
    with torch.no_grad():
        raw = encoder._pool(tokens).reshape(-1, 8)
    pooled = encoder.pool(tokens)
    flat = pooled.reshape(-1, 8)
    assert int(encoder.initial_standardized) == 1
    assert torch.allclose(flat.mean(0), torch.zeros(8), atol=1e-4)
    assert torch.allclose(flat.var(0, unbiased=False), torch.ones(8), atol=2e-2)
    expected = (raw - raw.mean(0)) / torch.sqrt(raw.var(0, unbiased=False) + encoder.epsilon)
    assert torch.allclose(flat, expected, atol=1e-4)
    weights = (encoder.spatial_pool.out.weight.clone(), encoder.reserved.proj.weight.clone())
    with torch.no_grad():
        encoder.pool(encoder.tokens(torch.rand(2, 3, 3, 16, 16)))
    assert torch.equal(encoder.spatial_pool.out.weight, weights[0]) and torch.equal(encoder.reserved.proj.weight, weights[1])


@pytest.mark.parametrize("fp32_pool_path", [False, True])
def test_training_step_reaches_the_reserved_projection(fp32_pool_path):
    torch.manual_seed(2)
    model = AistheionModel(ModelConfig(**BASE, **RESERVED, temporal="hybrid", cue_register=True, cue_register_standardize=True,
                                       vision_standardization="initial", fp32_pool_path=fp32_pool_path)).train()
    g = torch.Generator().manual_seed(0)
    data = {"rgb": torch.rand(3, 5, 3, 16, 16, generator=g), "proprio": torch.randn(3, 5, 2, generator=g), "actions": torch.randn(3, 4, 2, generator=g)}
    total, _ = loss_terms(model, data, 1., 1., ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8, pixel_weight=1.0))
    total.backward()
    assert torch.isfinite(total)
    assert model.vision.reserved.proj.weight.grad is not None and torch.isfinite(model.vision.reserved.proj.weight.grad).all()
    assert model.vision.spatial_pool.out.weight.grad is not None


def test_flatten_form_keeps_the_symbol_position_and_is_validated():
    with pytest.raises(ValueError):
        ModelConfig(**BASE, **RESERVED, pool_reserved_form="query")
    torch.manual_seed(7)
    encoder = VisionEncoder(ModelConfig(**{**BASE, "patch_size": 4, "image_size": 16}, pool_reserved_width=2, pool_reserved_region=(0, 8, 0, 8), pool_reserved_form="flatten")).eval()
    assert encoder.reserved.patches.sum() == 4 and encoder.reserved.proj.weight.shape == (2, 4 * 8)
    tokens = torch.randn(2, 3, 16, 8)
    swapped = tokens.clone(); swapped[:, :, [0, 1]] = tokens[:, :, [1, 0]]  # the two upper-left region patches exchange places
    with torch.no_grad():
        a = encoder.pool(tokens)[..., 6:]; b = encoder.pool(swapped)[..., 6:]
    assert not torch.allclose(a, b)  # the flatten form sees the position
    torch.manual_seed(7)
    mean_form = VisionEncoder(ModelConfig(**{**BASE, "patch_size": 4, "image_size": 16}, pool_reserved_width=2, pool_reserved_region=(0, 8, 0, 8))).eval()
    with torch.no_grad():
        c = mean_form.pool(tokens)[..., 6:]; d = mean_form.pool(swapped)[..., 6:]
    assert torch.allclose(c, d, atol=1e-6)  # the mean form does not
    model = AistheionModel(ModelConfig(**BASE, **RESERVED, pool_reserved_form="flatten", vision_standardization="initial")).train()
    g = torch.Generator().manual_seed(1)
    data = {"rgb": torch.rand(3, 5, 3, 16, 16, generator=g), "proprio": torch.randn(3, 5, 2, generator=g), "actions": torch.randn(3, 4, 2, generator=g)}
    total, _ = loss_terms(model, data, 1., 1., ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8))
    total.backward()
    assert torch.isfinite(total) and model.vision.reserved.proj.weight.grad is not None and int(model.vision.initial_standardized) == 1
