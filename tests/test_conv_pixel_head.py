"""Convolutional pixel head: configuration, interface parity with the linear head, gradients and size."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aistheion.models import ModelConfig, AistheionModel, loss_terms, unique_parameters  # noqa: E402
from aistheion.models.objectives import ObjectiveConfig  # noqa: E402
from aistheion.models.core import ConvPixelDecoder  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="attention", latent_dim=4, latent_hidden_dim=8)


def batch(seed=0, b=2, t=5, size=16):
    g = torch.Generator().manual_seed(seed)
    return {"rgb": torch.rand(b, t + 1, 3, size, size, generator=g), "proprio": torch.randn(b, t + 1, 2, generator=g),
            "actions": torch.randn(b, t, 2, generator=g)}


def test_configuration_validation():
    assert ModelConfig(**BASE).pixel_head == "linear"
    ModelConfig(**BASE, pixel_head="conv")
    with pytest.raises(ValueError):
        ModelConfig(**BASE, pixel_head="mlp")
    with pytest.raises(ValueError):
        ModelConfig(**{**BASE, "image_size": 24}, pixel_head="conv")


def test_decoder_interface_matches_the_linear_head():
    torch.manual_seed(0)
    decoder = ConvPixelDecoder(8, (3, 32, 32))
    x = torch.randn(2, 5, 8)
    y = decoder(x)
    assert y.shape == (2, 5, 3 * 32 * 32)
    assert decoder.grid == (2, 2)
    with pytest.raises(ValueError):
        ConvPixelDecoder(8, (3, 24, 32))


def test_decoder_initialization_preserves_scale():
    torch.manual_seed(5)
    decoder = ConvPixelDecoder(192, (3, 96, 96))
    x = torch.randn(64, 192)
    y = decoder(x)
    assert 0.3 < float(y.std()) < 3.0
    x.requires_grad_(True)
    (decoder(x).square().mean()).backward()
    assert float(x.grad.norm()) > 1e-3


def test_model_outputs_and_gradients_with_the_conv_head():
    torch.manual_seed(1)
    model = AistheionModel(ModelConfig(**BASE, pixel_head="conv", prediction_horizon=2)).train()
    data = batch(seed=2)
    out = model.forward_latent(**data)
    assert out["rolled"].shape == (2, 4, 8)
    pixels = model.pixel_head(out["rolled"]).sigmoid().reshape(2, 4, 3, 16, 16)
    assert pixels.min() >= 0 and pixels.max() <= 1
    objective = ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8, pixel_weight=2.)
    total, metrics = loss_terms(model, data, 1., 0., objective)
    assert torch.isfinite(total) and "pixel_prediction" in metrics
    total.backward()
    assert model.pixel_head.stem.weight.grad is not None and model.pixel_head.deconv[-1].weight.grad is not None
    assert model.vision.patch.weight.grad is not None and model.transition[0].weight.grad is not None
    imagined = model.eval().imagine(out["belief"].detach().flatten(0, 1), data["actions"].flatten(0, 1).unsqueeze(1))
    assert imagined["rgb"].shape == (10, 1, 3, 16, 16)


def test_pixel_objective_runs_with_the_conv_head():
    torch.manual_seed(3)
    model = AistheionModel(ModelConfig(**BASE, pixel_head="conv")).train()
    total, metrics = loss_terms(model, batch(seed=4), 1., 1., ObjectiveConfig(name="pixel"))
    assert torch.isfinite(total) and torch.isfinite(metrics["next_rgb"])


def test_conv_head_is_smaller_than_the_linear_head_at_the_research_geometry():
    linear = ModelConfig(image_size=96, patch_size=8, width=192, heads=6, spatial_layers=1, temporal_layers=1, latent_dim=192, latent_hidden_dim=768)
    conv = ModelConfig(image_size=96, patch_size=8, width=192, heads=6, spatial_layers=1, temporal_layers=1, latent_dim=192, latent_hidden_dim=768, pixel_head="conv")
    a, b = AistheionModel(linear), AistheionModel(conv)
    linear_head = sum(p.numel() for p in a.pixel_head.parameters())
    conv_head = sum(p.numel() for p in b.pixel_head.parameters())
    assert linear_head == 192 * 27648 + 27648 and 1_000_000 < conv_head < 1_100_000
    assert unique_parameters(b) == unique_parameters(a) - linear_head + conv_head
