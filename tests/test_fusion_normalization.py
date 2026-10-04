"""Per-modality RMSNorm before fusion: scale invariance, locality and integration."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.models import ModelConfig, AistheionModel, loss_terms, unique_parameters  # noqa: E402
from aistheion.models.fusion import MultimodalFusion  # noqa: E402
from aistheion.models.objectives import ObjectiveConfig  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="flatten", latent_dim=4, latent_hidden_dim=8)
OBJECTIVE = ObjectiveConfig(name="latent_sigreg", sigreg_knots=5, sigreg_projections=8)


def batch(seed=0, b=3, t=4):
    g = torch.Generator().manual_seed(seed)
    return {"rgb": torch.rand(b, t + 1, 3, 16, 16, generator=g), "proprio": torch.randn(b, t + 1, 2, generator=g),
            "actions": torch.randn(b, t, 2, generator=g)}


def test_configuration_validation_and_parameters():
    assert ModelConfig(**BASE).fusion_normalization == "none"
    ModelConfig(**BASE, fusion_normalization="rms")
    with pytest.raises(ValueError):
        ModelConfig(**BASE, fusion_normalization="layer")
    torch.manual_seed(3)
    plain = AistheionModel(ModelConfig(**BASE))
    torch.manual_seed(3)
    normed = AistheionModel(ModelConfig(**BASE, fusion_normalization="rms"))
    assert unique_parameters(normed) == unique_parameters(plain) + 3 * 8
    assert plain.fusion.visual_norm is None and normed.fusion.visual_norm is not None
    plain_state, normed_state = plain.state_dict(), normed.state_dict()
    for key, value in plain_state.items():
        assert torch.equal(value, normed_state[key]), key
    assert {"fusion.visual_norm.weight", "fusion.proprio_norm.weight", "fusion.action_norm.weight"} <= set(normed_state)


@pytest.mark.parametrize("fusion", ["sum", "gated", "cross_attention"])
def test_each_modality_enters_at_unit_rms_regardless_of_input_scale(fusion):
    torch.manual_seed(4)
    config = ModelConfig(**BASE, fusion=fusion, fusion_normalization="rms")
    module = MultimodalFusion(config).eval()
    b, t, n, w = 2, 3, 4, 8
    visual = torch.randn(b, t, w) * 45.
    proprio, previous = torch.randn(b, t, 2), torch.randn(b, t, 2)
    tokens = torch.randn(b, t, n, w)
    with torch.no_grad():
        normed_visual = module.visual_norm(visual)
        rms = normed_visual.square().mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones(b, t), atol=1e-4)
    with torch.no_grad():
        out = module(visual, proprio, previous, tokens if fusion == "cross_attention" else None)
        scaled = module(visual * 1000., proprio, previous, tokens if fusion == "cross_attention" else None)
    assert out.shape == (b, t, w)
    # The fused output does not depend on the visual scale once each modality is normalized.
    assert torch.allclose(out, scaled, atol=1e-4)
    if fusion == "sum":
        with torch.no_grad():
            expected = (module.visual_norm(visual) + module.proprio_norm(module.proprio(proprio))
                        + module.action_norm(module.past_action(previous)))
        assert torch.allclose(out, expected)


def test_zero_previous_action_stays_zero_and_normalization_is_frame_local():
    torch.manual_seed(5)
    module = MultimodalFusion(ModelConfig(**BASE, fusion_normalization="rms")).eval()
    visual, proprio = torch.randn(1, 2, 8), torch.randn(1, 2, 2)
    with torch.no_grad():
        zero_action = module.action_norm(module.past_action(torch.zeros(1, 2, 2)))
    assert torch.equal(zero_action, torch.zeros(1, 2, 8))
    x = torch.randn(4, 8, requires_grad=True)
    jacobian = torch.autograd.functional.jacobian(lambda v: module.visual_norm(v), x)
    for i in range(4):
        for j in range(4):
            if i != j:
                assert torch.count_nonzero(jacobian[i, :, j, :]) == 0
    with torch.no_grad():
        out = module(visual, proprio, torch.randn(1, 2, 2))
    assert out.shape == (1, 2, 8)


def test_model_integration_trains_and_streams():
    torch.manual_seed(6)
    config = ModelConfig(**BASE, fusion_normalization="rms", latent_standardization="batch")
    model = AistheionModel(config).train()
    total, _ = loss_terms(model, batch(seed=7), 1., 0., OBJECTIVE)
    total.backward()
    assert torch.isfinite(total)
    assert all(norm.weight.grad is not None for norm in (model.fusion.visual_norm, model.fusion.proprio_norm, model.fusion.action_norm))
    model.eval()
    data = batch(seed=8)
    with torch.no_grad():
        out = model.forward_latent(**data)
        belief, policy, _ = model.observe(data["rgb"][:, :-1], data["proprio"][:, :-1],
                                          torch.cat((torch.zeros_like(data["actions"][:, :1]), data["actions"][:, :-1]), 1))
    assert torch.allclose(out["belief"], belief, atol=1e-5) and torch.isfinite(policy).all()
