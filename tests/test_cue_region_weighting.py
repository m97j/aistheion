import pytest
import torch

from aistheion.models.objectives import ObjectiveConfig, _masked_mse, _weighted_mse, cue_region_weights


def test_cue_region_config_validation():
    base = dict(name="latent_sigreg")
    assert ObjectiveConfig(**base).cue_region == ()
    cfg = ObjectiveConfig(**base, cue_region=[0, 64, 0, 64], cue_region_weight=16.0, reconstruction_weight=1.0, reconstruction_weighting="cue_region")
    assert cfg.cue_region == (0, 64, 0, 64)
    with pytest.raises(ValueError, match="requires cue_region"):
        ObjectiveConfig(**base, reconstruction_weighting="cue_region")
    with pytest.raises(ValueError, match="requires cue_region"):
        ObjectiveConfig(**base, pixel_weighting="cue_region")
    with pytest.raises(ValueError, match="four nonnegative integers"):
        ObjectiveConfig(**base, cue_region=[64, 0, 0, 64])
    with pytest.raises(ValueError, match="finite and positive"):
        ObjectiveConfig(**base, cue_region=[0, 64, 0, 64], cue_region_weight=0.0)
    with pytest.raises(ValueError, match="uniform/cue_region"):
        ObjectiveConfig(**base, pixel_weighting="foreground")


def test_cue_region_weight_map_keeps_scale_and_raises_the_panel_share():
    target = torch.zeros(2, 3, 3, 288, 224)
    weights = cue_region_weights(target, (0, 64, 0, 64), 16.0)
    assert weights.shape == (1, 1, 288, 224) and weights.mean().item() == pytest.approx(1.0, abs=1e-6)
    panel_share = weights[:, :, :64, :64].sum() / weights.sum()
    assert 0.45 < panel_share.item() < 0.55  # about half of the loss at weight 16, from about 6 percent uniform
    uniform = cue_region_weights(target, (0, 64, 0, 64), 1.0)
    assert torch.allclose(uniform, torch.ones_like(uniform))
    with pytest.raises(ValueError, match="outside the frame"):
        cue_region_weights(target, (0, 300, 0, 64), 2.0)


def test_weighted_error_inside_the_panel_counts_more_than_outside():
    target = torch.zeros(1, 2, 3, 288, 224); mask = torch.ones(1, 2, dtype=torch.bool)
    inside, outside = target.clone(), target.clone()
    inside[..., 10:20, 10:20] = 1.0; outside[..., 200:210, 100:110] = 1.0   # the same number of wrong pixels
    weights = cue_region_weights(target, (0, 64, 0, 64), 16.0)
    assert _masked_mse(inside, target, mask).item() == pytest.approx(_masked_mse(outside, target, mask).item())
    ratio = _weighted_mse(inside, target, mask, weights).item() / _weighted_mse(outside, target, mask, weights).item()
    assert ratio == pytest.approx(16.0, rel=1e-4)
