"""The running pooled-feature standardization keeps unit spread while training and uses running estimates at inference."""
import pytest
import torch

from aistheion.model import ModelConfig, AistheionModel, loss_terms
from aistheion.models.objectives import ObjectiveConfig


def config(**overrides):
    base = dict(image_size=32, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1, proprio_dim=2, action_dim=2,
                latent_dim=16, latent_hidden_dim=32, pixel_head="linear", vision_pool="attention", vision_standardization="running")
    base.update(overrides)
    return ModelConfig(**base)


def test_configuration_validation():
    assert config().vision_standardization == "running" and config(vision_pool="mean").vision_standardization == "running"
    with pytest.raises(ValueError, match="vision_standardization must"):
        config(vision_standardization="batch")
    with pytest.raises(ValueError, match="momentum"):
        config(vision_standardization_momentum=0.0)
    with pytest.raises(ValueError, match="momentum"):
        config(vision_standardization_momentum=1.5)


def test_training_forward_standardizes_valid_observations_and_updates_the_running_estimates():
    torch.manual_seed(0)
    model = AistheionModel(config()); model.train()
    rgb = torch.rand(3, 9, 3, 32, 32); valid = torch.arange(9)[None] < torch.tensor([9, 6, 4])[:, None]
    rgb = rgb * valid[:, :, None, None, None]
    assert int(model.vision.running_batches) == 0
    out = model.vision(rgb, valid=valid)
    assert out.shape == (3, 9, 16)
    values = out[valid]
    torch.testing.assert_close(values.mean(0), torch.zeros(16), atol=1e-4, rtol=0)
    torch.testing.assert_close(values.std(0, unbiased=False), torch.ones(16), atol=1e-2, rtol=0)
    assert int(model.vision.running_batches) == 1 and not torch.allclose(model.vision.running_mean, torch.zeros(16))
    # the padding frames were not part of the statistics: standardizing them does not give zero mean
    assert (out[~valid].abs().mean() > 0.05)


def test_eval_uses_running_estimates_and_is_input_dependent():
    torch.manual_seed(1)
    model = AistheionModel(config(vision_standardization_momentum=1.0)); model.train()
    rgb = torch.rand(4, 5, 3, 32, 32)
    with torch.no_grad():
        trained = model.vision(rgb)
    model.eval()
    with torch.no_grad():
        again = model.vision(rgb)
        other = model.vision(torch.rand(4, 5, 3, 32, 32))
    # momentum 1 makes the running estimates the last batch's, so eval reproduces the training standardization up to the variance correction
    assert torch.allclose(trained, again, atol=0.15)
    assert not torch.allclose(again, other)
    assert torch.allclose(model.vision(rgb), again, atol=0, rtol=0)


def test_a_collapsing_pooled_feature_is_rescaled_to_unit_spread():
    torch.manual_seed(2)
    model = AistheionModel(config(vision_standardization_epsilon=1e-12)); model.train()
    with torch.no_grad():  # shrink the pool's output projection a thousandfold: the raw pooled feature nearly collapses
        model.vision.spatial_pool.out.weight.mul_(1e-3)
    rgb = torch.rand(4, 6, 3, 32, 32)
    with torch.no_grad():
        raw = model.vision._pool(model.vision.tokens(rgb)); out = model.vision(rgb)
    assert raw.reshape(-1, 16).std(0).mean() < 1e-2
    assert abs(out.reshape(-1, 16).std(0, unbiased=False).mean() - 1.0) < 0.05


def test_behavior_cloning_path_trains_and_the_buffers_round_trip_through_the_state_dict():
    torch.manual_seed(3)
    model = AistheionModel(config()); model.train()
    B, T = 3, 7; rgb = torch.rand(B, T + 1, 3, 32, 32); proprio = torch.randn(B, T + 1, 2); actions = torch.rand(B, T, 2) * 2 - 1
    lengths = torch.tensor([7, 5, 4]); steps = torch.arange(T)
    batch = {"rgb": rgb, "proprio": proprio, "actions": actions, "transition_mask": steps[None] < lengths[:, None], "observation_mask": torch.arange(T + 1)[None] <= lengths[:, None]}
    batch["policy_loss_mask"] = (steps[None] >= 2) & batch["transition_mask"]; batch["prediction_loss_mask"] = batch["policy_loss_mask"].clone()
    loss, metrics = loss_terms(model, batch, 0.0, 1.0, ObjectiveConfig(name="pixel"))
    loss.backward()
    assert torch.isfinite(loss) and int(model.vision.running_batches) == 1
    assert model.vision.spatial_pool.out.weight.grad is not None and torch.isfinite(model.vision.spatial_pool.out.weight.grad).all()
    state = model.state_dict()
    assert {"vision.running_mean", "vision.running_var", "vision.running_batches"} <= set(state)
    clone = AistheionModel(config()); clone.load_state_dict(state, strict=True)
    assert int(clone.vision.running_batches) == 1 and torch.equal(clone.vision.running_var, model.vision.running_var)
