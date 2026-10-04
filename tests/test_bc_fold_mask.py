"""The behavior-cloning path folds the initial pooled-feature statistics on real observations only."""
import numpy as np
import torch

from aistheion.model import ModelConfig, AistheionModel, loss_terms
from aistheion.models.objectives import ObjectiveConfig


def make_batch(B=3, T=9, valid_lengths=(9, 6, 4)):
    rgb = torch.rand(B, T + 1, 3, 32, 32); proprio = torch.randn(B, T + 1, 2); actions = torch.rand(B, T, 2) * 2 - 1
    lengths = torch.tensor(valid_lengths); steps = torch.arange(T)
    observation_mask = torch.arange(T + 1)[None] <= lengths[:, None]
    rgb = rgb * observation_mask[:, :, None, None, None]  # right padding is black, as the loader pads
    transition_mask = steps[None] < lengths[:, None]
    policy_mask = (steps[None] >= 2) & transition_mask
    return {"rgb": rgb, "proprio": proprio, "actions": actions, "transition_mask": transition_mask, "observation_mask": observation_mask, "policy_loss_mask": policy_mask, "prediction_loss_mask": policy_mask.clone()}


def model_with_fold(seed=0):
    torch.manual_seed(seed)
    config = ModelConfig(image_size=32, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1, proprio_dim=2, action_dim=2,
                         latent_dim=16, latent_hidden_dim=32, pixel_head="linear", vision_pool="attention", vision_standardization="initial")
    return AistheionModel(config)


def test_bc_fold_uses_only_real_observations():
    batch = make_batch()
    reference = model_with_fold(); reference.train()
    # the fold the loader's real observations imply: statistics of the pooled features over valid frames of rgb[:, :-1]
    frames = batch["rgb"][:, :-1]; valid = batch["observation_mask"][:, :-1]
    with torch.no_grad():
        tokens = reference.vision.tokens(frames)
        pooled = reference.vision._pool(tokens)
        values = pooled[valid]
        mean = values.mean(0); std = (values.var(0, unbiased=False) + reference.vision.epsilon).sqrt()
    model = model_with_fold(); model.train()
    assert int(model.vision.initial_standardized) == 0
    loss_terms(model, batch, 0.0, 1.0, ObjectiveConfig(name="pixel"))
    assert int(model.vision.initial_standardized) == 1
    layer = model.vision._fold_layer(); ref_layer = reference.vision._fold_layer()
    torch.testing.assert_close(layer.weight, ref_layer.weight / std[:, None])
    torch.testing.assert_close(layer.bias, (ref_layer.bias - mean) / std)
    # after the fold the real observations' pooled features are standardized and the padding is not part of that
    model.eval()
    with torch.no_grad():
        folded = model.vision(frames)[valid]
    torch.testing.assert_close(folded.mean(0), torch.zeros(16), atol=1e-4, rtol=0)
    torch.testing.assert_close(folded.std(0, unbiased=False), torch.ones(16), atol=1e-3, rtol=0)


def test_masked_and_unmasked_folds_differ_when_padding_is_present():
    batch = make_batch()
    masked = model_with_fold(); masked.train()
    loss_terms(masked, batch, 0.0, 1.0, ObjectiveConfig(name="pixel"))
    unmasked = model_with_fold(); unmasked.train()
    with torch.no_grad():
        unmasked.vision(batch["rgb"][:, :-1])  # a fold over every frame, padding included
    assert not torch.allclose(masked.vision._fold_layer().bias, unmasked.vision._fold_layer().bias)


def test_observe_outputs_do_not_depend_on_the_mask_without_a_fold():
    torch.manual_seed(1)
    config = ModelConfig(image_size=32, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1, proprio_dim=2, action_dim=2, latent_dim=16, latent_hidden_dim=32, pixel_head="linear")
    model = AistheionModel(config).eval(); batch = make_batch()
    with torch.no_grad():
        a = model.forward_policy(batch["rgb"], batch["proprio"], batch["actions"])["policy"]
        b = model.forward_policy(batch["rgb"], batch["proprio"], batch["actions"], observation_mask=batch["observation_mask"])["policy"]
    torch.testing.assert_close(a, b, atol=0, rtol=0)
