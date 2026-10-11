import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from aistheion.models import AistheionModel, ModelConfig


def load():
    spec = importlib.util.spec_from_file_location("probe_pool_attention", Path(__file__).resolve().parents[1] / "scripts" / "probe_pool_attention.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def small_config():
    return ModelConfig(image_size=32, image_height=48, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2, vision_pool="attention", latent_dim=8, latent_hidden_dim=16)


def test_region_and_point_masks_follow_the_patch_grid():
    module = load()
    developer = ModelConfig(image_size=224, image_height=288, patch_size=16, width=64, heads=4, spatial_layers=2, mlp_ratio=4, vision_pool="attention", latent_dim=64)
    assert module.patch_grid(developer) == (18, 14)
    mask = module.region_patch_mask(developer, (0, 64, 0, 64))
    assert mask.sum() == 16 and mask.reshape(18, 14)[:4, :4].all() and not mask.reshape(18, 14)[4:, :].any()
    point = module.point_patch_mask(developer, 64 + 112, 112, radius=1)
    assert point.sum() == 9 and point.reshape(18, 14)[11, 7]
    row, col = module.native_pixel((256.0, 256.0), developer, 64)
    assert row == pytest.approx(64 + 112) and col == pytest.approx(112)


def test_pool_attention_rows_sum_to_one_and_effective_patches_are_bounded():
    module = load(); torch.manual_seed(0)
    config = small_config(); model = AistheionModel(config).eval()
    frames = torch.rand(1, 3, 3, 48, 32)
    tokens = model.visual_tokens(frames)
    attention = module.pool_attention(model, tokens)
    assert attention.shape == (1, 3, 2, 24)
    assert torch.allclose(attention.sum(-1), torch.ones(1, 3, 2), atol=1e-5)
    effective = module.entropy_effective_patches(attention)
    assert (effective > 0).all() and (effective <= 24 + 1e-4).all()
    uniform = torch.full((24,), 1 / 24)
    assert module.entropy_effective_patches(uniform).item() == pytest.approx(24.0, rel=1e-5)


def test_render_next_panel_matches_the_next_frame_term_shapes():
    module = load(); torch.manual_seed(1)
    config = small_config(); model = AistheionModel(config).eval()
    rgb = (np.random.default_rng(0).random((6, 3, 48, 32)) * 255).astype(np.uint8)
    proprio = np.zeros((6, 2), dtype=np.float32); actions = np.zeros((5, 2), dtype=np.float32)
    rendered, true = module.render_next_panel(model, {"sequence_contract": {}}, rgb, proprio, actions, (0, 16, 0, 16), ticks=2)
    assert rendered.shape == (2, 3, 16, 16) and true.shape == (2, 3, 16, 16)
    assert torch.allclose(true[0], torch.from_numpy(rgb[1, :, :16, :16].astype(np.float32) / 255.0))
    assert (rendered >= 0).all() and (rendered <= 1).all()


def test_ridge_regression_recovers_a_linear_map_with_grouped_folds():
    module = load(); rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 8)); W = rng.normal(size=(8, 2)); Y = X @ W + 0.01 * rng.normal(size=(400, 2))
    groups = [f"g{i % 40}" for i in range(400)]
    fit = module.ridge_regression_cv(X, Y, groups)
    assert fit["rows"] == 400 and fit["variance_explained"] > 0.99 and fit["rmse"] < 0.05 and len(fit["rmse_columns"]) == 2
    noise = module.ridge_regression_cv(X, rng.normal(size=(400, 2)), groups)
    assert noise["variance_explained"] < 0.2


def test_relative_separation_and_summaries():
    module = load()
    assert module.relative_separation([1.0, 0.0], [1.0, 0.0]) == 0.0
    assert module.relative_separation([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(2.0)
    assert module.summarize([]) == {"n": 0, "median": None, "mean": None}
    assert module.summarize([1.0, None, 3.0])["median"] == pytest.approx(2.0)
