"""The pool probe reads the shared and reserved slices of a reserved-channel model (P004)."""
import importlib.util
from pathlib import Path

import numpy as np
import torch

from aistheion.models import AistheionModel, ModelConfig


def load():
    spec = importlib.util.spec_from_file_location("probe_pool_attention", Path(__file__).resolve().parents[1] / "scripts" / "probe_pool_attention.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def episodes_and_pairs(T=4, families=6):
    """Synthetic recorded episodes: pairs differ only inside the 16-row panel region of the first frame."""
    g = np.random.default_rng(0); episodes, pairs = {}, []
    for f in range(families):
        base = g.integers(0, 255, size=(T, 3, 48, 32), dtype=np.uint8)
        for side in range(2):
            rgb = base.copy()
            rgb[0, :, :16, :16] = 40 + 170 * side  # the cue panel (region [0, 16, 0, 16]) differs between the two sides
            episode_id = f"e{f}_{side}"
            episodes[episode_id] = {"rgb": rgb, "proprio": g.random((T, 2)).astype(np.float32) * 512, "actions": g.random((T - 1, 2)).astype(np.float32),
                                    "meta": {"family_id": f"fam{f}"}}
        pairs.append((f"e{f}_0", f"e{f}_1"))
    return episodes, pairs


def read(model):
    module = load()
    episodes, pairs = episodes_and_pairs()
    return module.read_model(model, {}, episodes, pairs, region=(0, 16, 0, 16), blank_tick=1, decision_tick=2, panel_rows=16, tick_stride=1, render_ticks=1)


def test_reserved_slices_are_read_and_the_reserved_slice_sees_only_the_panel():
    torch.manual_seed(0)
    base = dict(image_size=32, image_height=48, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
                vision_pool="attention", latent_dim=8, latent_hidden_dim=16)
    plain = read(AistheionModel(ModelConfig(**base)).eval())
    assert "reserved_slice_pair_separation" not in plain["cue_tick"]
    reserved = read(AistheionModel(ModelConfig(**base, pool_reserved_width=4, pool_reserved_region=(0, 16, 0, 16))).eval())
    cue = reserved["cue_tick"]
    assert cue["reserved_width"] == 4 and cue["reserved_slice_pair_separation"]["n"] == 6 and cue["shared_slice_pair_separation"]["n"] == 6
    assert cue["reserved_slice_pair_separation"]["median"] > 0 and cue["panel_token_pair_separation"]["median"] > 0
    assert cue["pooled_pair_separation"]["n"] == 6


def test_panel_mean_separation_is_read_for_every_model():
    torch.manual_seed(1)
    base = dict(image_size=32, image_height=48, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
                vision_pool="attention", latent_dim=8, latent_hidden_dim=16)
    plain = read(AistheionModel(ModelConfig(**base)).eval())
    cue = plain["cue_tick"]
    assert cue["panel_mean_pair_separation"]["n"] == 6 and cue["panel_mean_pair_separation"]["median"] > 0
    assert cue["panel_mean_pair_separation"]["median"] <= cue["panel_token_pair_separation"]["median"] * 4
