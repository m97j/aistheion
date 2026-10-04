"""Explicit block-centroid targets on the rolled belief and the projected embedding: heads, terms, masks, diagnostics."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("diagnose_latent_information", ROOT / "scripts" / "diagnose_latent_information.py")
diagnose = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diagnose)
from aistheion.models import ModelConfig, AistheionModel, loss_terms  # noqa: E402
from aistheion.models.objectives import BLOCK_COLOR, ObjectiveConfig, image_centroid_targets  # noqa: E402
from aistheion.models.core import unique_parameters  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="attention", latent_dim=4, latent_hidden_dim=8)
SIGREG = dict(sigreg_weight=0., sigreg_knots=5, sigreg_projections=8)


def batch(seed=0, b=2, t=5, missing=()):
    """Random frames with a 4x4 block-coloured square at a seeded position; ``missing`` names (b, t) frames without it."""
    g = torch.Generator().manual_seed(seed)
    rgb = torch.rand(b, t + 1, 3, 16, 16, generator=g) * 0.2 + 0.7  # bright background far from the block colour
    colour = torch.tensor(BLOCK_COLOR, dtype=torch.float32).view(3, 1, 1) / 255.0
    for i in range(b):
        for j in range(t + 1):
            if (i, j) in missing:
                continue
            y, x = torch.randint(0, 13, (2,), generator=g).tolist()
            rgb[i, j, :, y:y + 4, x:x + 4] = colour
    return {"rgb": rgb, "proprio": torch.randn(b, t + 1, 2, generator=g), "actions": torch.randn(b, t, 2, generator=g).clamp(-1, 1)}


def inputs(data):
    return data["rgb"], data["proprio"], data["actions"]


def test_validation():
    ObjectiveConfig(name="latent_sigreg", block_weight=1., embedding_block_weight=2.)
    assert ObjectiveConfig(name="latent_sigreg").block_weight == 0. and ObjectiveConfig(name="latent_sigreg").embedding_block_weight == 0.
    for field in ("block_weight", "embedding_block_weight"):
        with pytest.raises(ValueError):
            ObjectiveConfig(name="latent_sigreg", **{field: -1.})
        with pytest.raises(ValueError):
            ObjectiveConfig(name="pixel", **{field: 1.})
    with pytest.raises(ValueError):
        ModelConfig(**BASE, block_head="yes")
    with pytest.raises(ValueError):
        ModelConfig(**{**BASE, "latent_dim": 0}, block_head=True)
    with pytest.raises(ValueError, match="model.block_head"):
        loss_terms(AistheionModel(ModelConfig(**BASE)), batch(), 1., 0., ObjectiveConfig(name="latent_sigreg", **SIGREG, block_weight=1.))


def test_heads_add_only_their_own_parameters_and_keep_the_seeded_initialization():
    torch.manual_seed(3)
    without = AistheionModel(ModelConfig(**BASE, embedding_proprio_head=True))
    torch.manual_seed(3)
    with_heads = AistheionModel(ModelConfig(**BASE, embedding_proprio_head=True, block_head=True))
    assert unique_parameters(with_heads) == unique_parameters(without) + (8 * 2 + 2) + (4 * 2 + 2)
    others = [(n, p) for n, p in with_heads.named_parameters() if not n.startswith(("block_head", "embedding_block_head"))]
    for (name, a), (_, b) in zip(without.named_parameters(), others):
        torch.testing.assert_close(a, b, msg=name)
    out = with_heads.forward_latent(*inputs(batch()))
    assert out["next_block"].shape == (2, 5, 2) and out["embedding_block"].shape == (2, 6, 2)
    plain = without.forward_latent(*inputs(batch()))
    assert "next_block" not in plain and "embedding_block" not in plain


def test_terms_match_a_direct_computation_and_zero_weights_leave_the_objective_unchanged():
    torch.manual_seed(1)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2, block_head=True)).train()
    data = batch(seed=2)
    objective = ObjectiveConfig(name="latent_sigreg", **SIGREG, block_weight=3., embedding_block_weight=5.)
    total, metrics = loss_terms(model, data, 1., 0., objective)
    with torch.no_grad():
        out = model.forward_latent(*inputs(data))
        targets, valid = image_centroid_targets(data["rgb"])
        assert bool(valid.all())
        expected_block = (out["next_block"] - targets[:, 2:]).square().mean()
        expected_embedding = (out["embedding_block"] - targets).square().mean()
    torch.testing.assert_close(metrics["block_prediction"], expected_block)
    torch.testing.assert_close(metrics["embedding_block_prediction"], expected_embedding)
    torch.testing.assert_close(metrics["block_valid_fraction"], torch.tensor(1.))
    torch.testing.assert_close(total, metrics["latent_prediction"] + 3. * metrics["block_prediction"] + 5. * metrics["embedding_block_prediction"])
    # With both weights zero the heads are inert: bitwise the same objective as the model without them.
    torch.manual_seed(4)
    plain = AistheionModel(ModelConfig(**BASE, prediction_horizon=2))
    torch.manual_seed(4)
    inert = AistheionModel(ModelConfig(**BASE, prediction_horizon=2, block_head=True))
    off = ObjectiveConfig(name="latent_sigreg", **SIGREG)
    a, ma = loss_terms(plain, data, 1., 0., off)
    b, mb = loss_terms(inert, data, 1., 0., off)
    assert torch.equal(a, b) and "block_prediction" not in mb and "embedding_block_prediction" not in mb and "block_valid_fraction" not in mb


def test_gradient_reach_of_each_term():
    torch.manual_seed(5)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2, block_head=True)).train()
    data = batch(seed=6)
    objective = ObjectiveConfig(name="latent_sigreg", **SIGREG, block_weight=1., embedding_block_weight=1.)
    _, metrics = loss_terms(model, data, 1., 0., objective)

    def grads(term):
        model.zero_grad(set_to_none=True)
        term.backward(retain_graph=True)
        return {name: (p.grad.abs().sum().item() if p.grad is not None else 0.) for name, p in model.named_parameters()}

    rolled = grads(metrics["block_prediction"])
    assert rolled["block_head.weight"] > 0 and rolled["transition.0.weight"] > 0 and rolled["vision.patch.weight"] > 0
    assert any(v > 0 for n, v in rolled.items() if n.startswith("backbone.")) and any(v > 0 for n, v in rolled.items() if n.startswith("fusion."))
    assert all(v == 0 for n, v in rolled.items() if n.startswith(("latent_projector.", "latent_predictor.", "embedding_block_head", "proprio_head")))
    embedding = grads(metrics["embedding_block_prediction"])
    assert embedding["embedding_block_head.weight"] > 0 and embedding["vision.patch.weight"] > 0
    assert any(v > 0 for n, v in embedding.items() if n.startswith("latent_projector."))
    assert all(v == 0 for n, v in embedding.items() if n.startswith(("transition.", "backbone.", "block_head.")))


def test_validity_mask_excludes_frames_without_the_block_and_an_all_invalid_batch_raises():
    torch.manual_seed(7)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2, block_head=True)).eval()
    data = batch(seed=8, missing={(0, 4), (1, 5)})
    _, valid = image_centroid_targets(data["rgb"])
    assert not bool(valid[0, 4]) and not bool(valid[1, 5]) and int(valid.sum()) == 10
    objective = ObjectiveConfig(name="latent_sigreg", **SIGREG, block_weight=1., embedding_block_weight=1.)
    with torch.no_grad():
        _, metrics = loss_terms(model, data, 1., 0., objective)
        torch.testing.assert_close(metrics["block_valid_fraction"], torch.tensor(10 / 12))
        # Both terms equal the direct masked computation over the valid positions only.
        out = model.forward_latent(*inputs(data))
        targets, present = image_centroid_targets(data["rgb"])
        rolled_mask = present[:, 2:]
        block = (out["next_block"] - targets[:, 2:]).square().mean(-1)[rolled_mask].mean()
        embedding = (out["embedding_block"] - targets).square().mean(-1)[present].mean()
    torch.testing.assert_close(metrics["block_prediction"], block)
    torch.testing.assert_close(metrics["embedding_block_prediction"], embedding)
    everything_missing = batch(seed=9, missing={(i, j) for i in range(2) for j in range(6)})
    with pytest.raises(ValueError, match="valid target"):
        loss_terms(model, everything_missing, 1., 0., objective)


def test_diagnostic_handles_partially_valid_frames_and_serialises():
    torch.manual_seed(13)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2, block_head=True)).eval()
    data = batch(seed=14, b=2, t=5, missing={(0, 4), (1, 1)})
    _, valid = image_centroid_targets(data["rgb"])
    anchor_and_target = int((valid[:, :4] & valid[:, 2:6]).sum())
    diagnostics = diagnose.Diagnostics(model, (1, 2))
    diagnostics.add_batch(data, torch.randperm(10, generator=torch.Generator().manual_seed(0)))
    report = diagnostics.report()
    section = report["block_prediction"]
    assert section["elements"] == 2 * anchor_and_target and 0 < section["valid_fraction"] < 1
    assert all(v["elements"] == 2 * anchor_and_target for v in section["interventions"].values())
    assert report["embedding_block_prediction"]["elements"] == 2 * int(valid.sum())
    json.dumps(report, allow_nan=False)  # every value finite and serialisable
    objective = {"name": "latent_sigreg", "sigreg_weight": .09, "sigreg_knots": 5, "sigreg_projections": 8, "action_conditioning": True,
                 "variance_weight": 0., "proprio_weight": 0., "pixel_weight": 0., "reconstruction_weight": 0., "embedding_proprio_weight": 0.,
                 "block_weight": 1., "embedding_block_weight": 1.}
    with torch.enable_grad():
        measured = diagnose.gradient_norms(model, data, objective, 1., torch.randn(4, 8))
    assert all(math.isfinite(v) for v in measured["term_values"].values()) and "block" in measured["term_values"]
    nothing = batch(seed=15, missing={(i, j) for i in range(2) for j in range(6)})
    with torch.enable_grad():
        empty = diagnose.gradient_norms(model, nothing, objective, 1., torch.randn(4, 8))
    assert "block" not in empty["term_values"] and "embedding_block" not in empty["term_values"]
    assert all(math.isfinite(v) for v in empty["term_values"].values())


def test_targets_are_identical_under_bf16_autocast():
    data = batch(seed=10)
    reference, valid = image_centroid_targets(data["rgb"])
    as_uint8 = (data["rgb"] * 255).round().to(torch.uint8)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        under_autocast, valid_autocast = image_centroid_targets(data["rgb"])
        uint8_autocast, _ = image_centroid_targets(as_uint8)
    assert torch.equal(reference, under_autocast) and torch.equal(valid, valid_autocast)
    assert under_autocast.dtype == torch.float32 and not under_autocast.requires_grad
    torch.testing.assert_close(uint8_autocast, image_centroid_targets(as_uint8)[0])


def test_diagnostic_reports_block_sections_and_their_gradients():
    torch.manual_seed(11)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2, block_head=True)).eval()
    data = batch(seed=12, b=3, t=5)
    diagnostics = diagnose.Diagnostics(model, (1, 2))
    diagnostics.add_batch(data, torch.randperm(15, generator=torch.Generator().manual_seed(0)))
    report = diagnostics.report()
    section = report["block_prediction"]
    assert section["elements"] == 3 * 4 * 2 and section["valid_fraction"] == 1.0 and section["prediction_over_persistence"] > 0
    assert set(section["interventions"]) == set(diagnose.INTERVENTIONS)
    assert all(v["elements"] == 3 * 4 * 2 and v["prediction_over_factual_prediction"] > 0 for v in section["interventions"].values())
    embedding = report["embedding_block_prediction"]
    assert embedding["elements"] == 3 * 6 * 2 and embedding["prediction_over_batch_mean"] > 0
    plain = diagnose.Diagnostics(AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).eval(), (1, 2))
    plain.add_batch(data, torch.randperm(15, generator=torch.Generator().manual_seed(0)))
    assert plain.report()["block_prediction"] is None and plain.report()["embedding_block_prediction"] is None
    objective = {"name": "latent_sigreg", "sigreg_weight": .09, "sigreg_knots": 5, "sigreg_projections": 8, "action_conditioning": True,
                 "variance_weight": 0., "proprio_weight": 0., "pixel_weight": 0., "reconstruction_weight": 0., "embedding_proprio_weight": 0.,
                 "block_weight": 14., "embedding_block_weight": 27.}
    with torch.enable_grad():
        measured = diagnose.gradient_norms(model, data, objective, 1., torch.randn(4, 8))
    norms = measured["gradient_norms"]
    assert norms["block"]["block_head"]["l2"] > 0 and norms["block"]["transition"]["l2"] > 0 and norms["block"]["latent_projector"]["l2"] == 0
    assert norms["embedding_block"]["embedding_block_head"]["l2"] > 0 and norms["embedding_block"]["latent_projector"]["l2"] > 0
    assert norms["embedding_block"]["transition"]["l2"] == 0 and norms["embedding_block"]["backbone"]["l2"] == 0
    assert norms["prediction"]["block_head"]["l2"] == 0 and norms["prediction"]["embedding_block_head"]["l2"] == 0
    assert norms["objective_total"]["block_head"]["l2"] > 0 and norms["objective_total"]["embedding_block_head"]["l2"] > 0
    assert measured["objective_weights"]["block_weight"] == 14. and measured["objective_weights"]["embedding_block_weight"] == 27.
    assert sum(measured["parameter_counts"].values()) == unique_parameters(model)
