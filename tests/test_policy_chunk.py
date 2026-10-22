"""Amendment A6: action chunking with temporal ensembling (the discretized head predicts a chunk of future actions; the
streaming executor runs the first action or the ACT temporal ensemble)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.models import AistheionModel, ModelConfig  # noqa: E402
from aistheion.models.core import DiscretizedPolicyHead  # noqa: E402
from aistheion.models.objectives import loss_terms, policy_loss  # noqa: E402
from aistheion.environments.po_policy import StreamingPOPolicy  # noqa: E402

BASE = dict(image_size=16, image_height=24, patch_size=8, width=16, heads=2, vision_pool="mean", temporal_layers=2, latent_dim=8, latent_hidden_dim=16)


def batch(seed=0, b=2, t=6):
    g = torch.Generator().manual_seed(seed)
    return {"rgb": torch.rand(b, t + 1, 3, 24, 16, generator=g), "proprio": torch.rand(b, t + 1, 2, generator=g) - .5,
            "actions": (torch.rand(b, t, 2, generator=g) * 2 - 1), "policy_loss_mask": torch.ones(b, t, dtype=torch.bool), "prediction_loss_mask": torch.ones(b, t, dtype=torch.bool)}


def test_configuration_and_head_shapes():
    for bad in (0, -1, 2.0):
        with pytest.raises(ValueError):
            ModelConfig(**BASE, policy_head="discretized", policy_chunk=bad)
    with pytest.raises(ValueError):
        ModelConfig(**BASE, policy_head="deterministic", policy_chunk=3)
    with pytest.raises(ValueError):
        ModelConfig(**BASE, policy_head="discretized", policy_chunk=3, policy_ensemble_decay=-1.)
    head = DiscretizedPolicyHead(16, 2, 11, chunk=4)
    logits = head(torch.randn(3, 5, 16))
    assert logits.shape == (3, 5, 4, 2, 11) and head.decode(logits).shape == (3, 5, 4, 2)
    assert DiscretizedPolicyHead(16, 2, 11)(torch.randn(3, 5, 16)).shape == (3, 5, 2, 11)


def test_chunk_one_is_the_legacy_head_exactly():
    torch.manual_seed(1)
    legacy = AistheionModel(ModelConfig(**BASE, policy_head="discretized", policy_bins=11)).eval()
    torch.manual_seed(1)
    explicit = AistheionModel(ModelConfig(**BASE, policy_head="discretized", policy_bins=11, policy_chunk=1)).eval()
    data = batch()
    a = legacy.forward_policy(data["rgb"], data["proprio"], data["actions"]); b = explicit.forward_policy(data["rgb"], data["proprio"], data["actions"])
    torch.testing.assert_close(a["policy_logits"], b["policy_logits"]); torch.testing.assert_close(a["policy"], b["policy"])
    assert explicit.policy_chunk(a["belief"]).shape == (2, 6, 1, 2)


def test_chunked_interfaces_and_objective():
    torch.manual_seed(2)
    model = AistheionModel(ModelConfig(**BASE, policy_head="discretized", policy_bins=11, policy_chunk=3))
    data = batch()
    out = model.forward_policy(data["rgb"], data["proprio"], data["actions"])
    assert out["policy_logits"].shape == (2, 6, 3, 2, 11) and out["policy"].shape == (2, 6, 2)
    torch.testing.assert_close(out["policy"], model.policy.decode(out["policy_logits"])[:, :, 0])
    belief, first, _ = model.eval().observe(data["rgb"][:, :1], data["proprio"][:, :1], torch.zeros(2, 1, 2))
    _, chunk, _ = model.observe(data["rgb"][:, :1], data["proprio"][:, :1], torch.zeros(2, 1, 2), return_chunk=True)
    assert chunk.shape == (2, 1, 3, 2) and torch.allclose(chunk[:, :, 0], first)
    model.train()
    total, metrics = loss_terms(model, data, prediction_weight=0., policy_weight=1.)
    assert float(metrics["bc"]) > 0 and float(metrics["bc_mse"]) >= 0
    total.backward()
    assert float(model.policy.net[-1].weight.grad.abs().sum()) > 0
    # The chunk term averages the cross-entropy over every (tick, offset) with a target inside the selected window:
    # recomputed by hand from the logits.
    out = model.forward_policy(data["rgb"], data["proprio"], data["actions"]); logits = out["policy_logits"]; mask = data["policy_loss_mask"].clone(); mask[:, -2:] = False
    term, _, _ = policy_loss(model, out, {"actions": data["actions"]}, mask)
    targets = model.policy.targets(data["actions"]); rows = []
    for b in range(2):
        for t in range(6):
            for j in range(3):
                if t + j < 6 and mask[b, t + j]:
                    ce = torch.nn.functional.cross_entropy(logits[b, t, j].float(), targets[b, t + j], reduction="none").mean()
                    rows.append(ce)
    torch.testing.assert_close(term, torch.stack(rows).mean())
    # A chunk longer than the window only uses the offsets that have a target.
    long = AistheionModel(ModelConfig(**BASE, policy_head="discretized", policy_bins=11, policy_chunk=9))
    total_long, metrics_long = loss_terms(long, data, prediction_weight=0., policy_weight=1.)
    assert float(metrics_long["bc"]) > 0
    total_long.backward()


def _normalization():
    return {"proprio": {"mean": [0., 0.], "std": [1., 1.]}, "actions": {"mean": [0., 0.], "std": [1., 1.]}}


def test_streaming_executions():
    torch.manual_seed(5)
    model = AistheionModel(ModelConfig(**BASE, policy_head="discretized", policy_bins=11, policy_chunk=3, policy_ensemble_decay=0.5)).eval()
    with pytest.raises(ValueError):
        StreamingPOPolicy(AistheionModel(ModelConfig(**BASE, policy_head="discretized", policy_bins=11)).eval(), normalization=_normalization(), execution="ensemble")
    first = StreamingPOPolicy(model, normalization=_normalization(), execution="first"); ens = StreamingPOPolicy(model, normalization=_normalization(), execution="ensemble")
    rng = np.random.default_rng(0); frames = [(rng.random((3, 24, 16)) * 255).astype(np.uint8) for _ in range(4)]
    prev_first = prev_ens = np.zeros(2, dtype=np.float32); chunks = []
    for t in range(4):
        prop = np.array([0.1 * t, -0.1 * t], dtype=np.float32)
        a = first.observe(frames[t], prop, prev_first, step_id=t)
        # Recompute the stored chunk of the ensemble executor from the model directly (same history).
        e = ens.observe(frames[t], prop, prev_ens, step_id=t)
        chunks.append(ens.chunks[-1][1])
        if t == 0:
            np.testing.assert_allclose(a, e, atol=1e-6)
        rows = [chunks[s][t - s] for s in range(max(0, t - 2), t + 1)]
        w = np.exp(-0.5 * np.arange(len(rows))); w = w / w.sum()
        expected = np.clip((np.stack(rows) * w[:, None]).sum(axis=0), -1, 1)
        np.testing.assert_allclose(e, expected, atol=1e-5)
        prev_first, prev_ens = a, e
    assert len(ens.chunks) == 3
    ens.clear_memory(); assert ens.chunks == [] and ens.memory_clears == 1
