"""Counterfactual-action contrast on the latent prediction: geometry, term, invariances, gradient reach, diagnostics."""
import importlib.util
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
from aistheion.models.objectives import (ACTION_CONTRAST_ROTATIONS, ObjectiveConfig, action_contrast_term,  # noqa: E402
                                                contrast_nats, counterfactual_actions, rotate_offsets, sphere_projection)
from aistheion.models.core import unique_parameters  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="attention", latent_dim=4, latent_hidden_dim=8)
SIGREG = dict(sigreg_weight=0., sigreg_knots=5, sigreg_projections=8)


def batch(seed=0, b=2, t=5, offset=0.3):
    g = torch.Generator().manual_seed(seed)
    proprio = (torch.rand(b, t + 1, 2, generator=g) - 0.5)
    actions = (proprio[:, :-1] + offset * torch.randn(b, t, 2, generator=g)).clamp(-1, 1)
    return {"rgb": torch.rand(b, t + 1, 3, 16, 16, generator=g), "proprio": proprio, "actions": actions}


def test_validation():
    ObjectiveConfig(name="latent_sigreg", action_contrast_weight=1.)
    assert ObjectiveConfig(name="latent_sigreg").action_contrast_weight == 0. and ObjectiveConfig(name="latent_sigreg").action_contrast_delta == 0.02
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", action_contrast_weight=-1.)
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", action_contrast_delta=-0.1)
    with pytest.raises(ValueError):
        ObjectiveConfig(name="pixel", action_contrast_weight=1.)
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", action_contrast_weight=1., action_conditioning=False)
    assert ObjectiveConfig(name="latent_sigreg").action_contrast_normalize is False
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", action_contrast_normalize=1)


def test_rotation_geometry_and_clipping():
    u = torch.tensor([[1.0, 0.0], [0.0, 2.0], [0.3, -0.4]])
    torch.testing.assert_close(rotate_offsets(u, 90), torch.tensor([[0.0, 1.0], [-2.0, 0.0], [0.4, 0.3]]))
    torch.testing.assert_close(rotate_offsets(rotate_offsets(u, 90), 90), rotate_offsets(u, 180))
    torch.testing.assert_close(rotate_offsets(rotate_offsets(u, 90), 270), u)
    with pytest.raises(ValueError):
        rotate_offsets(u, 45)
    proprio = torch.tensor([[[0.9, 0.0], [0.9, 0.0]]])  # [1, 2, 2]; the last frame is never an action frame
    actions = torch.tensor([[[0.95, 0.0]]])  # offset +0.05 in x from the agent
    rotated = counterfactual_actions(actions, proprio, 180)
    torch.testing.assert_close(rotated, torch.tensor([[[0.85, 0.0]]]))
    big = counterfactual_actions(torch.tensor([[[1.0, 0.0]]]), torch.tensor([[[0.5, 0.0], [0.5, 0.0]]]), 90)
    torch.testing.assert_close(big, torch.tensor([[[0.5, 0.5]]]))
    assert counterfactual_actions(torch.tensor([[[-0.2, 0.0]]]), torch.tensor([[[0.95, 0.0], [0.95, 0.0]]]), 180).max() <= 1.0


def test_contrast_nats_is_shift_invariant_and_stable():
    d_pos = torch.tensor([1.0, 2.0, 0.5])
    d_neg = torch.tensor([[1.5, 2.0, 0.7], [3.0, 2.5, 0.5], [1.0, 4.0, 0.9]])
    tau = torch.tensor(0.7)
    base = contrast_nats(d_pos, d_neg, tau)
    shifted = contrast_nats(d_pos + 5.0, d_neg + 5.0, tau)
    torch.testing.assert_close(base, shifted)
    expected = torch.log(1 + torch.exp(-(d_neg - d_pos) / tau).sum(0))
    torch.testing.assert_close(base, expected)
    huge = contrast_nats(torch.tensor([1e4]), torch.tensor([[1.0], [2.0], [3.0]]), torch.tensor(1e-2))
    assert torch.isfinite(huge).all()
    assert contrast_nats(torch.tensor([0.0]), torch.tensor([[50.0], [50.0], [50.0]]), torch.tensor(1.0)).item() < 1e-6


def test_term_matches_direct_recomputation_and_zero_weight_is_inert():
    torch.manual_seed(1)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).train()
    data = batch(seed=2)
    objective = ObjectiveConfig(name="latent_sigreg", **SIGREG, action_contrast_weight=1.5, action_contrast_delta=0.02)
    total, metrics = loss_terms(model, data, 1., 0., objective)
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
        target = out["target_latent"].float(); d_pos = (out["next_latent"].float() - target).square().mean(-1)
        offsets = (data["actions"] - data["proprio"][:, :-1]).norm(dim=-1).unfold(1, 2, 1).mean(-1)
        active = offsets >= 0.02
        tau = d_pos[active].mean()
        d_neg = torch.stack([(model.latent_predictor(model.rollout_belief(out["belief"], counterfactual_actions(data["actions"], data["proprio"], deg), 2)).float() - target).square().mean(-1)
                             for deg in ACTION_CONTRAST_ROTATIONS])
        expected = tau * torch.log(1 + torch.exp(-(d_neg[:, active] - d_pos[active]) / tau).sum(0)).mean()
    torch.testing.assert_close(metrics["action_contrast"], expected)
    torch.testing.assert_close(metrics["action_contrast_temperature"], tau)
    torch.testing.assert_close(metrics["action_contrast_active_fraction"], active.float().mean())
    torch.testing.assert_close(total, metrics["latent_prediction"] + 1.5 * metrics["action_contrast"])
    assert metrics["action_contrast_ratio_min"] <= min(metrics[f"action_contrast_ratio_{d}"] for d in ACTION_CONTRAST_ROTATIONS) + 1e-6
    torch.manual_seed(4)
    a_model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2))
    torch.manual_seed(4)
    b_model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2))
    a, ma = loss_terms(a_model, data, 1., 0., ObjectiveConfig(name="latent_sigreg", **SIGREG))
    b, mb = loss_terms(b_model, data, 1., 0., ObjectiveConfig(name="latent_sigreg", **SIGREG, action_contrast_weight=0.))
    assert torch.equal(a, b) and "action_contrast" not in mb and unique_parameters(a_model) == unique_parameters(b_model)


def test_the_shared_prediction_receives_no_gradient_from_the_contrast():
    # The executed prediction is held fixed and each negative is that fixed prediction plus the
    # counterfactual response, so a component shared by every imagined latent (here the
    # predictor's output bias, an exact common shift) has zero gradient from the term.
    torch.manual_seed(21)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).train()
    data = batch(seed=22)
    _, metrics = loss_terms(model, data, 1., 0., ObjectiveConfig(name="latent_sigreg", **SIGREG, action_contrast_weight=1.))
    assert metrics["action_contrast_ratio_min"] > 0
    model.zero_grad(set_to_none=True)
    metrics["action_contrast"].backward()
    output_bias = [p for n, p in model.named_parameters() if n.startswith("latent_predictor.") and n.endswith("bias")][-1]
    reach = max(p.grad.abs().max().item() for n, p in model.named_parameters() if p.grad is not None and n.startswith("transition."))
    assert reach > 0  # positive control: the responses do learn
    assert output_bias.grad is None or output_bias.grad.abs().max().item() <= 1e-6 * max(reach, 1.0)  # exact cancellation up to rounding
    # The same holds under bf16 autocast, the pilots' training precision: the term recomputes its rollouts in fp32.
    model.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, metrics = loss_terms(model, data, 1., 0., ObjectiveConfig(name="latent_sigreg", **SIGREG, action_contrast_weight=1.))
    metrics["action_contrast"].backward()
    reach = max(p.grad.abs().max().item() for n, p in model.named_parameters() if p.grad is not None and n.startswith("transition."))
    assert reach > 0 and output_bias.grad.abs().max().item() <= 1e-6 * max(reach, 1.0)


def test_gradient_reach_and_distance_shift_invariance():
    torch.manual_seed(5)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2, embedding_proprio_head=True, block_head=True)).train()
    data = batch(seed=6)
    objective = ObjectiveConfig(name="latent_sigreg", **SIGREG, action_contrast_weight=1.)
    _, metrics = loss_terms(model, data, 1., 0., objective)
    model.zero_grad(set_to_none=True)
    metrics["action_contrast"].backward()
    grads = {name: (p.grad.abs().sum().item() if p.grad is not None else 0.) for name, p in model.named_parameters()}
    assert grads["transition.0.weight"] > 0 and grads["vision.patch.weight"] > 0
    assert any(v > 0 for n, v in grads.items() if n.startswith("latent_predictor.")) and any(v > 0 for n, v in grads.items() if n.startswith("backbone."))
    assert all(v == 0 for n, v in grads.items() if n.startswith(("latent_projector.", "embedding_proprio_head", "block_head", "embedding_block_head", "proprio_head", "pixel_head", "policy")))
    # The per-anchor loss depends on distance differences only (a common shift of the distances leaves it unchanged).
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
    every = torch.ones(out["next_latent"].shape[:2], dtype=torch.bool)
    term, _ = action_contrast_term(model, out, data["proprio"], data["actions"], every, delta=0.0)
    d_pos = (out["next_latent"].float() - out["target_latent"].float()).square().mean(-1)
    d_neg = torch.stack([(model.latent_predictor(model.rollout_belief(out["belief"], counterfactual_actions(data["actions"], data["proprio"], deg), 2)).float() - out["target_latent"].float()).square().mean(-1) for deg in ACTION_CONTRAST_ROTATIONS])
    tau = d_pos.mean()
    torch.testing.assert_close(contrast_nats(d_pos.flatten(), d_neg.flatten(1), tau), contrast_nats(d_pos.flatten() + 3.0, d_neg.flatten(1) + 3.0, tau))
    assert torch.isfinite(term)


def test_frame_guard_rejects_mixed_normalization():
    torch.manual_seed(23)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).eval()
    data = batch(seed=24)
    data["proprio"] = data["proprio"] * 3.0  # z-scored-looking proprioception outside the shared [-1, 1] frame
    with pytest.raises(ValueError, match="shared"):
        loss_terms(model, data, 1., 0., ObjectiveConfig(name="latent_sigreg", **SIGREG, action_contrast_weight=1.))


def test_inactive_batch_gives_zero_term_without_raising():
    torch.manual_seed(7)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).eval()
    data = batch(seed=8, offset=0.0)  # actions equal the agent position: no command offset anywhere
    objective = ObjectiveConfig(name="latent_sigreg", **SIGREG, action_contrast_weight=1.)
    total, metrics = loss_terms(model, data, 1., 0., objective)
    assert metrics["action_contrast_active_fraction"] == 0 and metrics["action_contrast"] == 0
    torch.testing.assert_close(total, metrics["latent_prediction"])
    assert metrics["action_contrast"].requires_grad  # graph-connected, so the gradient report can backpropagate it
    model.train()
    _, metrics = loss_terms(model, data, 1., 0., objective)
    metrics["action_contrast"].backward()


def test_diagnostic_reports_rotation_interventions_and_the_contrast_gradient():
    torch.manual_seed(9)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).eval()
    data = batch(seed=10, b=3, t=5)
    diagnostics = diagnose.Diagnostics(model, (1, 2))
    diagnostics.add_batch(data, torch.randperm(15, generator=torch.Generator().manual_seed(0)))
    report = diagnostics.report()
    for degrees in ACTION_CONTRAST_ROTATIONS:
        name = f"candidate_rotate_{degrees}"
        assert name in report["interventions"] and math.isfinite(report["interventions"][name]["prediction_over_factual_prediction"])
        assert name in report["proprio_prediction"]["interventions"]
    objective = {"name": "latent_sigreg", "sigreg_weight": .09, "sigreg_knots": 5, "sigreg_projections": 8, "action_conditioning": True,
                 "variance_weight": 0., "proprio_weight": 0., "pixel_weight": 0., "reconstruction_weight": 0., "embedding_proprio_weight": 0.,
                 "action_contrast_weight": 1., "action_contrast_delta": 0.02}
    with torch.enable_grad():
        measured = diagnose.gradient_norms(model, data, objective, 1., torch.randn(4, 8))
    norms = measured["gradient_norms"]
    assert "action_contrast" in norms and norms["action_contrast"]["transition"]["l2"] > 0 and norms["action_contrast"]["latent_predictor"]["l2"] > 0
    assert norms["action_contrast"]["latent_projector"]["l2"] == 0
    assert measured["objective_weights"]["action_contrast_weight"] == 1. and measured["objective_weights"]["action_contrast_delta"] == 0.02
    assert sum(measured["parameter_counts"].values()) == unique_parameters(model)


def _scale_output_layer(model, factor):
    last = [m for m in model.latent_predictor.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.mul_(factor); last.bias.mul_(factor)
    return last


def test_sphere_projection_geometry():
    x = torch.randn(3, 5, 6) * torch.tensor([0.1, 1.0, 100.0]).view(3, 1, 1)
    p = sphere_projection(x)
    torch.testing.assert_close(p.norm(dim=-1), torch.full((3, 5), math.sqrt(6.0)))
    torch.testing.assert_close(sphere_projection(p), p)  # idempotent
    torch.testing.assert_close(sphere_projection(3.0 * x), p)  # scale-free
    assert torch.isfinite(sphere_projection(torch.zeros(2, 6))).all()
    # On the sphere the projection is the identity and the projected distance is the raw one.
    on_sphere = sphere_projection(torch.randn(4, 6))
    other = sphere_projection(torch.randn(4, 6))
    torch.testing.assert_close(sphere_projection(on_sphere), on_sphere)
    torch.testing.assert_close((sphere_projection(on_sphere) - sphere_projection(other)).square().mean(-1), (on_sphere - other).square().mean(-1))
    # Off the sphere the raw distance carries the radial part: d_raw = (|f| - |y|)^2 / D + (|f| |y| / D) d_proj.
    f, y = 0.8 * on_sphere, other
    d_proj = (sphere_projection(f) - sphere_projection(y)).square().mean(-1)
    d_raw = (f - y).square().mean(-1)
    torch.testing.assert_close(d_raw, (f.norm(dim=-1) - y.norm(dim=-1)).square() / 6 + f.norm(dim=-1) * y.norm(dim=-1) / 6 * d_proj)


def test_sphere_projected_term_matches_its_direct_recomputation():
    torch.manual_seed(31)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).eval()
    data = batch(seed=32)
    objective = ObjectiveConfig(name="latent_sigreg", **SIGREG, action_contrast_weight=1., action_contrast_delta=0.0, action_contrast_normalize=True)
    _, metrics = loss_terms(model, data, 1., 0., objective)
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
        radius = math.sqrt(out["next_latent"].shape[-1])
        target = out["target_latent"] * radius / out["target_latent"].norm(dim=-1, keepdim=True)
        positive = out["next_latent"] * radius / out["next_latent"].norm(dim=-1, keepdim=True)
        d_positive = (positive - target).square().mean(-1)
        d_negative = []
        for degrees in ACTION_CONTRAST_ROTATIONS:
            rotated = diagnose.forward_stages(model, data["rgb"], data["proprio"], data["actions"], candidate=counterfactual_actions(data["actions"], data["proprio"], degrees))["next_latent"]
            rotated = rotated * radius / rotated.norm(dim=-1, keepdim=True)
            d_negative.append((rotated - target).square().mean(-1))
        d_negative = torch.stack(d_negative)
        tau = d_positive.mean()
        expected = tau * contrast_nats(d_positive.reshape(-1), d_negative.reshape(3, -1), tau).mean()
    torch.testing.assert_close(metrics["action_contrast"], expected, rtol=1e-4, atol=1e-6)
    assert (d_negative <= 4.0 + 1e-6).all() and (d_positive <= 4.0 + 1e-6).all()  # bounded distances on the sphere


def test_sphere_projected_term_is_invariant_to_the_output_scale_and_bounded():
    # The value and the ratios do not change when the latent output is rescaled (every point inside the
    # distances is projected), and the distances stay at most 4 however large the output grows; the
    # gradient along the response scale is finite but not zero (the excursion is bounded by the sphere).
    torch.manual_seed(33)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).train()
    data = batch(seed=34)
    objective = ObjectiveConfig(name="latent_sigreg", **SIGREG, action_contrast_weight=1., action_contrast_delta=0.0, action_contrast_normalize=True)
    _, metrics = loss_terms(model, data, 1., 0., objective)
    base = metrics["action_contrast"].detach().clone()
    model.zero_grad(set_to_none=True)
    metrics["action_contrast"].backward()
    reach = max(p.grad.abs().max().item() for n, p in model.named_parameters() if p.grad is not None and n.startswith("transition."))
    assert reach > 0 and math.isfinite(reach)
    _scale_output_layer(model, 1000.0)
    _, huge = loss_terms(model, data, 1., 0., objective)
    assert math.isfinite(huge["action_contrast"].item()) and huge["action_contrast_temperature"].item() <= 4.0
    _scale_output_layer(model, 7.0 / 1000.0)
    _, scaled = loss_terms(model, data, 1., 0., objective)
    torch.testing.assert_close(scaled["action_contrast"], base, rtol=1e-4, atol=1e-6)  # the value is scale-free
    for degrees in ACTION_CONTRAST_ROTATIONS:
        torch.testing.assert_close(scaled[f"action_contrast_ratio_{degrees}"], metrics[f"action_contrast_ratio_{degrees}"].detach(), rtol=1e-4, atol=1e-6)
    # The raw form is not: its distances grow with the square of the scale.
    raw = ObjectiveConfig(name="latent_sigreg", **SIGREG, action_contrast_weight=1., action_contrast_delta=0.0)
    _, r1 = loss_terms(model, data, 1., 0., raw)
    _scale_output_layer(model, 1.0 / 7.0)
    _, r0 = loss_terms(model, data, 1., 0., raw)
    assert r1["action_contrast_temperature"] > 10 * r0["action_contrast_temperature"]


def test_sphere_projected_term_keeps_the_shared_component_cancellation_exact():
    # The response stays the raw difference of the two rollouts and the projection is applied to the
    # fixed prediction plus that response, so the predictor's output bias cancels exactly, as before.
    for seed in (35, 41):
        torch.manual_seed(seed)
        model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).train()
        data = batch(seed=seed + 1)
        objective = ObjectiveConfig(name="latent_sigreg", **SIGREG, action_contrast_weight=1., action_contrast_delta=0.0, action_contrast_normalize=True)
        _, metrics = loss_terms(model, data, 1., 0., objective)
        model.zero_grad(set_to_none=True)
        metrics["action_contrast"].backward()
        output_bias = [p for n, p in model.named_parameters() if n.startswith("latent_predictor.") and n.endswith("bias")][-1]
        reach = max(p.grad.abs().max().item() for n, p in model.named_parameters() if p.grad is not None and n.startswith("transition."))
        assert reach > 0
        assert output_bias.grad is None or output_bias.grad.abs().max().item() <= 1e-6 * max(reach, 1.0)
        model.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, metrics = loss_terms(model, data, 1., 0., objective)
        assert metrics["action_contrast"].dtype is torch.float32
        metrics["action_contrast"].backward()
        reach = max(p.grad.abs().max().item() for n, p in model.named_parameters() if p.grad is not None and n.startswith("transition."))
        assert reach > 0 and (output_bias.grad is None or output_bias.grad.abs().max().item() <= 1e-6 * max(reach, 1.0))


def test_diagnostic_passes_the_projection_setting(tmp_path):
    torch.manual_seed(37)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).eval()
    data = batch(seed=38)
    objective = {"name": "latent_sigreg", "sigreg_weight": .09, "sigreg_knots": 5, "sigreg_projections": 8, "action_conditioning": True,
                 "variance_weight": 0., "proprio_weight": 0., "pixel_weight": 0., "reconstruction_weight": 0., "embedding_proprio_weight": 0.,
                 "action_contrast_weight": 25.0, "action_contrast_delta": 0.02, "action_contrast_normalize": True}
    directions = torch.randn(4, 8)
    with torch.enable_grad():
        report = diagnose.gradient_norms(model, data, objective, 1.0, directions)
        raw = diagnose.gradient_norms(model, data, {**objective, "action_contrast_normalize": False}, 1.0, directions)
    assert report["objective_weights"]["action_contrast_normalize"] is True and report["objective_weights"]["action_contrast_weight"] == 25.0
    assert raw["objective_weights"]["action_contrast_normalize"] is False
    assert math.isfinite(report["term_values"]["action_contrast"]) and report["gradient_norms"]["action_contrast"]["latent_projector"]["l2"] == 0.0
    # Value-bearing: the reported term equals the projected term recomputed directly, and differs from the raw form's.
    stages = diagnose.forward_stages(model, data["rgb"], data["proprio"], data["actions"])
    every = torch.ones(stages["next_latent"].shape[:2], dtype=torch.bool)
    with torch.enable_grad():
        expected, _ = action_contrast_term(model, stages, data["proprio"], data["actions"], every, delta=0.02, normalize=True)
    assert report["term_values"]["action_contrast"] == pytest.approx(expected.item(), rel=1e-5)
    assert report["term_values"]["action_contrast"] != pytest.approx(raw["term_values"]["action_contrast"], rel=1e-3)
