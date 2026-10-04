"""Factored latent: partition validation, masked embedding heads (row spaces inside their partitions, masked entries
exactly zero after optimizer steps, after a dtype/device move and after a deep copy), the partition-weighted prediction
loss and its per-partition metrics, the Hydra list override, the diagnostic's partition-aware gradient section, the
partition-weighted planner distance, and the unchanged parameter count."""
import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aistheion.models import ModelConfig, AistheionModel, loss_terms  # noqa: E402
from aistheion.models.objectives import ObjectiveConfig, decode_with_frozen_head, displacement_weights, image_centroid_targets, partition_sigreg_term, partitioned_prediction_loss  # noqa: E402
from aistheion.models.predictive import sigreg  # noqa: E402
from aistheion.models.core import MaskedLinear, unique_parameters  # noqa: E402
from aistheion.control.latent_mpc import LatentMPCConfig, imagine_latent, latent_weight_vector, partition_latent_weights, plan_latent  # noqa: E402
from aistheion.control.cost_diagnostics import relative_cem_plan  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="attention", latent_dim=12, latent_hidden_dim=8, embedding_proprio_head=True, block_head=True)
SIGREG = dict(sigreg_weight=0., sigreg_knots=5, sigreg_projections=8)


def batch(seed=0, b=2, t=5):
    g = torch.Generator().manual_seed(seed)
    proprio = (torch.rand(b, t + 1, 2, generator=g) - 0.5)
    actions = (proprio[:, :-1] + 0.3 * torch.randn(b, t, 2, generator=g)).clamp(-1, 1)
    rgb = torch.rand(b, t + 1, 3, 16, 16, generator=g)
    rgb[:, :, :, 4:8, 4:8] = torch.tensor([119, 136, 153.]).view(1, 1, 3, 1, 1) / 255  # a block-coloured patch so the centroid target is valid
    return {"rgb": rgb, "proprio": proprio, "actions": actions}


def test_partition_validation():
    ModelConfig(**BASE, latent_partition=(4, 4, 4))
    assert ModelConfig(**BASE, latent_partition=[4, 4, 4]).latent_partition == (4, 4, 4)
    with pytest.raises(ValueError):
        ModelConfig(**BASE, latent_partition=(4, 4, 5))
    with pytest.raises(ValueError):
        ModelConfig(**BASE, latent_partition=(6, 6))
    with pytest.raises(ValueError):
        ModelConfig(**BASE, latent_partition=(4, 0, 8))
    with pytest.raises(ValueError):
        ModelConfig(**{**BASE, "block_head": False}, latent_partition=(4, 4, 4))
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", latent_partition_weighting="mean")
    assert ObjectiveConfig(name="latent_sigreg").latent_partition_weighting == "none"


def test_masked_heads_read_only_their_partition_and_keep_the_parameter_count():
    torch.manual_seed(5)
    plain = AistheionModel(ModelConfig(**BASE))
    torch.manual_seed(5)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4)))
    assert unique_parameters(model) == unique_parameters(plain)
    w_agent, w_block = model.embedding_proprio_head.weight, model.embedding_block_head.weight
    assert torch.equal(w_agent[:, 4:], torch.zeros_like(w_agent[:, 4:])) and torch.equal(w_block[:, :4], torch.zeros_like(w_block[:, :4])) and torch.equal(w_block[:, 8:], torch.zeros_like(w_block[:, 8:]))
    assert model.latent_partition_slices() == (slice(0, 4), slice(4, 8), slice(8, 12))
    z = torch.randn(3, 12)
    perturbed = z.clone(); perturbed[:, 4:] += torch.randn(3, 8)
    torch.testing.assert_close(model.embedding_proprio_head(z), model.embedding_proprio_head(perturbed))  # blind to the block and rest partitions
    perturbed = z.clone(); perturbed[:, :4] += 1.0; perturbed[:, 8:] += 1.0
    torch.testing.assert_close(model.embedding_block_head(z), model.embedding_block_head(perturbed))
    # After optimizer steps on the full objective the masked entries are still exactly zero.
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    objective = ObjectiveConfig(name="latent_sigreg", **SIGREG, proprio_weight=1., embedding_proprio_weight=1., block_weight=1., embedding_block_weight=1., latent_partition_weighting="equal")
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        total, _ = loss_terms(model, batch(seed=step), 1., 0., objective)
        total.backward(); optimizer.step()
    assert torch.equal(w_agent[:, 4:], torch.zeros_like(w_agent[:, 4:])) and torch.equal(w_block[:, :4], torch.zeros_like(w_block[:, :4])) and torch.equal(w_block[:, 8:], torch.zeros_like(w_block[:, 8:]))
    assert w_agent[:, :4].abs().sum() > 0 and w_block[:, 4:8].abs().sum() > 0


def test_partition_weighted_prediction_loss():
    torch.manual_seed(7)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(2, 4, 6))).eval()
    data = batch(seed=8)
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
    mask = torch.ones(out["next_latent"].shape[:2], dtype=torch.bool)
    plain = partitioned_prediction_loss(model, out["next_latent"], out["target_latent"], mask, "none")
    torch.testing.assert_close(plain, (out["next_latent"] - out["target_latent"]).square().mean())
    equal = partitioned_prediction_loss(model, out["next_latent"], out["target_latent"], mask, "equal")
    parts = [(out["next_latent"][..., s] - out["target_latent"][..., s]).square().mean() for s in (slice(0, 2), slice(2, 6), slice(6, 12))]
    torch.testing.assert_close(equal, torch.stack(parts).mean())
    # The plain loss is the width-weighted mean of the same partition errors.
    torch.testing.assert_close(plain, (2 * parts[0] + 4 * parts[1] + 6 * parts[2]) / 12)
    # 'equal' without a partition is a configuration error; the objective plumbing reaches the term.
    unpartitioned = AistheionModel(ModelConfig(**BASE)).eval()
    with pytest.raises(ValueError):
        partitioned_prediction_loss(unpartitioned, out["next_latent"], out["target_latent"], mask, "equal")
    _, metrics = loss_terms(model, data, 1., 0., ObjectiveConfig(name="latent_sigreg", **SIGREG, latent_partition_weighting="equal"))
    assert torch.isfinite(metrics["latent_prediction"])


def test_checkpoint_contract_carries_the_partition():
    config = ModelConfig(**BASE, latent_partition=(4, 4, 4))
    from dataclasses import asdict
    restored = ModelConfig(**{**asdict(config), "latent_partition": list(asdict(config)["latent_partition"])})
    assert restored.latent_partition == (4, 4, 4)


def test_diagnostic_reports_the_partitions():
    import importlib.util
    spec = importlib.util.spec_from_file_location("diagnose_latent_information", ROOT / "scripts" / "diagnose_latent_information.py")
    diagnose = importlib.util.module_from_spec(spec); spec.loader.exec_module(diagnose)
    torch.manual_seed(9)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4), prediction_horizon=2)).eval()
    data = batch(seed=10, b=3, t=5)
    diagnostics = diagnose.Diagnostics(model, (1, 2))
    diagnostics.add_batch(data, torch.randperm(15, generator=torch.Generator().manual_seed(0)))
    report = diagnostics.report()
    parts = report["partitions"]
    assert list(parts) == ["agent", "block", "rest"] and [parts[k]["width"] for k in parts] == [4, 4, 4]
    for k in parts:
        assert parts[k]["prediction_over_persistence"] > 0 and "candidate_zero" in parts[k]["interventions"] and "candidate_shuffle" in parts[k]["interventions"]
    # The whole-latent factual error is the width-weighted mean of the partition errors.
    whole = report["factual"]["mse"]["prediction"]
    assert abs(sum(parts[k]["mse"]["prediction"] * parts[k]["width"] for k in parts) / 12 - whole) <= 1e-9 * max(whole, 1e-12) + 1e-12
    plain = diagnose.Diagnostics(AistheionModel(ModelConfig(**BASE, prediction_horizon=2)).eval(), (1, 2))
    plain.add_batch(data, torch.randperm(15, generator=torch.Generator().manual_seed(0)))
    assert plain.report()["partitions"] is None


def _masked_entries_zero(model, partition=(4, 4, 4)):
    a, b = partition[0], partition[0] + partition[1]
    w_agent, w_block = model.embedding_proprio_head.weight, model.embedding_block_head.weight
    return (torch.equal(w_agent[:, a:], torch.zeros_like(w_agent[:, a:])) and torch.equal(w_block[:, :a], torch.zeros_like(w_block[:, :a]))
            and torch.equal(w_block[:, b:], torch.zeros_like(w_block[:, b:])))


def _train_steps(model, steps=3, weighting="equal"):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    objective = ObjectiveConfig(name="latent_sigreg", **SIGREG, proprio_weight=1., embedding_proprio_weight=1., block_weight=1., embedding_block_weight=1., latent_partition_weighting=weighting)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        data = batch(seed=step)
        data = {k: v.to(model.embedding_proprio_head.weight.dtype) for k, v in data.items()}
        total, metrics = loss_terms(model, data, 1., 0., objective)
        total.backward(); optimizer.step()
    return metrics


def test_masked_heads_survive_a_dtype_move_and_a_deep_copy():
    torch.manual_seed(5)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4)))
    # The mask travels with the module: after a dtype move (the CPU stand-in for the accelerator move) the
    # masked gradient is still exactly zero and the entries stay zero through optimizer steps.
    moved = model.to(torch.float64)
    assert moved.embedding_proprio_head.mask.dtype == torch.float64
    _train_steps(moved)
    assert _masked_entries_zero(moved)
    grad = moved.embedding_proprio_head.weight.grad
    assert grad is not None and torch.equal(grad[:, 4:], torch.zeros_like(grad[:, 4:])) and grad[:, :4].abs().sum() > 0
    # A deep copy keeps the mask (no parameter hooks to lose).
    torch.manual_seed(5)
    copied = copy.deepcopy(AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4))))
    assert isinstance(copied.embedding_proprio_head, MaskedLinear)
    _train_steps(copied)
    assert _masked_entries_zero(copied)
    grad = copied.embedding_block_head.weight.grad
    assert torch.equal(grad[:, :4], torch.zeros_like(grad[:, :4])) and torch.equal(grad[:, 8:], torch.zeros_like(grad[:, 8:]))


def test_masked_linear_draws_the_same_initialization_as_linear_and_round_trips():
    torch.manual_seed(3)
    plain = torch.nn.Linear(12, 2)
    torch.manual_seed(3)
    masked = MaskedLinear(12, 2, torch.tensor([1.] * 4 + [0.] * 8))
    torch.testing.assert_close(masked.weight[:, :4], plain.weight[:, :4]); torch.testing.assert_close(masked.bias, plain.bias)
    assert torch.equal(masked.weight[:, 4:], torch.zeros(2, 8))
    with pytest.raises(ValueError):
        MaskedLinear(12, 2, torch.zeros(12))
    with pytest.raises(ValueError):
        MaskedLinear(12, 2, torch.ones(11))
    # State-dict round trip carries the mask and a plain model rejects the extra key.
    torch.manual_seed(5)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4)))
    state = model.state_dict()
    assert "embedding_proprio_head.mask" in state and "embedding_block_head.mask" in state
    torch.manual_seed(5)
    restored = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4)))
    restored.load_state_dict(state, strict=True)
    with pytest.raises(RuntimeError):
        AistheionModel(ModelConfig(**BASE)).load_state_dict(state, strict=True)


def test_hydra_list_override_reaches_the_configuration():
    from omegaconf import OmegaConf
    base = OmegaConf.create({"model": {**BASE, "latent_partition": None}})
    merged = OmegaConf.merge(base, OmegaConf.from_dotlist(["model.latent_partition=[4,4,4]"]))
    config = ModelConfig(**OmegaConf.to_container(merged, resolve=True)["model"])
    assert config.latent_partition == (4, 4, 4) and all(type(w) is int for w in config.latent_partition)


def test_trajectory_metrics_name_the_partition_errors():
    torch.manual_seed(7)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(2, 4, 6)))
    metrics = _train_steps(model, steps=1)
    parts = [float(metrics[f"latent_prediction_{k}"]) for k in ("agent", "block", "rest")]
    assert all(p >= 0 for p in parts)
    whole = float(metrics["latent_prediction"].detach())
    assert abs(whole - sum(parts) / 3) <= 1e-5 * max(1., whole)
    plain = _train_steps(AistheionModel(ModelConfig(**BASE)), steps=1, weighting="none")
    assert "latent_prediction_agent" not in plain


def test_diagnostic_gradient_section_uses_the_partition_weighting():
    import importlib.util
    spec = importlib.util.spec_from_file_location("diagnose_latent_information", ROOT / "scripts" / "diagnose_latent_information.py")
    diagnose = importlib.util.module_from_spec(spec); spec.loader.exec_module(diagnose)
    torch.manual_seed(9)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4), prediction_horizon=2))
    data = batch(seed=10, b=3, t=5)
    objective = {"sigreg_weight": 0.1, "sigreg_knots": 5, "sigreg_projections": 8, "embedding_proprio_weight": 1., "block_weight": 1., "embedding_block_weight": 1.}
    directions = torch.randn(12, 8)
    equal = diagnose.gradient_norms(model, data, {**objective, "latent_partition_weighting": "equal"}, 1., directions)
    plain = diagnose.gradient_norms(model, data, objective, 1., directions)
    for report, weighting in ((equal, "equal"), (plain, "none")):
        assert report["objective_weights"]["latent_partition_weighting"] == weighting
        for k in ("prediction_agent", "prediction_block", "prediction_rest"):
            assert report["gradient_norms"][k]["total_l2"] >= 0
    # The three partition terms sum to the prediction term (checked on their values through a separate forward).
    stages = diagnose.forward_stages(model, data["rgb"], data["proprio"], data["actions"])
    every = torch.ones(stages["next_latent"].shape[:2], dtype=torch.bool)
    total = partitioned_prediction_loss(model, stages["next_latent"], stages["target_latent"], every, "equal")
    parts = [((stages["next_latent"][..., s] - stages["target_latent"][..., s]).square().mean()) / 3 for s in model.latent_partition_slices()]
    torch.testing.assert_close(total, torch.stack(parts).sum())
    assert equal["gradient_norms"]["prediction"]["total_l2"] != plain["gradient_norms"]["prediction"]["total_l2"]
    # Per-partition target moments are reported.
    diagnostics = diagnose.Diagnostics(model.eval(), (1, 2))
    diagnostics.add_batch(data, torch.randperm(15, generator=torch.Generator().manual_seed(0)))
    parts = diagnostics.report()["partitions"]
    for k in parts:
        assert 0 < parts[k]["target_coordinates"]["covariance_effective_rank"] <= 4 + 1e-6


def test_partition_weighted_planner_distance_and_uniform_identity():
    torch.manual_seed(11)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(2, 4, 6), prediction_horizon=1)).eval()
    weights = partition_latent_weights(model)
    assert len(weights) == 12 and abs(sum(weights) - 1) < 1e-9 and weights[0] == 1 / 6 and weights[2] == 1 / 12 and weights[6] == 1 / 18
    with pytest.raises(ValueError):
        partition_latent_weights(AistheionModel(ModelConfig(**BASE)))
    with pytest.raises(ValueError):
        latent_weight_vector((1.,) * 11, 12, "cpu")
    with pytest.raises(ValueError):
        latent_weight_vector((-1.,) + (1.,) * 11, 12, "cpu")
    belief = torch.randn(1, 8); goal = torch.randn(1, 12)
    base = LatentMPCConfig(horizon=2, candidates=16, elites=4, iterations=2, seed=3)
    uniform = LatentMPCConfig(horizon=2, candidates=16, elites=4, iterations=2, seed=3, latent_weights=(1.,) * 12)
    weighted = LatentMPCConfig(horizon=2, candidates=16, elites=4, iterations=2, seed=3, latent_weights=weights)
    plan_base, plan_uniform, plan_weighted = (plan_latent(model, belief, goal, c) for c in (base, uniform, weighted))
    torch.testing.assert_close(plan_base.actions, plan_uniform.actions)
    assert abs(plan_base.total_cost - plan_uniform.total_cost) <= 1e-6 * plan_base.total_cost  # the plain mean up to float rounding
    # The weighted cost is the partition mean of the per-partition distances of the same rollout.
    rollout = imagine_latent(model, belief, plan_weighted.actions[None])["latent"][:, -1]
    expected = torch.stack([(rollout[..., s] - goal[..., s]).square().mean() for s in model.latent_partition_slices()]).mean()
    torch.testing.assert_close(((rollout - goal).square() * torch.tensor(weights)).sum(-1)[0], expected)
    torch.testing.assert_close(torch.tensor(plan_weighted.goal_cost), expected, rtol=1e-4, atol=1e-6)
    # The developer CEM diagnostic accepts the same weights and is unchanged without them.
    b = torch.randn(1, 8)
    first = relative_cem_plan(model, b, goal, [128., 128.], seed=1, horizon=2, candidates=8, elites=2, iterations=2)
    second = relative_cem_plan(model, b, goal, [128., 128.], seed=1, horizon=2, candidates=8, elites=2, iterations=2, latent_weights=(1.,) * 12)
    assert abs(first["total_cost"] - second["total_cost"]) <= 1e-6 * first["total_cost"]
    third = relative_cem_plan(model, b, goal, [128., 128.], seed=1, horizon=2, candidates=8, elites=2, iterations=2, latent_weights=weights)
    assert third["goal_cost"] >= 0


def test_within_partition_sigreg_term_and_plumbing():
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", partition_sigreg_weight=-1.)
    with pytest.raises(ValueError):
        ObjectiveConfig(name="pixel", partition_sigreg_weight=1.)
    torch.manual_seed(13)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4))).eval()
    data = batch(seed=14, b=4, t=5)
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
    z = out["embeddings"]
    directions = torch.randn(12, 16)
    term = partition_sigreg_term(model, z, 5, 16, directions=directions)
    expected = torch.stack([sigreg(z[..., 0:4], knots=5, projections=16, directions=directions[0:4]), sigreg(z[..., 4:8], knots=5, projections=16, directions=directions[4:8])]).mean()
    torch.testing.assert_close(term, expected)
    # The rest partition is not regularized by the term.
    z2 = z.clone(); z2[..., 8:] = z2[..., 8:] * 3 + 1
    torch.testing.assert_close(partition_sigreg_term(model, z2, 5, 16, directions=directions), term)
    with pytest.raises(ValueError):
        partition_sigreg_term(AistheionModel(ModelConfig(**BASE)).eval(), z, 5, 16)
    # Objective plumbing: weight 0 leaves the loss untouched; weight w adds w times the metric; the term reaches the projector, not the transition.
    base = ObjectiveConfig(name="latent_sigreg", **SIGREG, latent_partition_weighting="equal")
    with_term = ObjectiveConfig(name="latent_sigreg", **SIGREG, latent_partition_weighting="equal", partition_sigreg_weight=0.5)
    torch.manual_seed(3); total0, m0 = loss_terms(model, data, 1., 0., base)
    torch.manual_seed(3); total1, m1 = loss_terms(model, data, 1., 0., with_term)
    assert "partition_sigreg" not in m0 and float(m1["partition_sigreg"]) > 0
    torch.testing.assert_close(total1, total0 + 0.5 * m1["partition_sigreg"], rtol=1e-5, atol=1e-6)
    model.train()
    torch.manual_seed(3)
    z_req = model.forward_latent(data["rgb"], data["proprio"], data["actions"])["embeddings"]
    value = partition_sigreg_term(model, z_req[:, :], 5, 8)
    grads = torch.autograd.grad(value, [model.latent_projector.net[0].weight, model.transition[0].weight], allow_unused=True)
    assert grads[0] is not None and grads[0].abs().sum() > 0 and grads[1] is None


def test_diagnostic_gradient_section_reports_the_partition_regularizer():
    import importlib.util
    spec = importlib.util.spec_from_file_location("diagnose_latent_information", ROOT / "scripts" / "diagnose_latent_information.py")
    diagnose = importlib.util.module_from_spec(spec); spec.loader.exec_module(diagnose)
    torch.manual_seed(9)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4), prediction_horizon=2))
    data = batch(seed=10, b=3, t=5)
    objective = {"sigreg_weight": 0.1, "sigreg_knots": 5, "sigreg_projections": 8, "embedding_proprio_weight": 1., "block_weight": 1., "embedding_block_weight": 1., "latent_partition_weighting": "equal", "partition_sigreg_weight": 0.3}
    report = diagnose.gradient_norms(model, data, objective, 1., torch.randn(12, 8))
    assert report["objective_weights"]["partition_sigreg_weight"] == 0.3 and report["gradient_norms"]["partition_sigreg"]["total_l2"] > 0
    assert report["gradient_norms"]["partition_sigreg"]["transition"]["l2"] == 0.0
    without = diagnose.gradient_norms(model, data, {**objective, "partition_sigreg_weight": 0.}, 1., torch.randn(12, 8))
    assert "partition_sigreg" not in without["gradient_norms"]


def test_predicted_block_target_term_and_plumbing():
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", predicted_block_weight=-1.)
    with pytest.raises(ValueError):
        ObjectiveConfig(name="pixel", predicted_block_weight=1.)
    torch.manual_seed(21)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4), prediction_horizon=2)).eval()
    data = batch(seed=22, b=4, t=6)
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
    # The frozen-head decode equals the head's own output and reads only the block partition.
    z = out["next_latent"]
    torch.testing.assert_close(decode_with_frozen_head(model.embedding_block_head, z), model.embedding_block_head(z))
    z2 = z.clone(); z2[..., :4] += 1.0; z2[..., 8:] -= 2.0
    torch.testing.assert_close(decode_with_frozen_head(model.embedding_block_head, z2), decode_with_frozen_head(model.embedding_block_head, z))
    # The term is the masked MSE against the centroid H ticks ahead over valid rolled positions.
    base = ObjectiveConfig(name="latent_sigreg", **SIGREG, block_weight=1., embedding_block_weight=1., latent_partition_weighting="equal")
    with_term = ObjectiveConfig(name="latent_sigreg", **SIGREG, block_weight=1., embedding_block_weight=1., latent_partition_weighting="equal", predicted_block_weight=0.7)
    torch.manual_seed(5); total0, m0 = loss_terms(model, data, 1., 0., base)
    torch.manual_seed(5); total1, m1 = loss_terms(model, data, 1., 0., with_term)
    assert "predicted_block_prediction" not in m0 and float(m1["predicted_block_prediction"]) > 0
    torch.testing.assert_close(total1, total0 + 0.7 * m1["predicted_block_prediction"], rtol=1e-5, atol=1e-6)
    targets, present = image_centroid_targets(data["rgb"])
    n = z.shape[1]; h = 2
    expected = ((decode_with_frozen_head(model.embedding_block_head, z) - targets[:, h:h + n]).square().mean(-1)[present[:, h:h + n]]).mean()
    torch.testing.assert_close(m1["predicted_block_prediction"], expected, rtol=1e-4, atol=1e-6)
    # The term trains the predictor and the transition, never the head.
    model.train()
    out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
    value = (decode_with_frozen_head(model.embedding_block_head, out["next_latent"]) - targets[:, h:h + n]).square().mean()
    grads = torch.autograd.grad(value, [model.latent_predictor.net[0].weight, model.transition[0].weight, model.embedding_block_head.weight, model.embedding_block_head.bias], allow_unused=True)
    assert grads[0] is not None and grads[0].abs().sum() > 0 and grads[1] is not None and grads[1].abs().sum() > 0 and grads[2] is None and grads[3] is None


def test_diagnostic_reports_the_predicted_block_section_and_gradient_term():
    import importlib.util
    spec = importlib.util.spec_from_file_location("diagnose_latent_information", ROOT / "scripts" / "diagnose_latent_information.py")
    diagnose = importlib.util.module_from_spec(spec); spec.loader.exec_module(diagnose)
    torch.manual_seed(9)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4), prediction_horizon=2))
    data = batch(seed=10, b=3, t=5)
    diagnostics = diagnose.Diagnostics(model.eval(), (1, 2))
    diagnostics.add_batch(data, torch.randperm(15, generator=torch.Generator().manual_seed(0)))
    section = diagnostics.report()["predicted_block_prediction"]
    assert section["prediction_over_persistence"] > 0 and "candidate_zero" in section["interventions"] and "candidate_shuffle" in section["interventions"]
    objective = {"sigreg_weight": 0.1, "sigreg_knots": 5, "sigreg_projections": 8, "embedding_proprio_weight": 1., "block_weight": 1., "embedding_block_weight": 1., "latent_partition_weighting": "equal", "predicted_block_weight": 0.4}
    report = diagnose.gradient_norms(model, data, objective, 1., torch.randn(12, 8))
    assert report["objective_weights"]["predicted_block_weight"] == 0.4 and report["gradient_norms"]["predicted_block"]["total_l2"] > 0
    assert report["gradient_norms"]["predicted_block"]["transition"]["l2"] > 0


def moving_batch(seed=0, b=4, t=6):
    """A batch in which the block patch moves in half of the episodes and rests in the other half."""
    data = batch(seed=seed, b=b, t=t)
    rgb = torch.full_like(data["rgb"], 0.5)  # a flat background far from the block palette
    for episode in range(b):
        for time in range(t + 1):
            offset = (time if episode < b // 2 else 0)
            rgb[episode, time, :, 2 + offset:6 + offset, 3:7] = torch.tensor([119, 136, 153.]).view(3, 1, 1) / 255
    data["rgb"] = rgb
    return data


def test_displacement_weights_and_weighted_predicted_block_term():
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", predicted_block_weighting="moving")
    current = torch.zeros(2, 3, 2); future = torch.zeros(2, 3, 2); future[0, :, 0] = 1.0  # episode 0 moves, episode 1 rests
    mask = torch.ones(2, 3, dtype=torch.bool)
    w = displacement_weights(current, future, mask)
    torch.testing.assert_close(w[0], torch.full((3,), 2.0), rtol=1e-4, atol=1e-4); torch.testing.assert_close(w[1], torch.zeros(3), atol=1e-4, rtol=0)
    assert abs(float(w[mask].mean()) - 1.0) < 1e-4
    # A constant displacement gives the uniform term.
    torch.manual_seed(31)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4), prediction_horizon=2)).eval()
    data = moving_batch(seed=32)
    targets, present = image_centroid_targets(data["rgb"])
    assert present.all()
    uniform = ObjectiveConfig(name="latent_sigreg", **SIGREG, block_weight=1., embedding_block_weight=1., latent_partition_weighting="equal", predicted_block_weight=1.)
    weighted = ObjectiveConfig(name="latent_sigreg", **SIGREG, block_weight=1., embedding_block_weight=1., latent_partition_weighting="equal", predicted_block_weight=1., predicted_block_weighting="displacement")
    torch.manual_seed(5); _, mu = loss_terms(model, data, 1., 0., uniform)
    torch.manual_seed(5); _, mw = loss_terms(model, data, 1., 0., weighted)
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
    n = out["next_latent"].shape[1]; h = 2
    decoded = decode_with_frozen_head(model.embedding_block_head, out["next_latent"])
    se = (decoded - targets[:, h:h + n]).square().mean(-1)
    wts = displacement_weights(targets[:, :n], targets[:, h:h + n], torch.ones(se.shape, dtype=torch.bool))
    torch.testing.assert_close(mw["predicted_block_prediction"], (se * wts).mean(), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(mu["predicted_block_prediction"], se.mean(), rtol=1e-4, atol=1e-6)
    assert float(wts[2:].abs().max()) < 1e-3 and float(wts[:2].min()) > 1.0  # resting episodes carry no weight


def test_diagnostic_moving_window_sections():
    import importlib.util
    spec = importlib.util.spec_from_file_location("diagnose_latent_information", ROOT / "scripts" / "diagnose_latent_information.py")
    diagnose = importlib.util.module_from_spec(spec); spec.loader.exec_module(diagnose)
    torch.manual_seed(9)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4), prediction_horizon=2)).eval()
    data = moving_batch(seed=10)
    diagnostics = diagnose.Diagnostics(model, (1, 2))
    diagnostics.add_batch(data, torch.randperm(4 * 6, generator=torch.Generator().manual_seed(0)))
    report = diagnostics.report()
    for key in ("block_prediction", "predicted_block_prediction"):
        moving = report[key]["moving"]
        assert moving is not None and 0 < moving["moving_fraction_of_valid_windows"] < 1 and moving["prediction_over_persistence"] > 0
        assert "candidate_zero" in moving["interventions"] and "candidate_shuffle" in moving["interventions"]
    objective = {"sigreg_weight": 0.1, "sigreg_knots": 5, "sigreg_projections": 8, "embedding_proprio_weight": 1., "block_weight": 1., "embedding_block_weight": 1., "latent_partition_weighting": "equal", "predicted_block_weight": 0.4, "predicted_block_weighting": "displacement"}
    grads = diagnose.gradient_norms(model, data, objective, 1., torch.randn(12, 8))
    assert grads["objective_weights"]["predicted_block_weighting"] == "displacement" and grads["gradient_norms"]["predicted_block"]["total_l2"] > 0


def test_block_partition_via_head_prediction_and_gradients():
    with pytest.raises(ValueError):
        ModelConfig(**BASE, block_partition_via_head=True)
    with pytest.raises(ValueError):
        ModelConfig(**{**BASE, "block_head": False}, latent_partition=(4, 4, 4), block_partition_via_head=True)
    torch.manual_seed(41)
    plain = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4), prediction_horizon=2))
    torch.manual_seed(41)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(4, 4, 4), prediction_horizon=2, block_partition_via_head=True))
    # Every shared module keeps its seeded initialization; only the new map is added (2*16+16+16*4+4 parameters).
    ps, pm = dict(plain.named_parameters()), dict(model.named_parameters())
    assert set(pm) - set(ps) == {"block_partition_head.0.weight", "block_partition_head.0.bias", "block_partition_head.2.weight", "block_partition_head.2.bias"}
    assert all(torch.equal(ps[k], pm[k]) for k in ps) and unique_parameters(model) == unique_parameters(plain) + 2 * 16 + 16 + 16 * 4 + 4
    model.eval(); data = moving_batch(seed=42)
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
        rolled = out["rolled"]
        torch.testing.assert_close(out["next_latent"][..., 4:8], model.block_partition_head(model.block_head(rolled)))
        torch.testing.assert_close(out["next_latent"][..., :4], model.latent_predictor(rolled)[..., :4])
        torch.testing.assert_close(out["next_latent"][..., 8:], model.latent_predictor(rolled)[..., 8:])
        torch.testing.assert_close(model.predict_latent(rolled), out["next_latent"])
    # The latent prediction loss on the block partition reaches the block head through the map.
    model.train()
    objective = ObjectiveConfig(name="latent_sigreg", **SIGREG, block_weight=0., embedding_block_weight=1., embedding_proprio_weight=1., latent_partition_weighting="equal")
    total, metrics = loss_terms(model, data, 1., 0., objective)
    grads = torch.autograd.grad(metrics["latent_prediction_block"] if metrics["latent_prediction_block"].requires_grad else total, [model.block_head.weight, model.block_partition_head[0].weight], allow_unused=True)
    assert grads[0] is not None and grads[0].abs().sum() > 0 and grads[1] is not None and grads[1].abs().sum() > 0
    # The planner's rollout and the diagnostic's replay use the same prediction.
    from aistheion.control.latent_mpc import imagine_latent
    model.eval()
    with torch.no_grad():
        belief = out["belief"][:, -1]
        roll = imagine_latent(model, belief, data["actions"][:, :2])
        h = belief
        for a in data["actions"][:, :2].unbind(1):
            h = h + model.transition(torch.cat((h, a), -1))
        torch.testing.assert_close(roll["latent"][:, -1], model.predict_latent(h))
    import importlib.util
    spec = importlib.util.spec_from_file_location("diagnose_latent_information", ROOT / "scripts" / "diagnose_latent_information.py")
    diagnose = importlib.util.module_from_spec(spec); spec.loader.exec_module(diagnose)
    with torch.no_grad():
        stages = diagnose.forward_stages(model, data["rgb"], data["proprio"], data["actions"])
        torch.testing.assert_close(stages["next_latent"], out["next_latent"])
    groups = diagnose.parameter_groups(model)
    assert len(groups["block_partition_head"]) == 4


def test_equal_without_block_weighting():
    with pytest.raises(ValueError):
        ObjectiveConfig(name="latent_sigreg", latent_partition_weighting="without_block")
    torch.manual_seed(7)
    model = AistheionModel(ModelConfig(**BASE, latent_partition=(2, 4, 6))).eval()
    data = batch(seed=8)
    with torch.no_grad():
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
    mask = torch.ones(out["next_latent"].shape[:2], dtype=torch.bool)
    parts = [(out["next_latent"][..., s] - out["target_latent"][..., s]).square().mean() for s in (slice(0, 2), slice(2, 6), slice(6, 12))]
    without = partitioned_prediction_loss(model, out["next_latent"], out["target_latent"], mask, "equal_without_block")
    torch.testing.assert_close(without, (parts[0] + parts[2]) / 3)
    equal = partitioned_prediction_loss(model, out["next_latent"], out["target_latent"], mask, "equal")
    torch.testing.assert_close(equal - without, parts[1] / 3)
    with pytest.raises(ValueError):
        partitioned_prediction_loss(AistheionModel(ModelConfig(**BASE)).eval(), out["next_latent"], out["target_latent"], mask, "equal_without_block")
    # No prediction gradient reaches the predictor rows of the block partition; the other rows keep theirs.
    model.train()
    z = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
    loss = partitioned_prediction_loss(model, z["next_latent"], z["target_latent"].detach(), mask, "equal_without_block")
    grad = torch.autograd.grad(loss, model.latent_predictor.net[-1].weight)[0]
    assert torch.equal(grad[2:6], torch.zeros_like(grad[2:6])) and grad[:2].abs().sum() > 0 and grad[6:].abs().sum() > 0
    import importlib.util
    spec = importlib.util.spec_from_file_location("diagnose_latent_information", ROOT / "scripts" / "diagnose_latent_information.py")
    diagnose = importlib.util.module_from_spec(spec); spec.loader.exec_module(diagnose)
    objective = {"sigreg_weight": 0.1, "sigreg_knots": 5, "sigreg_projections": 8, "embedding_proprio_weight": 1., "block_weight": 1., "embedding_block_weight": 1., "latent_partition_weighting": "equal_without_block"}
    report = diagnose.gradient_norms(model, batch(seed=10, b=3, t=5), objective, 1., torch.randn(12, 8))
    assert report["gradient_norms"]["prediction_block"]["total_l2"] == 0.0 and report["gradient_norms"]["prediction_agent"]["total_l2"] > 0
