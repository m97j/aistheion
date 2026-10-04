"""The decision-tick weight reweights the first free decision of every window and nothing else."""
import pytest
import torch
import torch.nn.functional as F

from aistheion.model import ModelConfig, AistheionModel, loss_terms
from aistheion.models.objectives import ObjectiveConfig, decision_tick_mask, policy_loss


def make(head="deterministic", seed=0):
    torch.manual_seed(seed)
    config = ModelConfig(image_size=32, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1,
                         proprio_dim=2, action_dim=2, latent_dim=16, latent_hidden_dim=32, pixel_head="linear", policy_head=head)
    model = AistheionModel(config)
    B, T = 3, 7
    batch = {"rgb": torch.rand(B, T + 1, 3, 32, 32), "proprio": torch.randn(B, T + 1, 2), "actions": torch.rand(B, T, 2) * 2 - 1}
    lengths = torch.tensor([7, 5, 4]); steps = torch.arange(T)
    batch["transition_mask"] = steps[None] < lengths[:, None]
    batch["observation_mask"] = torch.arange(T + 1)[None] <= lengths[:, None]
    batch["policy_loss_mask"] = (steps[None] >= 2) & batch["transition_mask"]
    batch["prediction_loss_mask"] = batch["policy_loss_mask"].clone()
    return model, batch


def test_decision_tick_mask_selects_the_first_target_of_every_row():
    mask = torch.tensor([[False, True, True], [True, True, False], [False, False, False]])
    decision = decision_tick_mask(mask)
    assert decision.tolist() == [[False, True, False], [True, False, False], [False, False, False]]


@pytest.mark.parametrize("head", ["deterministic", "discretized"])
def test_weight_one_is_the_plain_masked_mean_and_reports_the_decision_error(head):
    model, batch = make(head)
    out = model.forward_policy(batch["rgb"], batch["proprio"], batch["actions"])
    mask = batch["policy_loss_mask"]
    term, mse, decision = policy_loss(model, out, batch, mask, 1.0)
    expected_mse = F.mse_loss(out["policy"][mask].float(), batch["actions"][mask].float())
    torch.testing.assert_close(mse, expected_mse)
    if head == "deterministic":
        torch.testing.assert_close(term, expected_mse)
    first = decision_tick_mask(mask)
    torch.testing.assert_close(decision, (out["policy"] - batch["actions"]).pow(2).mean(-1)[first].mean())
    assert first.sum() == 3 and first[:, 2].all()


@pytest.mark.parametrize("head", ["deterministic", "discretized"])
def test_weight_reweights_only_the_decision_ticks(head):
    model, batch = make(head)
    out = model.forward_policy(batch["rgb"], batch["proprio"], batch["actions"])
    mask = batch["policy_loss_mask"]; first = decision_tick_mask(mask)
    w = 50.0
    term_w, mse_w, decision_w = policy_loss(model, out, batch, mask, w)
    term_1, mse_1, decision_1 = policy_loss(model, out, batch, mask, 1.0)
    torch.testing.assert_close(mse_w, mse_1); torch.testing.assert_close(decision_w, decision_1)
    if head == "deterministic":
        per_tick = (out["policy"] - batch["actions"]).pow(2).mean(-1)
    else:
        logits = out["policy_logits"]; targets = model.policy.targets(batch["actions"])
        per_tick = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").reshape(targets.shape).mean(-1)
    weights = torch.where(first, torch.full_like(per_tick, w), torch.ones_like(per_tick))
    expected = (per_tick * weights)[mask].sum() / weights[mask].sum()
    torch.testing.assert_close(term_w, expected)
    assert not torch.isclose(term_w, term_1)
    # at parity the decision ticks carry half the weight of the term
    others = int(mask.sum()) - int(first.sum())
    parity = others / int(first.sum())
    term_p, _, _ = policy_loss(model, out, batch, mask, parity)
    share = (per_tick * torch.where(first, torch.full_like(per_tick, parity), torch.zeros_like(per_tick)))[mask].sum() / (per_tick * torch.where(first, torch.full_like(per_tick, parity), torch.ones_like(per_tick)))[mask].sum()
    assert 0 < share < 1
    torch.testing.assert_close(term_p * (others + parity * int(first.sum())), (per_tick * torch.where(first, torch.full_like(per_tick, parity), torch.ones_like(per_tick)))[mask].sum())


def test_objective_config_carries_the_weight_into_loss_terms_and_validates():
    model, batch = make()
    _, m1 = loss_terms(model, batch, 0.0, 1.0, ObjectiveConfig(name="pixel"))
    _, m2 = loss_terms(model, batch, 0.0, 1.0, ObjectiveConfig(name="pixel", decision_tick_weight=20.0))
    assert "bc_decision" in m1 and torch.isclose(m1["bc_decision"], m2["bc_decision"]) and torch.isclose(m1["bc_mse"], m2["bc_mse"])
    assert not torch.isclose(m1["bc"], m2["bc"]) and torch.isclose(m1["bc"], m1["bc_mse"])
    with pytest.raises(ValueError, match="decision_tick_weight"):
        ObjectiveConfig(name="pixel", decision_tick_weight=0.0)
    with pytest.raises(ValueError, match="decision_tick_weight"):
        policy_loss(model, model.forward_policy(batch["rgb"], batch["proprio"], batch["actions"]), batch, batch["policy_loss_mask"], float("inf"))
