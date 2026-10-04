"""The head-space goal distance of the latent planner: the goal in the embedding heads' coordinates, the per-step
errors of the belief-path heads on imagined beliefs, the CEM under cost_space="heads" (its goal cost is the head error
of its own rollout; the latent cost is unchanged), and the configuration validation."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.control.latent_mpc import LatentMPCConfig, head_space_errors, head_space_goal, imagine_latent, plan_latent  # noqa: E402
from aistheion.models import ModelConfig, AistheionModel  # noqa: E402

BASE = dict(image_size=16, patch_size=8, width=8, heads=2, spatial_layers=1, temporal_layers=1, mlp_ratio=2,
            vision_pool="attention", latent_dim=12, latent_hidden_dim=8, embedding_proprio_head=True, block_head=True)


def cheap(**kwargs):
    return LatentMPCConfig(horizon=2, candidates=16, elites=4, iterations=2, seed=3, **kwargs)


def test_head_space_goal_is_the_embedding_heads_on_the_goal_and_requires_them():
    torch.manual_seed(5)
    model = AistheionModel(ModelConfig(**BASE)).eval()
    goal = torch.randn(1, 12)
    heads = head_space_goal(model, goal)
    torch.testing.assert_close(heads["agent"], model.embedding_proprio_head(goal))
    torch.testing.assert_close(heads["block"], model.embedding_block_head(goal))
    assert heads["agent"].shape == (1, 2) and heads["block"].shape == (1, 2)
    with pytest.raises(ValueError):
        head_space_goal(model, torch.randn(1, 11))
    with pytest.raises(ValueError):
        head_space_goal(AistheionModel(ModelConfig(**{**BASE, "block_head": False})).eval(), goal)
    with pytest.raises(ValueError):
        head_space_goal(AistheionModel(ModelConfig(**{**BASE, "embedding_proprio_head": False})).eval(), goal)


def test_head_space_errors_are_the_mean_of_the_named_head_distances():
    torch.manual_seed(6)
    model = AistheionModel(ModelConfig(**BASE)).eval()
    beliefs, goal = torch.randn(3, 2, 8), torch.randn(1, 12)
    heads = head_space_goal(model, goal)
    agent = (model.proprio_head(beliefs) - heads["agent"][:, None]).square().mean(-1)
    block = (model.block_head(beliefs) - heads["block"][:, None]).square().mean(-1)
    torch.testing.assert_close(head_space_errors(model, beliefs, heads, ("agent",)), agent)
    torch.testing.assert_close(head_space_errors(model, beliefs, heads, ("block",)), block)
    torch.testing.assert_close(head_space_errors(model, beliefs, heads), (agent + block) / 2)
    assert head_space_errors(model, beliefs, heads).shape == (3, 2)
    for terms in ((), ("agent", "agent"), ("rest",)):
        with pytest.raises(ValueError):
            head_space_errors(model, beliefs, heads, terms)
    with pytest.raises(ValueError):
        head_space_errors(model, torch.randn(3, 8), heads)


def test_cem_in_head_space_scores_its_own_rollout_and_the_latent_cost_is_unchanged():
    torch.manual_seed(11)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=1)).eval()
    belief, goal = torch.randn(1, 8), torch.randn(1, 12)
    heads = head_space_goal(model, goal)
    for terms in (("agent", "block"), ("agent",), ("block",)):
        plan = plan_latent(model, belief, goal, cheap(cost_space="heads", head_terms=terms))
        rollout = imagine_latent(model, belief, plan.actions[None])
        expected = head_space_errors(model, rollout["belief"], heads, terms)[0, -1]
        assert plan.goal_cost == pytest.approx(float(expected), rel=1e-4, abs=1e-6)
        assert plan.total_cost == pytest.approx(plan.goal_cost + plan.action_cost)
    latent_plan = plan_latent(model, belief, goal, cheap())
    rollout = imagine_latent(model, belief, latent_plan.actions[None])["latent"][:, -1]
    assert latent_plan.goal_cost == pytest.approx(float((rollout - goal).square().mean()), rel=1e-4, abs=1e-6)
    # The weighted (per-step) mode averages the head errors over the horizon with the time weights.
    weighted = plan_latent(model, belief, goal, cheap(cost_space="heads", cost_mode="weighted", time_weights=(1., 3.)))
    rollout = imagine_latent(model, belief, weighted.actions[None])
    errors = head_space_errors(model, rollout["belief"], heads)[0]
    assert weighted.goal_cost == pytest.approx(float((errors * torch.tensor([.25, .75])).sum()), rel=1e-4, abs=1e-6)


@pytest.mark.parametrize("kwargs", [dict(cost_space="pixels"), dict(head_terms=()), dict(head_terms=("rest",)), dict(head_terms=("agent", "agent")),
                                    dict(cost_space="heads", latent_weights=(1.,) * 12)])
def test_invalid_head_space_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        cheap(**kwargs)


def test_head_space_cost_requires_the_heads_on_the_model():
    torch.manual_seed(2)
    model = AistheionModel(ModelConfig(**{**BASE, "block_head": False}, prediction_horizon=1)).eval()
    with pytest.raises(ValueError):
        plan_latent(model, torch.randn(1, 8), torch.randn(1, 12), cheap(cost_space="heads"))


def test_developer_cem_accepts_the_head_cost_and_chained_targets():
    from aistheion.control.cost_diagnostics import relative_cem_plan, target_coordinates
    torch.manual_seed(4)
    model = AistheionModel(ModelConfig(**BASE, prediction_horizon=1)).eval()
    belief, goal = torch.randn(1, 8), torch.randn(1, 12)
    heads = head_space_goal(model, goal)
    for chained in (False, True):
        plan = relative_cem_plan(model, belief, goal, [128., 128.], seed=1, horizon=3, candidates=8, elites=2, iterations=2, goal_heads=heads, head_terms=("block",), chained=chained)
        _, actions = target_coordinates([128., 128.], plan["relative"][None], 40., chained=chained)
        rollout = imagine_latent(model, belief, actions)
        expected = head_space_errors(model, rollout["belief"], heads, ("block",))[0, -1]
        assert plan["goal_cost"] == pytest.approx(float(expected), rel=1e-4, abs=1e-6)
    latent = relative_cem_plan(model, belief, goal, [128., 128.], seed=1, horizon=3, candidates=8, elites=2, iterations=2)
    assert latent["goal_cost"] >= 0
    with pytest.raises(ValueError):
        relative_cem_plan(model, belief, goal, [128., 128.], seed=1, horizon=3, candidates=8, elites=2, iterations=2, goal_heads=heads, latent_weights=(1.,) * 12)
