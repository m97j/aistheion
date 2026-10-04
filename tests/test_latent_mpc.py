from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from aistheion.control import (LatentMPCConfig, LatentMPCController,
                                      encode_goal, imagine_latent, plan_latent)
from aistheion.models import ModelConfig, AistheionModel
from aistheion.training.engine import seed_all


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(2)
    seed_all(19)


def model(target="online", temporal="attention"):
    return AistheionModel(ModelConfig(width=16, heads=2, spatial_layers=1,
        temporal_layers=2, temporal=temporal, latent_dim=12,
        latent_hidden_dim=24, target_mode=target)).eval()


def cheap_config(**kwargs):
    return LatentMPCConfig(horizon=3, candidates=24, elites=6, iterations=3, **kwargs)


class ActionTransition(nn.Module):
    def forward(self, hidden_and_action):
        return hidden_and_action[:, -2:]


class ColorEncoder(nn.Module):
    def forward(self, rgb):
        return rgb[:, :, :2].mean(dim=(-1, -2))


class IntegratorStub(nn.Module):
    """Known deterministic dynamics for controller algebra, not a learned result."""
    def __init__(self):
        super().__init__()
        self.marker = nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(width=2, latent_dim=2, action_dim=2, proprio_dim=2,
                                      image_size=4, target_mode="online")
        self.transition = ActionTransition()
        self.latent_predictor = nn.Identity()
        self.vision = ColorEncoder()
        self.latent_projector = nn.Identity()
        self.observed = []

    def observe(self, rgb, proprio, previous_actions, caches=None):
        self.observed.append({"rgb": rgb.clone(), "previous_actions": previous_actions.clone(),
                              "caches": caches})
        hidden = proprio + .01 * previous_actions
        return hidden, torch.zeros_like(hidden), (0 if caches is None else caches) + 1


def observation(step=0, episode="episode", position=(0., 0.)):
    return {"rgb": np.zeros((3, 4, 4), dtype=np.uint8), "proprio": np.array(position, dtype=np.float32),
            "timestamp": float(step), "episode_id": episode, "step_id": step}


def test_rollout_one_step_exactly_matches_trained_forward_and_no_decoder():
    subject = model()
    batch = {"rgb": torch.rand(2, 5, 3, 32, 32), "proprio": torch.rand(2, 5, 2),
             "actions": torch.rand(2, 4, 2) * 2 - 1}
    output = subject.forward_latent(**batch)
    def fail_if_called(*args):
        raise AssertionError("untrained pixel/proprio debug head was used")
    subject.pixel_head.register_forward_hook(fail_if_called)
    subject.proprio_head.register_forward_hook(fail_if_called)
    rollout = imagine_latent(subject, output["belief"].flatten(0, 1),
                              batch["actions"].flatten(0, 1).unsqueeze(1))
    torch.testing.assert_close(rollout["latent"].reshape_as(output["next_latent"]), output["next_latent"])
    assert not rollout["latent"].requires_grad


@pytest.mark.parametrize("target", ["online", "stopgrad", "ema"])
def test_goal_image_uses_exact_prediction_target_encoder(target):
    subject = model(target)
    image = torch.randint(0, 256, (3, 32, 32), dtype=torch.uint8)
    if target == "ema":
        with torch.no_grad():
            subject.target_projector.net[-1].bias.add_(3)
    actual = encode_goal(subject, image)
    normalized = image[None, None].float() / 255
    with torch.no_grad():
        if target == "ema":
            expected = subject.target_projector(subject.target_vision(normalized))[:, 0]
            online = subject.latent_projector(subject.vision(normalized))[:, 0]
            assert not torch.allclose(expected, online)
        else:
            expected = subject.latent_projector(subject.vision(normalized))[:, 0]
    torch.testing.assert_close(actual, expected)
    assert torch.isfinite(actual).all() and not actual.requires_grad


def test_cem_reaches_stub_goal_and_reports_actual_search_effort():
    subject = IntegratorStub().eval()
    config = LatentMPCConfig(horizon=3, candidates=128, elites=16, iterations=6,
                            action_penalty=0., seed=23)
    start = torch.zeros(1, 2)
    goal_image = torch.zeros(3, 4, 4)
    goal_image[0] = .7
    goal_image[1] = .4
    goal = encode_goal(subject, goal_image)
    plan = plan_latent(subject, start, goal, config)
    assert plan.goal_cost < .005
    torch.testing.assert_close(plan.predicted_latents[-1], goal[0], atol=.1, rtol=0)
    assert plan.actions.shape == (3, 2) and plan.actions.abs().max() <= 1
    assert plan.evaluated_sequences == 128 * 6
    assert plan.predicted_transitions == 128 * 6 * 3
    assert plan.total_cost == pytest.approx(plan.goal_cost + plan.action_cost)


def test_private_rng_determinism_and_inputs_are_not_modified():
    subject = model()
    belief, goal = torch.randn(1, 16), torch.randn(1, 12)
    copies = belief.clone(), goal.clone()
    rng = torch.get_rng_state().clone()
    first = plan_latent(subject, belief, goal, cheap_config(seed=12))
    assert torch.equal(rng, torch.get_rng_state())
    second = plan_latent(subject, belief, goal, cheap_config(seed=12))
    assert torch.equal(first.actions, second.actions)
    assert first.total_cost == second.total_cost
    assert torch.equal(belief, copies[0]) and torch.equal(goal, copies[1])
    assert all(parameter.grad is None for parameter in subject.parameters())
    assert not first.actions.requires_grad


def test_early_candidate_action_changes_later_latent_rollout():
    subject = model()
    belief = torch.randn(1, 16)
    actions = torch.zeros(1, 4, 2)
    before = imagine_latent(subject, belief, actions)["latent"]
    actions[:, 0] = .5
    after = imagine_latent(subject, belief, actions)["latent"]
    assert not torch.allclose(before[:, 0], after[:, 0])
    assert not torch.allclose(before[:, -1], after[:, -1])


def test_terminal_and_weighted_costs_match_selected_predicted_features():
    subject = IntegratorStub().eval()
    start, goal = torch.zeros(1, 2), torch.tensor([[.4, .8]])
    for config in (cheap_config(cost_mode="terminal"),
                   cheap_config(cost_mode="weighted", time_weights=(1., 2., 4.))):
        plan = plan_latent(subject, start, goal, config)
        errors = (plan.predicted_latents - goal).square().mean(dim=-1)
        expected = errors[-1] if config.cost_mode == "terminal" else (errors * torch.tensor([1., 2., 4.]) / 7).sum()
        assert plan.goal_cost == pytest.approx(float(expected))
        assert plan.action_cost == pytest.approx(config.action_penalty * float(plan.actions.square().mean()))


def test_controller_executes_one_action_replans_and_records_actual_history_only():
    subject = IntegratorStub().eval()
    controller = LatentMPCController(subject, cheap_config())
    goal = torch.ones(3, 4, 4) * .5
    controller.reset("episode", goal)
    first = controller.act(observation())
    assert first.execution_steps == 1 and first.action.shape == (2,)
    assert torch.equal(first.action, controller.last_plan.actions[0])
    with pytest.raises(RuntimeError, match="actual executed"):
        controller.act(observation(1))
    # An environment may clip/remap the proposed action. Only the actual action
    # is observed next, never the planned second action or even the proposal.
    actual = torch.tensor([.1, -.2])
    controller.record_executed_action(actual)
    second = controller.act(observation(1, position=(.1, -.2)))
    assert second.step_id == 1 and controller.last_plan.seed == 1
    assert torch.equal(subject.observed[0]["previous_actions"], torch.zeros(1, 1, 2))
    assert torch.equal(subject.observed[1]["previous_actions"], actual[None, None])
    assert subject.observed[0]["caches"] is None and subject.observed[1]["caches"] == 1
    assert len(subject.observed) == 2  # Goal and imagined futures never became observations.


def test_closed_loop_stub_executes_one_action_per_fresh_observation():
    subject = IntegratorStub().eval()
    config = LatentMPCConfig(horizon=1, candidates=128, elites=16, iterations=5,
                            action_penalty=0., seed=13)
    controller = LatentMPCController(subject, config)
    goal_image = torch.ones(3, 4, 4) * .6
    controller.reset("episode", goal_image)
    position = torch.zeros(2)
    executions = 0
    for step in range(3):
        decision = controller.act(observation(step, position=position.numpy()))
        # This stub's execute API accepts exactly one vector, not a planned chunk.
        assert decision.action.shape == (2,) and decision.execution_steps == 1
        executed = decision.action.clamp(-1, 1)
        position = position + executed
        executions += 1
        controller.record_executed_action(executed)
    assert executions == len(subject.observed) == 3
    assert (position - .6).square().mean() < .003


@pytest.mark.parametrize("temporal", ["attention", "hybrid", "gru"])
def test_real_model_reset_clears_memory_and_reproduces_first_decision(temporal):
    subject = model(temporal=temporal)
    controller = LatentMPCController(subject, cheap_config(seed=77))
    goal = torch.zeros(3, 32, 32)
    obs = observation()
    obs["rgb"] = np.zeros((3, 32, 32), dtype=np.uint8)
    controller.reset("episode", goal)
    first = controller.act(obs)
    controller.record_executed_action(first.action)
    next_obs = {**obs, "timestamp": 1., "step_id": 1}
    controller.act(next_obs)
    controller.reset("episode", goal)
    repeated = controller.act(obs)
    assert torch.equal(first.action, repeated.action)
    assert first.predicted_cost == repeated.predicted_cost


def test_goal_is_excluded_from_observation_backbone_and_controls_cost():
    subject = IntegratorStub().eval()
    controller = LatentMPCController(subject, cheap_config())
    controller.reset("episode", torch.ones(3, 4, 4) * .8)
    one = controller.act(observation())
    observed_one = subject.observed[-1]
    controller.reset("episode", torch.ones(3, 4, 4) * .1)
    two = controller.act(observation())
    observed_two = subject.observed[-1]
    assert torch.equal(observed_one["rgb"], observed_two["rgb"])
    assert torch.equal(observed_one["previous_actions"], observed_two["previous_actions"])
    assert not torch.equal(one.action, two.action)


@pytest.mark.parametrize("changed", [{"hidden_state": np.ones(2)}, {"future_rgb": np.ones((3, 4, 4))},
                                     {"step_id": 1}, {"episode_id": "other"}])
def test_actor_contract_rejects_hidden_future_or_wrong_episode(changed):
    controller = LatentMPCController(IntegratorStub().eval(), cheap_config())
    controller.reset("episode", torch.zeros(3, 4, 4))
    with pytest.raises(ValueError):
        controller.act({**observation(), **changed})


def test_invalid_execution_and_numerical_divergence_are_not_silently_repaired():
    subject = IntegratorStub().eval()
    controller = LatentMPCController(subject, cheap_config())
    with pytest.raises(RuntimeError, match="reset"):
        controller.act(observation())
    controller.reset("episode", torch.zeros(3, 4, 4))
    controller.act(observation())
    for action in (torch.tensor([2., 0.]), torch.tensor([float("nan"), 0.]), torch.zeros(3)):
        with pytest.raises(ValueError):
            controller.record_executed_action(action)
    with pytest.raises(FloatingPointError, match="norm limit"):
        plan_latent(subject, torch.ones(1, 2), torch.zeros(1, 2), replace(cheap_config(), max_belief_norm=.1))
    with pytest.raises(ValueError, match="finite"):
        plan_latent(subject, torch.zeros(1, 2), torch.tensor([[float("nan"), 0.]]), cheap_config())
    with pytest.raises(ValueError, match="exactly one"):
        encode_goal(subject, torch.zeros(2, 3, 4, 4))
    with pytest.raises(ValueError, match="uint8 or floating"):
        encode_goal(subject, torch.zeros(3, 4, 4, dtype=torch.int64))
    with pytest.raises(ValueError, match="real numeric"):
        plan_latent(subject, torch.zeros(1, 2, dtype=torch.complex64), torch.zeros(1, 2), cheap_config())


@pytest.mark.parametrize("kwargs", [{"horizon": True}, {"elites": 999}, {"action_penalty": -.1},
    {"min_std": 2.}, {"seed": -1}, {"iterations": 0}, {"cost_mode": "reward"},
    {"time_weights": [1., 1., 1., 1.]}, {"cost_mode": "weighted", "time_weights": [0., 0., 0., 0.]}])
def test_invalid_search_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        LatentMPCConfig(**kwargs)


def test_eval_fp32_and_latent_model_requirements_are_explicit():
    with pytest.raises(ValueError, match="eval"):
        encode_goal(model().train(), torch.zeros(3, 32, 32))
    with pytest.raises(ValueError, match="FP32"):
        encode_goal(model().to(torch.bfloat16), torch.zeros(3, 32, 32))
    with pytest.raises(ValueError, match="latent prediction"):
        encode_goal(AistheionModel(ModelConfig()).eval(), torch.zeros(3, 32, 32))
