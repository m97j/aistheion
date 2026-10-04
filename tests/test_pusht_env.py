"""Boundary tests use a declared fake backend, never simulator-performance evidence."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aistheion.environments.pusht import PushTAdapter, array_hash
from aistheion.environments.lewm_cem import ActionScaler, CEMConfig, FiniteCostBoundary


class FakePushT:
    relative, action_scale, dt, control_hz = True, 100, .01, 10
    action_space = SimpleNamespace(shape=(2,))

    def __init__(self):
        self.closed = False
        self.frames = np.zeros((8, 8, 3), dtype=np.uint8)

    def reset(self, seed, options):
        self.state = np.array(options.get("state", [50., 50., 250., 250., 0., 0., 0.]))
        self.goal_state = np.array(options.get("goal_state", [400., 400., 250., 250., 0., 0., 0.]))
        self.frames.fill(seed % 255)
        return self.raw(), self.info()

    def raw(self):
        return {"state": self.state.copy(), "proprio": self.state[[0, 1, 5, 6]].copy()}

    def info(self):
        return {"goal": np.zeros_like(self.frames), "goal_state": self.goal_state.copy(),
                "hidden_cheat": "must not reach actor"}

    def eval_state(self, goal, state):
        distance = np.linalg.norm(goal - state)
        return distance < 1, distance

    def render(self):
        return self.frames

    def step(self, action):
        self.latest_action = action.copy()
        self.state[:2] += action * 10
        self.frames[:] = (self.frames.astype(int) + 1) % 256
        success, distance = self.eval_state(self.goal_state, self.state)
        return self.raw(), -distance, success, False, self.info()

    def close(self):
        self.closed = True


def adapter(**kwargs):
    return PushTAdapter(FakePushT(), resolution=8, **kwargs)


def test_actor_and_goal_allowlists_do_not_include_privileged_fields():
    env = adapter()
    actor, goal = env.reset(seed=1, episode_id="a")
    assert set(vars(actor)) == {"rgb", "proprio", "timestamp", "episode_id", "step_id"}
    assert set(vars(goal)) == {"rgb", "goal_id", "provenance"}
    assert actor.rgb.shape == (3, 8, 8)
    assert actor.proprio.shape == (4,)
    assert not actor.rgb.flags.writeable and not actor.proprio.flags.writeable
    assert not goal.rgb.flags.writeable


def test_observation_copy_and_actual_transition_time_and_PD_target():
    env = adapter()
    actor, _ = env.reset(seed=1, episode_id="a")
    before_hash = array_hash(actor.rgb)
    step = env.step(np.array([.1, -.2]))
    assert before_hash == array_hash(actor.rgb)
    assert step.actor.timestamp == .1 and step.actor.step_id == 1
    assert step.trace["observation_id"] == "a:0"
    assert step.trace["next_observation_id"] == "a:1"
    np.testing.assert_allclose(step.trace["PD_target_canvas_xy"], [60, 30])
    assert step.trace["rgb_before_sha256"] != step.trace["rgb_after_sha256"]
    np.testing.assert_array_equal(step.trace["applied_command"], np.asarray([.1, -.2], dtype=np.float32))


def test_time_limit_keeps_final_observation_and_requires_reset():
    env = adapter(horizon=1)
    with pytest.raises(RuntimeError):
        env.step([0, 0])
    env.reset(seed=1, episode_id="a")
    step = env.step([0., 0.])
    assert step.trace["truncated"] and not step.trace["terminated"]
    assert step.trace["adapter_time_limit"] and not step.trace["native_truncated"]
    assert step.trace["final_observation_id"] == "a:1"
    assert step.trace["next_reset_observation_id"] is None
    with pytest.raises(RuntimeError):
        env.step([0, 0])
    with pytest.raises(ValueError):
        env.reset(seed=1, episode_id="a")
    env.reset(seed=1, episode_id="b")
    assert env.actor.step_id == 0


def test_success_and_horizon_are_not_conflated():
    env = adapter(horizon=1)
    state = [50., 50., 250., 250., 0., 0., 0.]
    env.reset(seed=1, episode_id="a", options={"state": state, "goal_state": state})
    step = env.step([0, 0])
    assert step.trace["terminated"] and not step.trace["truncated"]
    assert step.evaluator["success"] and step.evaluator["access"] == "evaluator_only"


@pytest.mark.parametrize("action", [[float("nan"), 0], [float("inf"), 0], [1, 2, 3], [True, False], ["1", "2"], [1.001, 0]])
def test_invalid_and_out_of_bounds_actions_do_not_advance(action):
    env = adapter()
    env.reset(seed=1, episode_id="a")
    with pytest.raises(ValueError):
        env.step(action)
    assert env.actor.step_id == 0


def test_original_unclipped_mode_is_explicit_and_records_violation():
    env = adapter(action_mode="upstream_unclipped")
    env.reset(seed=1, episode_id="a")
    step = env.step([1.5, -1.2])
    assert step.trace["outside_declared_action_bounds"]
    np.testing.assert_allclose(step.trace["applied_command"], [1.5, -1.2])
    assert env.contract["clipping"] == "none"


def test_backend_error_invalidates_episode_instead_of_autoreset():
    env = adapter()
    env.reset(seed=1, episode_id="a")
    env.env.step = lambda action: (_ for _ in ()).throw(RuntimeError("physics failure"))
    with pytest.raises(RuntimeError, match="physics failure"):
        env.step([0, 0])
    assert env.ended


def test_inconsistent_reward_or_action_is_rejected():
    env = adapter()
    env.reset(seed=1, episode_id="a")
    original = env.env.step
    def altered(action):
        obs, reward, terminated, truncated, info = original(action)
        return obs, reward + 1, terminated, truncated, info
    env.env.step = altered
    with pytest.raises(ValueError, match="evaluator"):
        env.step([0, 0])


def test_final_observation_wrapper_is_not_silently_accepted():
    env = adapter()
    env.reset(seed=1, episode_id="a")
    original = env.env.step
    def autoreset(action):
        obs, reward, terminated, truncated, info = original(action)
        info["final_observation"] = obs
        return obs, reward, terminated, truncated, info
    env.env.step = autoreset
    with pytest.raises(ValueError, match="auto-reset"):
        env.step([0, 0])


def test_unregistered_reset_intervention_is_rejected():
    with pytest.raises(ValueError, match="reset options"):
        adapter().reset(seed=1, episode_id="a", options={"hidden_cue": 1})


def test_contract_does_not_promote_fake_or_single_slot_to_memory_evidence():
    contract = adapter().contract
    assert not contract["memory_requirement_validated"]
    assert not contract["snapshot_restore"]
    assert not contract["partial_vector_reset_verified"]
    assert not contract["sibling_contract_adopted"]


@pytest.mark.parametrize("override", [{"samples": 1, "elites": 1}, {"elites": 1}, {"action_block": 1}, {"receding_horizon": 6}, {"seed": -1}, {"iterations": 0}])
def test_original_cem_invalid_configuration_rejected(override):
    with pytest.raises(ValueError):
        CEMConfig(**override)


def test_normalization_roundtrip_and_invalid_scales():
    scaler = ActionScaler([.2, -.3], [.1, .2])
    actions = np.array([[1., -1.], [0., .5]])
    np.testing.assert_allclose(scaler.inverse_transform(scaler.transform(actions)), actions, atol=1e-15)
    with pytest.raises(ValueError):
        ActionScaler([0, 0], [0, 1])


def test_cost_boundary_rejects_privileged_keys_and_nonfinite_costs():
    model = SimpleNamespace(get_cost=lambda info, candidates: torch.zeros(candidates.shape[:2]))
    boundary = FiniteCostBoundary(model)
    candidates = torch.zeros(1, 8, 5, 10)
    with pytest.raises(ValueError, match="allowlist"):
        boundary.get_cost({"pixels": 0, "goal": 0, "action": 0, "state": 0}, candidates)
    info = {"pixels": 0, "goal": 0, "action": 0}
    assert boundary.get_cost(info, candidates).shape == (1, 8)
    assert boundary.calls == 1 and boundary.candidate_sequences == 8
    model.get_cost = lambda info, candidates: torch.full((1, 8), float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        boundary.get_cost(info, candidates)
