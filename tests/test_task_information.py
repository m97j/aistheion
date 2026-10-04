from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest

from aistheion.environments.task_information import (
    InformationPolicy, information_cases, observation_image, goal_block_image,
    current_input_equal, validate_information_contract,
)

ROOT = Path(__file__).resolve().parents[1]


def config():
    return json.loads((ROOT / "configs/evaluation/contact_information_v1.json").read_text(encoding="utf-8"))


def frame(y=30):
    rgb = np.full((3, 96, 96), 255, np.uint8)
    rgb[:, y:y+12, 40:52] = np.array([142, 163, 183], np.uint8)[:, None, None]
    return rgb


def test_pair_ancestry_and_shared_agent_goal_are_explicit():
    cases = information_cases(config())
    assert cases == information_cases(config()) and len(cases) == 8
    for a, b in zip(cases[::2], cases[1::2]):
        assert a["family_id"] == b["family_id"]
        assert a["state"][:2] == b["state"][:2] and a["goal_state"] == b["goal_state"]
        assert a["state"][2:4] != b["state"][2:4]
        assert a["role"] == b["role"] == "engineering"
    distances = [np.linalg.norm(np.array(x["state"])[2:4]-np.array(x["goal_state"])[2:4]) for x in cases]
    assert len(set(np.round(distances, 4))) > 3


@pytest.mark.parametrize("tick", [0, 1, 3, 4, 24])
def test_fixed_blackout_boundaries(tick):
    rgb = frame()
    seen = observation_image(rgb, tick, "blackout_memory", config())
    assert np.array_equal(seen, np.zeros_like(rgb) if 1 <= tick < 4 else rgb)
    seen.fill(3)
    assert np.array_equal(rgb, frame())


@pytest.mark.parametrize("tick", [-1, 25, True, 1.0])
def test_invalid_ticks_fail_closed(tick):
    with pytest.raises(ValueError):
        observation_image(frame(), tick, "live", config())


def test_memory_keeps_last_visible_frame_and_updates_at_reveal():
    c = config()
    p = InformationPolicy("blackout_memory", c)
    prop = np.array([240., 120., 0., 0.])
    first = frame()
    goal = goal_block_image(frame(55))
    for t in range(5):
        live = frame(30+t)
        seen = observation_image(live, t, p.mode, c)
        action, trace = p.command(seen, prop, goal, t)
        assert np.array_equal(trace["controller_image"], first if t < 4 else live)
        if t == 0:
            assert np.array_equal(action, [0, 0])
    with pytest.raises(ValueError):
        p.command(first, prop, goal, 4)


def test_episode_policy_does_not_leak_previous_episode_memory():
    c = config()
    p = InformationPolicy("blackout_memory", c)
    with pytest.raises(ValueError):
        p.command(frame(), np.zeros(4), frame(), 1)
    _, trace = p.command(frame(50), np.zeros(4), frame(), 0)
    assert np.array_equal(trace["controller_image"], frame(50))


def test_goal_sanitization_removes_nonblock_palette_without_mutation():
    a = frame()
    b = a.copy()
    b[:, 3:8, 4:9] = np.array([65, 105, 225], np.uint8)[:, None, None]
    assert np.array_equal(goal_block_image(a), goal_block_image(b))
    assert not np.array_equal(a, b)


def test_current_packet_includes_proprio_previous_action_and_clock():
    a = dict(scene_rgb=frame(), goal_rgb=frame(), proprio=np.zeros(4),
             previous_applied_action=np.zeros(2), elapsed_tick=1)
    assert current_input_equal(a, deepcopy(a))
    for key in ("scene_rgb", "goal_rgb", "proprio", "previous_applied_action", "elapsed_tick"):
        b = deepcopy(a)
        b[key] = b[key] + 1
        assert not current_input_equal(a, b)
    with pytest.raises(ValueError):
        current_input_equal({**a, "family_id": "secret"}, a)


@pytest.mark.parametrize("flag", ["scientific_admission", "final_access", "study_family_materialization"])
def test_engineering_cannot_grant_scientific_access(flag):
    c = config()
    c[flag] = True
    with pytest.raises(ValueError):
        validate_information_contract(c)


def test_replay_is_copied_and_bounded():
    c = config()
    bank = np.full((24, 2), .2, dtype=np.float32)
    policy = InformationPolicy("goal_replay", c, bank)
    bank.fill(.4)
    policy.command(np.zeros((3,96,96), np.uint8), np.zeros(4), frame(), 0)
    action, _ = policy.command(np.zeros((3,96,96), np.uint8), np.zeros(4), frame(), 1)
    np.testing.assert_array_equal(action, [.2, .2] if action.dtype == np.float64 else np.array([.2,.2],np.float32))
    with pytest.raises(ValueError):
        InformationPolicy("goal_replay", c, np.ones((24,2)))


def test_budget_refuses_physics_after_cap_and_charges_before_step(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from validate_task_information import Budget
    budget = Budget(tmp_path/"ledger.json", "registered", config()["budget"])
    class Env:
        calls = 0
        def step(self, command):
            self.calls += 1
            raise RuntimeError("simulated native failure")
    env = Env()
    with pytest.raises(RuntimeError, match="native failure"):
        budget.step(env, np.zeros(2))
    assert env.calls == 1 and budget.data["attempts"] == 1
    assert json.loads((tmp_path/"ledger.json").read_text())["attempts"] == 1
    budget.data["attempts"] = 3000
    with pytest.raises(RuntimeError, match="allowance"):
        budget.step(env, np.zeros(2))
    assert env.calls == 1


def test_frozen_and_goal_only_controls_cannot_use_later_scene(tmp_path):
    prop = np.array([240.,120.,0.,0.])
    goal = goal_block_image(frame(55))
    for mode in ("frozen_scene", "goal_direction", "goal_replay"):
        bank = np.full((24,2), .2, np.float32) if mode=="goal_replay" else None
        a, b = InformationPolicy(mode, config(), bank), InformationPolicy(mode, config(), bank)
        for policy in (a,b):
            policy.command(observation_image(frame(),0,mode,config()), prop, goal, 0)
        ca,_ = a.command(observation_image(frame(20),1,mode,config()), prop, goal, 1)
        cb,_ = b.command(observation_image(frame(60),1,mode,config()), prop, goal, 1)
        np.testing.assert_array_equal(ca,cb)
