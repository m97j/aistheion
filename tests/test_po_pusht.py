"""Synthetic boundary tests for the native producer; no physics success claims."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from aistheion.environments.po_audit import POAuditContract, audit_pair, make_pair_plan
from aistheion.environments.po_pusht import (
    INDEX_SYMBOL_CORRESPONDENCE, INDEX_SYMBOL_VERSION, FirstChoiceEvaluator, collect_prefix, compose_cue_panel,
    cue_assets, diagnostic_pairs, fixture_family, make_index_symbol_cues, native_region_contains,
    render_target_cues, replay_signature, reconcile_first_choice_ending, run_free_actions,
)
from aistheion.environments.pusht import PushTAdapter


class FakeNative:
    relative, action_scale, dt, control_hz, with_target = True, 100, .01, 10, False
    action_space = SimpleNamespace(shape=(2,))

    def reset(self, seed, options):
        self.state = np.array(options["state"], dtype=np.float64)
        self.goal_state = np.array(options["goal_state"], dtype=np.float64)
        self.seed = seed
        current = self.state.copy()
        self.state = self.goal_state.copy()
        self.goal = self.render()
        self.state = current
        for name, position in (("agent", self.state[:2]), ("block", self.state[2:4])):
            setattr(self, name, SimpleNamespace(position=position.copy(), velocity=np.zeros(2),
                angle=0., angular_velocity=0., force=np.zeros(2), torque=0., center_of_gravity=np.zeros(2)))
        return self.raw(), self.info()

    def _set_goal_state(self, goal_state):
        self.goal_state = goal_state

    def _get_obs(self):
        return self.state.copy()

    def raw(self):
        return {"state": self.state.copy(), "proprio": self.state[[0, 1, 5, 6]].copy()}

    def info(self):
        return {"goal": self.goal.copy(), "goal_state": self.goal_state.copy()}

    def render(self):
        frame = np.full((64, 64, 3), self.seed % 31, dtype=np.uint8)
        for index, color in ((0, [200, 0, 0]), (2, [0, 0, 200])):
            x, y = (self.state[index:index+2] / 512 * 64).astype(int)
            frame[y:y+2, x:x+2] = color
        return frame

    def eval_state(self, goal, state):
        return native_region_contains(state, goal), np.linalg.norm(goal - state)

    def step(self, action):
        self.latest_action = action.copy()
        self.state[:2] += action * 10
        success, distance = self.eval_state(self.goal_state, self.state)
        return self.raw(), -distance, success, False, self.info()

    def close(self):
        pass


def adapter():
    return PushTAdapter(FakeNative(), resolution=64, horizon=21)


def test_native_region_boundaries_and_wrapped_angle():
    state, targets = fixture_family()
    assert not any(native_region_contains(state, target) for target in targets)
    assert native_region_contains(targets[0], targets[0])
    at_boundary = targets[0].copy()
    at_boundary[0] += 20
    assert not native_region_contains(at_boundary, targets[0])
    wrap = targets[0].copy()
    wrap[4] = 2 * np.pi - .01
    assert native_region_contains(wrap, targets[0])
    unwrapped = targets[0].copy()
    unwrapped[4] = targets[0][4] + 2 * np.pi  # an unwrapped native angle is the same pose, not an error
    assert native_region_contains(unwrapped, targets[0])


def test_wrong_first_choice_is_terminal_and_cannot_visit_other_goal_afterward():
    _, targets = fixture_family()
    scorer = FirstChoiceEvaluator(targets, required_target=0, decision_tick=10, free_horizon=3)
    result = scorer.score(targets[1], control_tick=11)
    assert result["failure"] and result["terminated"] and not result["success"]
    assert result["ending_reason"] == "wrong_first_choice"
    with pytest.raises(RuntimeError, match="ended"):
        scorer.score(targets[0], control_tick=12)


def test_first_choice_success_precedes_deadline_and_never_truncates_success():
    initial, targets = fixture_family()
    scorer = FirstChoiceEvaluator(targets, required_target=1, decision_tick=10, free_horizon=2)
    assert not scorer.score(initial, control_tick=11)["terminated"]
    result = scorer.score(targets[1], control_tick=12)
    assert result["success"] and result["terminated"] and not result["truncated"]


def test_deadline_is_truncation_without_inventing_wrong_choice_or_task_success():
    initial, targets = fixture_family()
    scorer = FirstChoiceEvaluator(targets, required_target=1, decision_tick=10, free_horizon=1)
    result = scorer.score(initial, control_tick=11)
    assert result["truncated"] and not result["terminated"]
    assert not result["failure"] and not result["success"]
    assert result["entered_target"] is None


def test_prefix_or_skipped_tick_scoring_is_rejected():
    initial, targets = fixture_family()
    scorer = FirstChoiceEvaluator(targets, required_target=1, decision_tick=10, free_horizon=2)
    for tick in (0, 10, 12):
        with pytest.raises(ValueError, match="consecutive"):
            scorer.score(initial, control_tick=tick)


def test_panel_preserves_full_native_scene_and_disappears_without_a_goal_channel():
    scene = np.arange(3 * 8 * 8, dtype=np.uint8).reshape(3, 8, 8)
    cue = np.full_like(scene, 255)
    visible = compose_cue_panel(scene, cue, panel_height=4)
    masked = compose_cue_panel(scene, None, panel_height=4)
    assert visible.shape == (3, 12, 8)
    np.testing.assert_array_equal(visible[:, 4:], scene)
    np.testing.assert_array_equal(masked[:, 4:], scene)
    assert np.all(visible[:, :4, :4] == 255)
    assert not masked[:, :4].any()
    assert not visible[:, :4, 4:].any()


def test_native_target_cue_correspondence_is_checked_not_assumed():
    env = adapter()
    _, targets = fixture_family()
    cues, evidence = render_target_cues(env, targets, seed=2, identity_prefix="cue")
    assert not np.array_equal(*cues)
    assert evidence[0]["requested_state"] == evidence[0]["rendered_state"]
    original = env.env._get_obs
    env.env._get_obs = lambda: original() + [0, 0, 1, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="settling changed"):
        render_target_cues(env, targets, seed=2, identity_prefix="bad")


def test_visible_native_overlay_is_rejected_before_cue_collection():
    env = adapter()
    env.env.with_target = True
    _, targets = fixture_family()
    with pytest.raises(ValueError, match="overlay"):
        render_target_cues(env, targets, seed=2, identity_prefix="cue")


def test_diagnostic_replay_and_deadline_records_do_not_claim_a_trained_policy():
    env = adapter()
    first = diagnostic_pairs(env, identity_prefix="first")
    second = diagnostic_pairs(env, identity_prefix="second")
    assert replay_signature(first) == replay_signature(second)
    assert [row["condition"] for row in first] == ["retained", "conflict"]
    for row in first:
        assert not row["trained_policy"]
        assert not row["prefix_audit"]["memory_requirement_validated"]
        for records in row["free_control_records"]:
            assert records[-1]["task_evaluator"]["truncated"]
            assert not records[-1]["task_evaluator"]["success"]


def test_initially_reached_goal_cannot_be_used_as_cue_memory_evidence():
    env = adapter()
    _, targets = fixture_family()
    contract = POAuditContract(cue_roi=(0, 64, 0, 64))
    plan = make_pair_plan(pair_index=0, family_root=103, cue_root=907, contract=contract)
    cues, _ = render_target_cues(env, targets, seed=plan.family_seed, identity_prefix="cue")
    with pytest.raises(ValueError, match="before free control"):
        collect_prefix(env, initial_state=targets[0], targets=targets, cues=cues,
                       contract=contract, plan=plan, side=0, episode_id="bad",
                       commands=np.zeros((18, 2)))


@pytest.mark.parametrize("override", [{"required_target": 2}, {"decision_tick": -1}, {"free_horizon": 0}])
def test_invalid_first_choice_configuration(override):
    _, targets = fixture_family()
    args = {"required_target": 0, "decision_tick": 18, "free_horizon": 3} | override
    with pytest.raises(ValueError):
        FirstChoiceEvaluator(targets, **args)


def neutral_prefix_fixture():
    env = adapter()
    initial, targets = fixture_family()
    contract = POAuditContract(cue_roi=(0, 64, 0, 64), decision_tick=4, history_observations=5)
    plan = make_pair_plan(pair_index=0, family_root=103, cue_root=907, contract=contract)
    cues, _ = render_target_cues(env, targets, seed=plan.family_seed, identity_prefix="cue")
    kwargs = dict(initial_state=initial, targets=targets, cues=cues, contract=contract,
                  plan=plan, commands=np.zeros((4, 2)), neutral_goal_state=initial)
    return env, kwargs


def test_neutral_reset_keeps_physics_and_unused_asset_common_before_goal_assignment():
    env, kwargs = neutral_prefix_fixture()
    records = []
    for side in (0, 1):
        frames, transitions = collect_prefix(env, **kwargs, side=side, episode_id=f"neutral-{side}")
        evidence = env.po_reset_evidence
        required = kwargs["plan"].cue_values[side][-1]
        np.testing.assert_array_equal(env.env.goal_state, kwargs["targets"][required])
        assert evidence["mode"] == "common_neutral_reset_then_goal_assignment"
        assert evidence["assignment_invariance_checked"]
        assert not evidence["complete_simulator_snapshot"]
        assert evidence["neutral_goal_asset_usage"] == "unused_by_policy_and_first_choice_scoring"
        assert env.goal.provenance == "neutral_reset_asset_unused_in_po_model_packet"
        assert all(not frame.actor["goal_rgb"].any() for frame in frames)
        assert len(transitions) == 4
        records.append(evidence)
    assert records[0]["neutral_goal_state_sha256"] == records[1]["neutral_goal_state_sha256"]
    assert records[0]["neutral_goal_asset_sha256"] == records[1]["neutral_goal_asset_sha256"]
    assert records[0]["assignment_identity"] == records[1]["assignment_identity"]
    assert records[0]["required_goal_state_sha256"] != records[1]["required_goal_state_sha256"]


@pytest.mark.parametrize("mutation", ["observed_state", "hidden_body", "rgb", "wrong_goal"])
def test_neutral_assignment_rejects_mutation_or_missing_required_target(mutation):
    env, kwargs = neutral_prefix_fixture()
    original = env.env._set_goal_state
    def changed(goal):
        if mutation != "wrong_goal":
            original(goal)
        if mutation == "observed_state":
            env.env.state[2] += 1
        elif mutation == "hidden_body":
            env.env.block.angular_velocity = .1
        elif mutation == "rgb":
            env.env.seed += 1
    env.env._set_goal_state = changed
    with pytest.raises(ValueError, match="goal assignment"):
        collect_prefix(env, **kwargs, side=0, episode_id="changed")
    assert env.ended
    assert env.po_reset_evidence is None


@pytest.mark.parametrize("neutral", [[0] * 6, [0, 0, 0, 0, -1, 0, 0],
                                     [0, 0, float("nan"), 0, 0, 0, 0]])
def test_invalid_neutral_state_is_rejected_before_reset(neutral):
    env, kwargs = neutral_prefix_fixture()
    kwargs["neutral_goal_state"] = neutral
    before = len(env.used_episode_ids)
    with pytest.raises(ValueError, match="neutral goal"):
        collect_prefix(env, **kwargs, side=0, episode_id="invalid")
    assert len(env.used_episode_ids) == before


def test_historical_reset_mode_is_explicit_and_does_not_claim_assignment_audit():
    env, kwargs = neutral_prefix_fixture()
    kwargs["neutral_goal_state"] = None
    collect_prefix(env, **kwargs, side=0, episode_id="historical")
    assert env.po_reset_evidence["mode"] == "historical_required_goal_reset"
    assert env.po_reset_evidence["neutral_goal_state_sha256"] is None
    assert not env.po_reset_evidence["assignment_invariance_checked"]


def test_wrong_first_choice_at_adapter_deadline_terminates_as_task_failure():
    env = PushTAdapter(FakeNative(), resolution=64, horizon=1)
    _, targets = fixture_family()
    initial = targets[1].copy()
    initial[0] += 25
    env.reset(seed=2, episode_id="wrong-at-deadline", options={"state": initial, "goal_state": targets[0]})
    records = run_free_actions(env, targets=targets, required_target=0, decision_tick=0, commands=[[-1, 0]])
    row = records[-1]
    assert row["native_transition"]["adapter_time_limit"]
    assert row["native_transition"]["truncated"]
    assert row["task_evaluator"]["ending_reason"] == "wrong_first_choice"
    assert row["task_evaluator"]["terminated"] and not row["task_evaluator"]["truncated"]
    assert env.ended
    with pytest.raises(RuntimeError, match="reset"):
        env.step([0, 0])


def test_early_adapter_deadline_without_choice_is_still_rejected():
    env = PushTAdapter(FakeNative(), resolution=64, horizon=1)
    initial, targets = fixture_family()
    env.reset(seed=2, episode_id="early-deadline", options={"state": initial, "goal_state": targets[0]})
    with pytest.raises(ValueError, match="before the registered task deadline"):
        run_free_actions(env, targets=targets, required_target=0, decision_tick=0, commands=[[0, 0], [0, 0]])


def test_backend_truncation_is_rejected_even_with_an_outer_terminal_choice():
    _, targets = fixture_family()
    scored = FirstChoiceEvaluator(targets, required_target=0, decision_tick=0, free_horizon=1).score(
        targets[1], control_tick=1)
    output = SimpleNamespace(trace={"terminated": False, "truncated": True,
                                   "native_truncated": True, "adapter_time_limit": True})
    with pytest.raises(ValueError, match="unexpected native truncation"):
        reconcile_first_choice_ending(output, scored)


def test_native_region_wraps_unwrapped_block_angles_instead_of_raising():
    import numpy as np
    target = np.array([100., 100., 200., 200., 0.1, 0., 0.])
    state = target.copy()
    for turns in (-2, -1, 1, 3):
        state[4] = target[4] + turns * 2 * np.pi  # the same pose after full rotations reported unwrapped
        assert native_region_contains(state, target)
    state[4] = target[4] + 2 * np.pi + np.pi / 4  # a genuine 45-degree error after a full rotation
    assert not native_region_contains(state, target)
    state[4] = -0.05  # just below zero wraps to just below 2*pi: within 20 degrees of 0.1
    assert native_region_contains(state, target)


def test_index_symbol_cues_are_family_invariant_and_land_in_the_panel_halves():
    cues = make_index_symbol_cues((3, 8, 6))
    assert all(cue.shape == (3, 8, 6) and cue.dtype == np.uint8 for cue in cues)
    assert cues[0][:, :4].min() == 255 and not cues[0][:, 4:].any()
    assert cues[1][:, 4:].min() == 255 and not cues[1][:, :4].any()
    scene = np.zeros((3, 8, 6), dtype=np.uint8)
    panel = compose_cue_panel(scene, cues[1], panel_height=4)
    assert not panel[:, :2, :4].any() and panel[:, 2:4, :4].min() == 255
    for shape in ((1, 8, 6), (3, 1, 6)):
        with pytest.raises(ValueError):
            make_index_symbol_cues(shape)


def test_cue_assets_index_symbol_checks_physical_targets_and_requires_the_upward_target_first():
    env = adapter()
    _, targets = fixture_family()
    upward_first = (np.array([80., 80., 256., 200., 0., 0., 0.]), np.array([80., 80., 256., 300., 0., 0., 0.]))
    cues, evidence = cue_assets(env, upward_first, seed=2, identity_prefix="sym", cue_code="index_symbol")
    renders, native = render_target_cues(env, upward_first, seed=2, identity_prefix="ren")
    assert cues[0].shape == renders[0].shape and not np.array_equal(*cues)
    other_family = (upward_first[0] + [0, 0, 20, 0, 0, 0, 0], upward_first[1] + [0, 0, 20, 0, 0, 0, 0])
    again, _ = cue_assets(env, other_family, seed=3, identity_prefix="sym2", cue_code="index_symbol")
    assert all(np.array_equal(a, b) for a, b in zip(cues, again))
    for row, cue, ren in zip(evidence, cues, native):
        assert row["cue_code"] == INDEX_SYMBOL_VERSION and row["target_correspondence"] == INDEX_SYMBOL_CORRESPONDENCE
        assert row["native_target_render_sha256"] == ren["full_resolution_rgb_sha256"] == row["native_goal_asset_sha256"]
        assert row["full_resolution_rgb_sha256"] != row["native_target_render_sha256"]
        assert row["requested_state"] == row["rendered_state"]
    plain, plain_evidence = cue_assets(env, upward_first, seed=2, identity_prefix="ren2")
    assert all(np.array_equal(a, b) for a, b in zip(plain, renders)) and plain_evidence == native
    with pytest.raises(ValueError, match="upward target"):
        cue_assets(env, upward_first[::-1], seed=2, identity_prefix="rev", cue_code="index_symbol")
    with pytest.raises(ValueError, match="unknown cue code"):
        cue_assets(env, upward_first, seed=2, identity_prefix="x", cue_code="colour")
    original = env.env._get_obs
    env.env._get_obs = lambda: original() + [0, 0, 1, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="settling changed"):
        cue_assets(env, upward_first, seed=2, identity_prefix="bad", cue_code="index_symbol")


def test_reveal_prefix_renders_the_authoritative_cue_on_the_decision_frame_and_audits_as_a_pair():
    env = adapter()
    initial, targets = fixture_family()
    contract = POAuditContract(cue_windows=((0, 2), (4, 5)), cue_roi=(0, 64, 0, 64), decision_tick=4, history_observations=5, reveal_at_decision=True)
    plan = make_pair_plan(pair_index=0, family_root=103, cue_root=907, contract=contract)
    cues, _ = render_target_cues(env, targets, seed=plan.family_seed, identity_prefix="cue")
    sides = []
    for side in (0, 1):
        frames, _ = collect_prefix(env, initial_state=initial, targets=targets, cues=cues, contract=contract, plan=plan, side=side,
                                   episode_id=f"reveal-{side}", commands=np.zeros((4, 2)), neutral_goal_state=initial)
        assert [f.cue_value for f in frames] == [plan.cue_values[side][0]] * 2 + [None, None, plan.cue_values[side][1]]
        assert frames[-1].actor["rgb"][:, :64, :64].any() and not frames[2].actor["rgb"][:, :64, :64].any()
        assert plan.cue_values[side][1] == 1 - plan.cue_values[side][0]
        sides.append(frames)
    report = audit_pair(*sides, contract=contract, plan=plan, evaluator_targets=targets)
    assert report["hidden_gap_ticks"] == -1 and report["last_cue_values"] == [plan.cue_values[0][1], plan.cue_values[1][1]]
