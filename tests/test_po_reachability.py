"""Fail-closed checks for physical witness construction and paired replay."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from aistheion.environments.po_reachability import (
    _audit_same_free_trajectory, candidate_recipe, hidden_physics_probe,
    waypoint_command, canonical_hash, validate_constructed_family,
)


def paired_rows():
    transition = dict(command=[.1, 0.], applied_command=[.1, 0.],
                      proprio_before=[0., 0., 0., 0.], proprio_after=[1., 0., 0., 0.],
                      rgb_before_sha256="a", rgb_after_sha256="b", time_before=0., time_after=.1)
    left = [dict(native_transition=transition, native_evaluator=dict(state=[1.] * 7),
                 hidden_physics=dict(block_velocity=[0., 0.]),
                 task_evaluator=dict(success=True, failure=False, entered_target=0))]
    right = copy.deepcopy(left)
    right[0]["task_evaluator"].update(success=False, failure=True)
    return left, right


def test_goal_assignment_may_change_score_but_not_observation_or_physics():
    left, right = paired_rows()
    result = _audit_same_free_trajectory(left, right)
    assert result["paired_successes"] == 1 and result["same_probed_hidden_dynamics"]


@pytest.mark.parametrize("field", ["hidden_velocity", "rgb", "state", "action", "early_stop", "both_success"])
def test_paired_route_rejects_hidden_goal_shortcuts_and_unequal_rollouts(field):
    left, right = paired_rows()
    if field == "hidden_velocity":
        right[0]["hidden_physics"]["block_velocity"][0] = .001
    elif field == "rgb":
        right[0]["native_transition"]["rgb_after_sha256"] = "goal-overlay"
    elif field == "state":
        right[0]["native_evaluator"]["state"][2] += .001
    elif field == "action":
        right[0]["native_transition"]["applied_command"][0] += .001
    elif field == "early_stop":
        right.append(copy.deepcopy(right[0]))
    else:
        right[0]["task_evaluator"].update(success=True, failure=False)
    with pytest.raises(ValueError):
        _audit_same_free_trajectory(left, right)


def test_controller_uses_bounded_proprioception_target_not_hidden_block_state():
    action = waypoint_command(np.array([100., 100., 0., 0.]), np.array([500., -50.]))
    np.testing.assert_array_equal(action, [.5, -.5])
    for bad in ([0., 0.], [0., 0., 0., float("nan")], [0.] * 7):
        with pytest.raises(ValueError):
            waypoint_command(np.asarray(bad), np.zeros(2))


def test_candidate_envelope_rejects_routes_not_physically_inspected():
    for kwargs in ({"block_x": 100.}, {"block_y": 300.}, {"ticks_per_waypoint": 1},
                   {"block_y": float("nan")}):
        with pytest.raises(ValueError):
            candidate_recipe(**kwargs)


def test_extended_envelope_keeps_waypoints_inside_the_canvas_margin_and_marks_the_recipe():
    from aistheion.environments.po_reachability import ENVELOPES
    assert "envelope" not in candidate_recipe()  # the inspected recipe identity is unchanged
    (x_low, x_high), (y_low, y_high) = ENVELOPES["extended"]
    for x in (x_low, x_high):
        for y in (y_low, y_high):
            recipe = candidate_recipe(block_x=x, block_y=y, envelope="extended")
            assert recipe["envelope"] == "extended"
            points = [p for route in recipe["routes"] for p in route] + [recipe["initial_state"][:2], recipe["initial_state"][2:4]]
            assert all(20 <= v <= 492 for point in points for v in point)
    with pytest.raises(ValueError):
        candidate_recipe(block_x=100., block_y=250., envelope="extended")
    with pytest.raises(ValueError):
        candidate_recipe(block_x=200., block_y=250.)  # outside the inspected box
    with pytest.raises(ValueError):
        candidate_recipe(envelope="unknown")


def test_native_kinematic_infinity_is_tagged_but_dynamic_nan_is_rejected():
    body = SimpleNamespace(position=(0., 0.), angle=0., velocity=(0., 0.),
        angular_velocity=0., force=(0., 0.), torque=0., center_of_gravity=(0., 0.),
        mass=float("inf"), moment=float("inf"), body_type=1, KINEMATIC=1, STATIC=2)
    adapter = SimpleNamespace(env=SimpleNamespace(agent=body, block=copy.deepcopy(body)))
    result = hidden_physics_probe(adapter)
    assert result["agent"]["mass_moment"] == ["positive_infinity", "positive_infinity"]
    body.velocity = (float("nan"), 0.)
    with pytest.raises(ValueError, match="nonfinite"):
        hidden_physics_probe(adapter)


def construction_fixture():
    """Synthetic metadata exercises rejection, not physical reachability."""
    recipe = candidate_recipe(ticks_per_waypoint=16)
    targets, commands, discovery = [], [], []
    for index, delta in enumerate((-70., 90.)):
        target = np.asarray(recipe["initial_state"]).copy()
        target[2:4] += [0., delta]
        route = [[0., 0.]] * (len(recipe["routes"][index]) * 16)
        rows = [dict(native_transition=dict(applied_command=command),
                     native_evaluator=dict(state=target.tolist())) for command in route]
        targets.append(target.tolist())
        commands.append(route)
        discovery.append(dict(status="passed", route_index=index, commands_sha256=canonical_hash(route),
            records=rows, final_observed_state=target.tolist(), block_displacement=abs(delta)))
    return dict(recipe=recipe, seed=123, targets=targets, commands=commands,
                discovery=discovery, target_sha256=canonical_hash(targets))


def test_construction_integrity_accepts_consistent_metadata_without_claiming_physics():
    family = construction_fixture()
    assert validate_constructed_family(family, expected_recipe=family["recipe"], expected_seed=123) is family


@pytest.mark.parametrize("mutation", ["missing_route", "command_hash", "applied_command", "endpoint",
                                      "seed", "missing_transition", "agent_only", "empty_targets"])
def test_construction_replay_rejects_incomplete_or_substituted_evidence(mutation):
    family = construction_fixture()
    recipe = copy.deepcopy(family["recipe"])
    if mutation == "missing_route":
        family["commands"].pop()
    elif mutation == "command_hash":
        family["commands"][0][0] = [.1, 0.]
    elif mutation == "applied_command":
        family["discovery"][0]["records"][0]["native_transition"]["applied_command"] = [.1, 0.]
    elif mutation == "endpoint":
        family["discovery"][0]["final_observed_state"] = [1.] * 7
    elif mutation == "seed":
        family["seed"] = 124
    elif mutation == "missing_transition":
        family["discovery"][0]["records"].pop()
    elif mutation == "agent_only":
        family["discovery"][0]["block_displacement"] = 0.
    else:
        family["targets"] = []
    with pytest.raises(ValueError):
        validate_constructed_family(family, expected_recipe=recipe, expected_seed=123)
