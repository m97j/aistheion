from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
from aistheion.diagnostics.native_feasibility import (
    program_bank, waypoints, tracking_command, endpoint, select_candidate, validate_contract)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("angle", [0., np.pi/2, -np.pi/3, 2*np.pi])
def test_static_geometry_is_rotation_equivariant_and_keeps_lateral_residual(angle):
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    state = np.array([200., 170., 220., 220., angle, 0., 0.])
    goal = state.copy(); goal[2:4] += rotation @ [16., 60.]
    old = state.copy()
    targets = waypoints(state, goal, program_bank()[1], access="evaluator_only")
    np.testing.assert_allclose(rotation.T@(targets["rear"]-state[2:4]), [0, -25], atol=1e-12)
    np.testing.assert_allclose(rotation.T@(targets["terminal"]-state[2:4]), [0, 41], atol=1e-12)
    assert targets["ignored_lateral_goal_offset"] == pytest.approx(16)
    np.testing.assert_array_equal(state, old)


@pytest.mark.parametrize("access", ["actor", None, ""])
def test_privilege_marker_is_required(access):
    with pytest.raises(ValueError):
        waypoints(np.zeros(7), np.zeros(7), program_bank()[1], access=access)


@pytest.mark.parametrize("value", [np.zeros(6), np.ones((1,7)), [float("nan")]*7, ["0"]*7])
def test_nonfinite_or_nonnumeric_pose_rejected(value):
    with pytest.raises(ValueError):
        waypoints(value, np.zeros(7), program_bank()[1], access="evaluator_only")


@pytest.mark.parametrize("program", program_bank())
def test_common_hold_stage_boundary_and_commands_are_bounded(program):
    targets = dict(rear=np.array([-999., 999.]), terminal=np.array([999., -999.]))
    prop = np.array([250., 250., 0., 0.]); original=prop.copy()
    command, target = tracking_command(program, targets, prop, 0)
    np.testing.assert_array_equal(command, [0, 0])
    if program["id"] != "hold":
        command, target = tracking_command(program, targets, prop, program["approach_ticks"])
        np.testing.assert_array_equal(command, np.array([-.4,.4],np.float32))
        np.testing.assert_array_equal(target, targets["rear"])
        command, target = tracking_command(program, targets, prop, program["approach_ticks"]+1)
        np.testing.assert_array_equal(command, np.array([.4,-.4],np.float32))
        np.testing.assert_array_equal(target, targets["terminal"])
    else:
        np.testing.assert_array_equal(tracking_command(program, targets, prop, 23)[0], [0,0])
    np.testing.assert_array_equal(prop, original)


def records():
    return [dict(program=p["id"], distance=21., angle_error=0., success=False) for p in program_bank()]


def test_success_priority_deterministic_ties_and_no_omitted_candidates():
    rows=records()
    rows[3].update(distance=19., angle_error=.3, success=True)
    rows[5].update(distance=19., angle_error=.3, success=True)
    assert select_candidate(rows)==3
    assert select_candidate(records())==0
    with pytest.raises(ValueError): select_candidate(rows[:-1])
    with pytest.raises(ValueError): select_candidate(list(reversed(rows)))


@pytest.mark.parametrize("change", [
    dict(distance=float("nan")), dict(distance=-1), dict(angle_error=4), dict(success=True)])
def test_selector_rejects_invalid_scores(change):
    rows=records();rows[0].update(change)
    with pytest.raises(ValueError): select_candidate(rows)


@pytest.mark.parametrize("distance,angle,success", [(19.,0.,True),(20.,0.,False),(0.,.4,False),(0.,2*np.pi,True)])
def test_original_strict_endpoint_and_wrapped_angle(distance,angle,success):
    state=np.zeros(7);goal=np.zeros(7)
    state[2]=distance;state[4]=angle
    assert endpoint(state,goal)["success"] is success


def test_bank_is_not_shared_mutable_state():
    bank=program_bank();bank[1]["approach_ticks"]=23
    assert program_bank()[1]["approach_ticks"]==2


@pytest.mark.parametrize("field", ["horizon","programs","access","max_delta","endpoint","budget","scientific_admission"])
def test_frozen_contract_rejects_drift(field):
    read=lambda path:json.loads((ROOT/path).read_text(encoding="utf-8"))
    config=read("configs/evaluation/native_feasibility_v1.json")
    parent=read(config["parent_config"])
    validate_contract(config,parent)
    bad=deepcopy(config);bad[field]=None
    with pytest.raises(ValueError):validate_contract(bad,parent)


@pytest.mark.parametrize("tick", [-1,24,True,1.5])
def test_invalid_control_tick_rejected(tick):
    with pytest.raises(ValueError):
        tracking_command(program_bank()[0],{},np.zeros(4),tick)
