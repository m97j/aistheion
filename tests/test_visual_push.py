import inspect
import json

import numpy as np
import pytest

from aistheion.control.visual_push import (
    block_pixels, visual_push_command, contact_cases,
)


def frame(x=32, y=30):
    rgb = np.full((3, 96, 96), 255, dtype=np.uint8)
    rgb[:, y:y+15, x:x+15] = np.array([119,136,153])[:,None,None]
    return rgb


def test_color_locator_coordinate_scale_and_absent_render():
    assert np.allclose(block_pixels(frame()).mean(0), [39.5*512/96,37.5*512/96])
    assert block_pixels(np.zeros((3,96,96),dtype=np.uint8)) is None


def test_feedback_changes_with_observation_and_goal():
    prop = np.array([210.,130.,0.,0.])
    forward, _ = visual_push_command(frame(), prop, frame(y=40))
    reverse, _ = visual_push_command(frame(y=40), np.array([210.,330.,0.,0.]), frame())
    assert forward[1] > 0 and reverse[1] < 0
    still, report = visual_push_command(frame(), prop, frame())
    assert np.array_equal(still,[0,0]) and report["status"] == "visual_goal_reached"


def test_no_visibility_fails_closed():
    action, report = visual_push_command(np.zeros((3,96,96),dtype=np.uint8),
                                        np.array([200,200,0,0]),frame())
    assert np.array_equal(action,[0,0])
    assert report["status"] == "missing_visual_block"


def test_no_descriptor_or_evaluator_parameter():
    assert list(inspect.signature(visual_push_command).parameters) == ["rgb","proprio","goal_rgb"]
    with pytest.raises(TypeError):
        visual_push_command(frame(),np.zeros(4),frame(),evaluator={"state":0})


@pytest.mark.parametrize("prop", [[0,0], [0,0,0,float("nan")]])
def test_invalid_proprio_rejected(prop):
    with pytest.raises(ValueError):
        visual_push_command(frame(),prop,frame())


def test_malformed_rgb_rejected():
    with pytest.raises(ValueError):
        block_pixels(np.zeros((96,96,3),dtype=np.uint8))


def test_target_bound_and_input_immutability():
    rgb, goal, prop = frame(),frame(x=60,y=50),np.array([10.,10.,0.,0.])
    copies=[x.copy() for x in (rgb,goal,prop)]
    action,_ = visual_push_command(rgb,prop,goal)
    assert action.shape==(2,) and np.isfinite(action).all() and max(abs(action)) <= .4+1e-7
    for a,b in zip((rgb,goal,prop),copies): assert np.array_equal(a,b)


def test_case_split_disjoint_and_deterministic():
    a,b=contact_cases(),contact_cases()
    assert json.loads(json.dumps(a)) == a
    assert a==b and len(a)==24 and len({x["id"] for x in a})==24
    assert {x["family"] for x in a}=={f"diagonal-{i}" for i in range(4)}
    assert sum(x["prefix_ticks"]==2 for x in a)==12
    assert all(x["split"]=="reserved_developer" for x in a)
    assert len({tuple(x["pair"]["start_state"]) for x in a})==24
