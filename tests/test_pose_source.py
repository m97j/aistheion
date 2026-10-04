from pathlib import Path
from copy import deepcopy
import json
import numpy as np
import pytest
from aistheion.diagnostics.pose_source import (
    evaluator_pose, evaluator_contact_command, validate_pose_source_contract)
from aistheion.control.contact_push import contact_command_from_poses

ROOT=Path(__file__).resolve().parents[1]

def configs():
    read=lambda name:json.loads((ROOT/"configs/evaluation"/name).read_text(encoding="utf-8"))
    return read("pose_source_v1.json"),read("contact_control_v1.json")

@pytest.mark.parametrize("angle", [0., np.pi/2, -np.pi/3, 3*np.pi])
def test_native_pose_mapping_and_rotation(angle):
    st=np.array([100.,120.,230.,240.,angle,9.,10.])
    out=evaluator_pose(st,access="evaluator_only")
    np.testing.assert_array_equal(out["origin"],[230,240])
    np.testing.assert_allclose(out["rotation"].T@out["rotation"],np.eye(2),atol=1e-15)
    np.testing.assert_allclose(out["rotation"]@[1,0],[np.cos(angle),np.sin(angle)])
    out["origin"][:]=0
    np.testing.assert_array_equal(st[2:4],[230,240])

@pytest.mark.parametrize("access", ["actor", "public", None])
def test_actor_cannot_use_privileged_entrypoint(access):
    with pytest.raises(ValueError):
        evaluator_pose(np.zeros(7),access=access)

@pytest.mark.parametrize("state", [np.zeros(6),np.ones((1,7)),[0,0,0,0,float("nan"),0,0],["0"]*7])
def test_invalid_evaluator_state_rejected(state):
    with pytest.raises(ValueError):
        evaluator_pose(state,access="evaluator_only")

def test_exact_source_uses_same_control_core_without_modifying_inputs():
    c,_=configs()
    state=np.array([256.,180.,256.,220.,0.,0.,0.])
    goal=state.copy();goal[3]=270
    original=state.copy();old_settings=deepcopy(c["settings"])
    cmd,trace=evaluator_contact_command(state,goal,state[[0,1,5,6]],c["settings"],access="evaluator_only")
    expected,other=contact_command_from_poses(
        dict(origin=np.array([256.,220.]),rotation=np.eye(2),angle=0.),
        dict(origin=np.array([256.,270.]),rotation=np.eye(2),angle=0.),
        np.array([256.,180.,0.,0.]),c["settings"])
    np.testing.assert_array_equal(cmd,expected);assert trace==other
    np.testing.assert_array_equal(state,original);assert c["settings"]==old_settings

@pytest.mark.parametrize("key", ["horizon","settings","criteria","budget"])
def test_unregistered_nonpose_treatment_rejected(key):
    c,p=configs()
    if key=="horizon":c[key]+=1
    else:c[key]={}
    with pytest.raises(ValueError):validate_pose_source_contract(c,p)

@pytest.mark.parametrize("flag", ["scientific_admission","deployable_baseline"])
def test_diagnostic_cannot_become_admitted_baseline(flag):
    c,p=configs();c[flag]=True
    with pytest.raises(ValueError):validate_pose_source_contract(c,p)

def test_parent_contract_is_unchanged():
    c,p=configs();assert validate_pose_source_contract(c,p)==c
