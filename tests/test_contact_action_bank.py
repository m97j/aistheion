import copy
import numpy as np
import pytest
from aistheion.diagnostics.contact_action_bank import (
    contact_cases, programs, contract, validate_contract, command,
    endpoint_metrics, summarize_pair)


def test_paired_goal_agent_and_programs_do_not_use_motion_sign():
    cs=contact_cases()
    for a,b in zip(cs[::2],cs[1::2]):
        assert a["state"][:2] == b["state"][:2]
        assert a["goal_state"] == b["goal_state"]
        prop=np.array([*a["state"][:2],0.,0.])
        for p in programs():
            for tick in range(24):
                np.testing.assert_array_equal(command(a,p,prop,tick),command(b,p,prop,tick))


def test_wait_never_moves_before_reveal_and_commands_are_bounded():
    c=contact_cases()[0];prop=np.array([*c["state"][:2],0.,0.])
    for p in programs():
        for tick in range(24):
            x=command(c,p,prop,tick)
            assert x.dtype==np.float32 and np.max(abs(x))<=np.float32(.4)
            if p["start"] is None or tick<p["start"]:
                np.testing.assert_array_equal(x,[0,0])


def test_cost_wraps_angle_and_uses_block_not_agent():
    c=contact_cases()[0];s=np.array(c["goal_state"])
    s[:2]=999;s[4]+=2*np.pi
    m=endpoint_metrics(s,c)
    assert m["cost"]==pytest.approx(0,abs=1e-12) and m["success"]


def test_different_bad_actions_cannot_pass_competence():
    x=np.full((2,7),100.);x[0,1]=30;x[1,2]=30
    r=summarize_pair(x,np.zeros((2,7),bool),True)
    assert r["different_best"] and not r["bounded_action_conflict"]


def test_common_success_and_low_regret_prevent_conflict():
    x=np.array([[100,10,30,12,40,40,40],[100,30,10,12,40,40,40]])
    r=summarize_pair(x,np.ones((2,7),bool),True)
    assert r["common_index"]==3 and r["common_max_regret"]==2
    assert not r["bounded_action_conflict"]


def test_good_waiting_blocks_narrow_screen():
    x=np.array([[100,10,40,40,11,40,40],[100,40,10,40,40,11,40]])
    r=summarize_pair(x,np.ones((2,7),bool),True)
    assert r["bounded_action_conflict"] and r["waiting_comparable"]
    assert not r["narrow_screen_passed"]


def test_unmatched_input_blocks_positive_screen():
    x=np.array([[100,10,40,40,40,40,40],[100,40,10,40,40,40,40]])
    r=summarize_pair(x,np.ones((2,7),bool),False)
    assert not r["bounded_action_conflict"] and not r["narrow_screen_passed"]


@pytest.mark.parametrize("key",list(contract()))
def test_contract_drift_rejected(key):
    c=copy.deepcopy(contract());validate_contract(c);c[key]=None
    with pytest.raises(ValueError):validate_contract(c)


@pytest.mark.parametrize("p",[[1,2],[1,2,0,float("nan")],["1","2","0","0"]])
def test_bad_proprio_rejected(p):
    with pytest.raises(ValueError):command(contact_cases()[0],programs()[1],p,2)
