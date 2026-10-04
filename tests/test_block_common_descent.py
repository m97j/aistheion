import numpy as np
import pytest
import torch
from copy import deepcopy
from aistheion.training.block_common_descent import block_direction,block_acceptance,block_trial
from aistheion.training.common_descent import common_direction
from aistheion.training.projected_step import propose
from test_common_descent import values
from test_projected_step import Tiny,equal


def test_twelve_orthogonal_constraints():
    u,c=block_direction(np.eye(12))
    np.testing.assert_allclose(u,-np.ones(12)/np.sqrt(12),atol=1e-10)
    assert c["faces_examined"]==4095 and c["feasible"]
    assert c["margin_lower"]==pytest.approx(1/np.sqrt(12))


@pytest.mark.parametrize("g",[np.tile([[1.,0]],(12,1)),np.r_[np.eye(2),-np.eye(2)],np.zeros((12,3))])
def test_redundancy_opposition_and_zero(g):
    u,c=block_direction(g)
    assert c["certificate_gap"]<1e-6
    assert c["feasible"]==(np.all(g[:,0]==1))
    if not c["feasible"]:assert c["status"]=="stationary_within_tolerance"


@pytest.mark.parametrize("seed",range(3))
def test_scaling_order_and_unit_ball_duality(seed):
    rng=np.random.default_rng(seed);g=rng.normal(size=(12,20))
    u,c=block_direction(g);u2,c2=block_direction((g*np.exp(rng.normal(size=(12,1))))[::-1])
    np.testing.assert_allclose(u,u2,atol=2e-7)
    A=g/np.linalg.norm(g,axis=1)[:,None]
    for _ in range(10):
        q=rng.normal(size=20);q/=np.linalg.norm(q)
        assert min(-A@q)<=c["margin_upper"]+1e-10
    assert c["margin_lower"]<=c["margin_upper"]+1e-10


def test_three_objective_compatibility_and_small_margin():
    g=np.array([[1.,0],[-1,.001],[0,1]])
    u,c=block_direction(g);old,co=common_direction(g)
    np.testing.assert_allclose(u,old,atol=1e-8)
    assert c["status"]=="margin_below_required" and 0<c["margin_upper"]<.01


@pytest.mark.parametrize("g",[[],np.zeros((13,2)),[[float("nan")]],np.zeros((1,0))])
def test_invalid_gradients(g):
    with pytest.raises(ValueError):block_direction(g)


def block_values(t,fail=False):
    out={k:values(t) for k in ("fit","block0","block1","block2","block3")}
    if fail:out["block2"]=values(t,guard=True)
    return out


def test_average_success_cannot_hide_one_failing_block():
    t=Tiny();m=block_values(t);n=deepcopy(m)
    for role in n:
        for key in ("centered_mse","endpoint_mean_mse","displacement_mean_mse"):n[role]["native"][key]-=.1
    n["block2"]["native"]["endpoint_mean_mse"]+=.2
    checks=block_acceptance(m,n,.1,.1)
    assert all(checks["fit"].values()) and not all(checks["block2"].values())


def test_accepted_transaction_retains_raw_optimizer_state():
    t=Tiny();before,proposal,d,_=propose(t)
    result=block_trial(t,before,proposal,d,float(d.norm()),[1,.5],lambda:block_values(t))
    assert result["accepted"] and t.step==1
    assert equal(t.opt.state_dict(),proposal["optimizer"]) and equal(t.gen.get_state(),proposal["gen"])


@pytest.mark.parametrize("mode",["guard","exception","missing","zero","budget"])
def test_full_state_rollback(mode):
    t=Tiny();t.update();before,proposal,d,_=propose(t);count=[0]
    def measure():
        count[0]+=1
        if mode=="exception" and count[0]>1:raise RuntimeError("injected")
        v=block_values(t,fail=mode=="guard")
        if mode=="missing":v.pop("block3")
        return v
    radius=float(d.norm())
    if mode=="zero":d=torch.zeros_like(d)
    if mode=="budget":d=4*d
    if mode in ("exception","missing"):
        with pytest.raises((RuntimeError,ValueError)):block_trial(t,before,proposal,d,radius,[1,.5],measure)
    else:
        result=block_trial(t,before,proposal,d,radius,[1,.5],measure)
        assert not result["accepted"]
    assert equal(t.state_dict(),before)
