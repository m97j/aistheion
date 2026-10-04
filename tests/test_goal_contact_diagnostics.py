import numpy as np
import pytest
import torch
from aistheion.diagnostics.visual_contact import visual_statistics,interval_proxies,window_exposure,proxy_counts
from aistheion.diagnostics.goal_cost import factorial_states,factor_costs


def test_fill_palette_and_pixel_geometry():
    rgb=np.full((3,96,96),255,dtype=np.uint8)
    rgb[:,20:30,30:40]=np.array([143,163,184])[:,None,None]
    x=visual_statistics(rgb,[190,110])["25"]
    assert x["found"] and x["mass"]==100
    assert np.allclose(x["centroid"],[35*512/96,25*512/96])
    assert visual_statistics(np.zeros_like(rgb),[0,0])["25"]["found"] is False


def test_motion_does_not_imply_contact():
    features=[{"found":True,"mass":10,"centroid":[i*2,0],"agent_surface_distance":100} for i in range(5)]
    row=interval_proxies(features)[0]
    assert row["motion"] and not row["near_and_motion"]
    features[2]["found"]=False
    assert not interval_proxies(features)[0]["valid"]


def test_interval_boundaries_and_exposure():
    starts,weights=window_exposure(25,context=16,stride=8,horizon=4)
    assert starts==[0,8] and weights.sum()==26 and len(weights)==22
    assert np.all(weights[8:13]==2) and weights[-1]==0
    assert window_exposure(3)[1].size==0
    assert interval_proxies([])==[]


def test_weighted_counts_do_not_treat_repeated_targets_as_unique():
    rows=[{"valid":True,"near":True,"motion":True,"near_and_motion":True},
          {"valid":True,"near":False,"motion":False,"near_and_motion":False}]
    assert proxy_counts(rows,[3,0])["near_and_motion"]==3
    assert proxy_counts(rows)["intervals"]==2


def test_factorial_changes_only_requested_agent_fields():
    actual=np.arange(7,dtype=float);goal=actual+20
    a,b=factorial_states(actual,goal)
    assert np.array_equal(a[2:5],goal[2:5]) and np.array_equal(a[:2],actual[:2])
    assert np.array_equal(b[2:5],actual[2:5]) and np.array_equal(b[:2],goal[:2])
    assert np.array_equal(actual,np.arange(7))


def test_additive_agent_cost_and_interaction_are_distinct():
    goal=torch.zeros(1,2);block=torch.tensor([[2.,0.]]);agent=torch.tensor([[0.,3.]])
    out=factor_costs(block+agent,block,agent,goal)
    assert out["original_goal"].item()==6.5
    assert out["agent_fixed_scene"].item()==2
    assert out["agent_matched_goal"].item()==2
    assert out["interaction"].item()==0
    cancel=factor_costs(torch.zeros(1,2),block,agent,goal)
    assert cancel["signed_agent_effect"].item()<0
    assert cancel["decomposition_error"].item()==0


@pytest.mark.parametrize("defect",["shape","nonfinite"])
def test_factorial_rejects_invalid_states(defect):
    state=np.zeros(6 if defect=="shape" else 7)
    if defect=="nonfinite":state[0]=np.nan
    with pytest.raises(ValueError):factorial_states(state,np.zeros(7))
