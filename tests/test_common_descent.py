import numpy as np
import pytest
import torch
from copy import deepcopy
from aistheion.training.common_descent import common_direction,common_acceptance,common_trial
from aistheion.training.projected_step import propose
from test_projected_step import Tiny,equal

def test_orthogonal_three():
 u,c=common_direction(np.eye(3));np.testing.assert_allclose(u,-np.ones(3)/np.sqrt(3),atol=1e-12)
 np.testing.assert_allclose(c["weights"],np.ones(3)/3,atol=1e-12)
 assert c["feasible"] and c["optimal_unit_margin"]==pytest.approx(1/np.sqrt(3))

@pytest.mark.parametrize("g",[
 [[1.,0],[-1,0],[0,1]],[[0.,0],[0,1],[1,0]],[[1,0],[-.5,1],[-.5,-1]]])
def test_stationary_is_not_descent(g):
 u,c=common_direction(g);assert not c["feasible"]
 assert c["status"]=="stationary_within_tolerance"
 np.testing.assert_array_equal(u,np.zeros(2))

def test_duplicate_rows():
 u,c=common_direction([[1.,0],[1,0],[1,0]])
 np.testing.assert_allclose(u,[-1,0],atol=1e-12);assert c["optimal_unit_margin"]==pytest.approx(1)

@pytest.mark.parametrize("seed",range(6))
def test_kkt_and_unit_ball_margin_bound(seed):
 rng=np.random.default_rng(seed);g=rng.normal(size=(3,8))
 u,c=common_direction(g);A=g/np.linalg.norm(g,axis=1)[:,None];w=np.array(c["weights"])
 assert w.min()>=0 and w.sum()==pytest.approx(1)
 assert min(A@(w@A))>=c["squared_hull_norm"]-1e-10
 assert min(-A@u)==pytest.approx(c["optimal_unit_margin"])
 # Every unit-ball candidate's minimum descent is bounded by the optimum.
 for _ in range(30):
  q=rng.normal(size=8);q/=np.linalg.norm(q)
  assert min(-A@q)<=c["optimal_unit_margin"]+1e-10
 u2,c2=common_direction(g*np.array([[.1],[10],[3]]))
 np.testing.assert_allclose(u,u2,atol=1e-9)

def test_small_positive_margin_has_distinct_status():
 u,c=common_direction([[1.,0],[-1,.001]])
 assert 0<c["optimal_unit_margin"]<.01
 assert c["status"]=="margin_below_required"

@pytest.mark.parametrize("x",[0,-1,1.1,float("nan")])
def test_invalid_margin(x):
 with pytest.raises(ValueError):common_direction(np.eye(3),x)

def test_invalid_gradient():
 with pytest.raises(ValueError):common_direction([[float("nan")]])

def values(t,guard=False):
 x=float(t.model.weight.detach().square())
 return {"native":{"centered_mse":x,"endpoint_mean_mse":x,"displacement_mean_mse":x,
         "latent_mse":2-x if guard else 1,"proprio_mse":1},
         "source":{"latent_mse":1,"proprio_mse":1}}

def test_realized_common_progress_commits_once():
 t=Tiny();s=t.state_dict();before,after,d,_=propose(t)
 r=common_trial(t,before,after,d,float(d.norm()),[1,.5],lambda:values(t))
 assert r["accepted"] and t.step==1 and equal(before,s)
 assert equal(t.opt.state_dict(),after["optimizer"]) and torch.equal(t.gen.get_state(),after["gen"])

@pytest.mark.parametrize("mode",["zero","budget","guard","exception"])
def test_all_state_rollback(mode):
 t=Tiny();t.update();before,after,d,_=propose(t);count=[0]
 def measure():
  count[0]+=1
  if mode=="exception" and count[0]>1:raise RuntimeError("failure")
  return values(t,guard=mode=="guard")
 radius=float(d.norm())
 if mode=="zero":d=torch.zeros_like(d)
 if mode=="budget":d=4*d
 if mode=="exception":
  with pytest.raises(RuntimeError):common_trial(t,before,after,d,radius,[1,.5],measure)
 else:
  result=common_trial(t,before,after,d,radius,[1,.5],measure);assert not result["accepted"]
 assert equal(t.state_dict(),before)

def test_nonincrease_is_not_strict_improvement():
 t=Tiny();m=values(t);n=deepcopy(m);n["native"]["centered_mse"]-=.01
 assert not all(common_acceptance(m,n,.1,.1).values())

