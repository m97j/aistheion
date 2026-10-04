from copy import deepcopy
import numpy as np
import pytest
import torch
from aistheion.training.projected_step import project_increment,guarded_trial,propose,fit_acceptance

@pytest.mark.parametrize("g,v,expected",[
 ([[1.,0],[0,1]],[1,2],[0,0]),([[1.,0],[0,1]],[-1,2],[-1,0]),
 ([[1.,0],[1,0]],[2,3],[0,3]),([[1.,0],[-1,0]],[2,3],[0,3]),
 ([[0.,0],[0,0]],[2,3],[2,3]),([[1.,0],[0,1]],[-2,-3],[-2,-3])])
def test_known_cones(g,v,expected):
 d,r=project_increment(v,g);np.testing.assert_allclose(d,expected,atol=1e-12)
 assert r["stationarity_norm"]<1e-12

@pytest.mark.parametrize("seed",range(5))
def test_random_projection_kkt_and_scaling(seed):
 rng=np.random.default_rng(seed);g=rng.normal(size=(2,7));v=rng.normal(size=7)
 d,r=project_increment(v,g);a=g/np.linalg.norm(g,axis=1)[:,None];lam=np.array(r["multipliers"])
 assert max(a@d)<1e-9 and min(lam)>-1e-9
 np.testing.assert_allclose(d-v+a.T@lam,0,atol=1e-9)
 assert np.linalg.norm(d)<=np.linalg.norm(v)+1e-9
 d2,_=project_increment(v,g*np.array([[.01],[100.]]))
 np.testing.assert_allclose(d,d2,atol=1e-9)

def test_nonfinite_rejected():
 with pytest.raises(ValueError):project_increment([float("nan"),1],[[1,0]])

class Tiny:
 def __init__(self):
  self.model=torch.nn.Linear(1,1,bias=False)
  with torch.no_grad():self.model.weight.fill_(1)
  self.opt=torch.optim.AdamW(self.model.parameters(),lr=.1)
  self.step=0;self.gen=torch.Generator().manual_seed(59)
 def state_dict(self):
  return deepcopy({"model":self.model.state_dict(),"optimizer":self.opt.state_dict(),
     "step":self.step,"gen":self.gen.get_state(),"rng":torch.get_rng_state()})
 def load_state_dict(self,s):
  self.model.load_state_dict(s["model"]);self.opt.load_state_dict(s["optimizer"])
  self.step=s["step"];self.gen.set_state(s["gen"]);torch.set_rng_state(s["rng"])
 def update(self):
  self.opt.zero_grad();self.model.weight.square().sum().backward();self.opt.step()
  torch.rand(1,generator=self.gen);self.step+=1;return {"step":self.step}

def equal(a,b):
 if torch.is_tensor(a):return torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b

def metrics(t,fail=False):
 v=float(t.model.weight.detach().square())
 return {"native":{"centered_mse":v,"endpoint_mean_mse":1 if not fail else 2-v,
   "displacement_mean_mse":1,"latent_mse":1,"proprio_mse":1},"source":{"latent_mse":1,"proprio_mse":1}}

def test_accept_commit_and_origin_snapshot_immutable():
 t=Tiny();s=t.state_dict();before,after,d,tr=propose(t)
 assert equal(s,t.state_dict())
 result=guarded_trial(t,before,after,d,float(d.norm()),[1,.5],lambda:metrics(t))
 assert result["accepted"] and t.step==1
 assert equal(before,s) and equal(t.opt.state_dict(),after["optimizer"])
 assert torch.equal(t.gen.get_state(),after["gen"])
 assert not torch.equal(t.model.weight,s["model"]["weight"])

@pytest.mark.parametrize("mode",["reject","zero","exception"])
def test_rejection_zero_and_exception_restore_all(mode):
 t=Tiny();t.update();s=t.state_dict();before,after,d,_=propose(t)
 count=[0]
 def measure():
  count[0]+=1
  if mode=="exception" and count[0]>1:raise RuntimeError("failure")
  return metrics(t,fail=mode=="reject")
 if mode=="zero":d=torch.zeros_like(d)
 if mode=="exception":
  with pytest.raises(RuntimeError):guarded_trial(t,before,after,d,.1,[1,.5],measure)
 else:
  r=guarded_trial(t,before,after,d,.1,[1,.5],measure);assert not r["accepted"]
 assert equal(t.state_dict(),s) and equal(before,s)

def test_progress_floor_is_required():
 m={"native":{"centered_mse":1,"endpoint_mean_mse":1,"displacement_mean_mse":1,"latent_mse":1,"proprio_mse":1},
    "source":{"latent_mse":1,"proprio_mse":1}}
 assert not all(fit_acceptance(m,deepcopy(m),1,1).values())

