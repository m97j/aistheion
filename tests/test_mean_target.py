import numpy as np
import pytest
import torch
from aistheion.diagnostics.mean_target import mean_decomposition,adamw_reference


def test_offset_and_cross_term():
    y=np.array([[0.,0.],[2.,1.],[3.,4.]])
    p=y+[5.,-2.];a=np.tile([2.,3.],(3,1));t=np.zeros((3,2))
    s=mean_decomposition(p,y,a,t,np.zeros(3))["summary"]
    assert s["endpoint_mean_mse"]==29
    assert s["anchor_mse"]==13
    assert s["cross_term"]==-8
    assert s["displacement_mean_mse"]==34
    assert s["centered_mse"]==0


def test_unequal_groups_and_translation():
    gen=np.random.default_rng(58);p=gen.normal(size=(7,2));y=gen.normal(size=(7,2))
    g=np.array([0,0,1,1,1,1,1]);a=np.zeros_like(p);a[g==1]=[2,3];t=np.zeros_like(p)
    one=mean_decomposition(p,y,a,t,g)
    two=mean_decomposition(p+9,y+9,a+9,t+9,g)
    for key,s in one["groups"].items():
        assert s["displacement_mean_mse"]==pytest.approx(s["endpoint_mean_mse"]+s["anchor_mse"]+s["cross_term"])
        assert s["displacement_mse"]==pytest.approx(s["displacement_mean_mse"]+s["centered_mse"])
    for key,val in one["summary"].items():
        assert val==pytest.approx(two["summary"][key])
        assert val==pytest.approx(np.mean([x[key] for x in one["groups"].values()]))


@pytest.mark.parametrize("bad",["nan","shape","anchor"])
def test_invalid_inputs(bad):
    p=np.zeros((3,2));a=p.copy()
    if bad=="nan":p[0,0]=np.nan
    if bad=="shape":p=np.zeros((3,3))
    if bad=="anchor":a[0]=1
    with pytest.raises(ValueError):mean_decomposition(p,np.zeros((3,2)),a,np.zeros((3,2)),np.zeros(3))


@pytest.mark.parametrize("zero",[False,True])
@pytest.mark.parametrize("history",[0,3])
def test_adamw_actual_and_momentum(zero,history):
    torch.manual_seed(58);p=torch.nn.Parameter(torch.randn(7))
    opt=torch.optim.AdamW([p],lr=3e-5,weight_decay=.01)
    for _ in range(history):
        p.grad=torch.randn_like(p);opt.step()
    p.grad=torch.zeros_like(p) if zero else torch.randn_like(p)
    expected=adamw_reference(p,p.grad,opt.state[p],opt.param_groups[0])
    old=p.detach().clone();opt.step()
    torch.testing.assert_close(p.double(),expected,atol=2e-7,rtol=1e-7)
    if zero and history:assert not torch.equal(old,p)


def test_reject_nonstandard_adam():
    with pytest.raises(ValueError):adamw_reference(torch.ones(1),torch.ones(1),{},{"amsgrad":True})


def test_restore_isolates_optimizer_moments():
    from copy import deepcopy
    from aistheion.diagnostics.mean_target import restore_probe_state
    class Trainer:
        def __init__(self):
            self.p=torch.nn.Parameter(torch.ones(3))
            self.opt=torch.optim.AdamW([self.p],lr=.01)
        def load_state_dict(self,state):
            with torch.no_grad():self.p.copy_(state["p"])
            self.opt.load_state_dict(state["opt"])
        def step(self):
            self.p.grad=torch.tensor([.1,.2,.3]);self.opt.step()
    t=Trainer();t.step()
    state=deepcopy({"p":t.p.detach(),"opt":t.opt.state_dict()})
    moments=deepcopy(state["opt"]["state"])
    restore_probe_state(t,state);t.step();first=t.p.detach().clone()
    restore_probe_state(t,state);t.step()
    assert torch.equal(t.p,first)
    for key,values in moments.items():
        for name,value in values.items():assert torch.equal(value,state["opt"]["state"][key][name])
