from itertools import combinations
from copy import deepcopy
import pytest
import torch
from test_candidate_centered_h4 import sample
from aistheion.training.mean_control_h4 import slot_mean_loss,MeanControlledH4Trainer
from aistheion.training.diverse_h4 import corrected_slot_loss,DiverseH4Trainer
from aistheion.training.block_dynamics import module_hash


@pytest.mark.parametrize("m",[2,3,4])
def test_finite_population_mean_value_gradient_and_detached_labels(m):
    p=torch.tensor([[1.,2.],[4.,-2.],[8.,6.],[-3.,1.]],requires_grad=True)
    y=torch.arange(8.).reshape(4,2).requires_grad_(True)
    full=((p-y.detach()).mean(0)/256).square().mean()
    values=[]
    for ids in combinations(range(4),m):
        values.append(slot_mean_loss(p[list(ids)],y[list(ids)],torch.zeros(m,dtype=torch.long),
                      torch.tensor([4]),torch.ones(m,dtype=torch.bool)))
    estimate=torch.stack(values).mean()
    assert torch.allclose(full,estimate,atol=1e-10)
    assert torch.allclose(torch.autograd.grad(full,p,retain_graph=True)[0],
                          torch.autograd.grad(estimate,p,retain_graph=True)[0],atol=1e-10)
    assert torch.autograd.grad(estimate,y,allow_unused=True)[0] is None


@pytest.mark.parametrize("N",[48,49])
@pytest.mark.parametrize("beta",[0.,.5,100.])
def test_combined_loss_nonnegative_and_weighted_endpoint_identity(N,beta):
    torch.manual_seed(57);p=torch.randn(7,2,requires_grad=True);y=torch.randn(7,2)
    args=(p,y,torch.zeros(7,dtype=torch.long),torch.tensor([N]),torch.ones(7,dtype=torch.bool))
    c=corrected_slot_loss(*args);m=slot_mean_loss(*args)
    direct=((p-y)/256).square().mean()
    joint=100*c+beta*m;rewrite=beta*direct+(100-beta)*c
    assert joint>=0 and torch.allclose(joint,rewrite,atol=1e-9)
    assert torch.allclose(torch.autograd.grad(joint,p,retain_graph=True)[0],
                          torch.autograd.grad(rewrite,p)[0],atol=1e-9)


def test_negative_mean_draw_is_not_clamped_and_padding_ignored():
    p=torch.tensor([[-1.,0.],[1.,0.],[float("nan"),0.]],requires_grad=True)
    y=torch.zeros_like(p)
    value=slot_mean_loss(p,y,torch.zeros(3,dtype=torch.long),torch.tensor([49]),torch.tensor([True,True,False]))
    assert value<0
    value.backward()
    assert torch.equal(p.grad[2],torch.zeros(2)) and torch.isfinite(p.grad).all()


def test_zero_mean_weight_reproduces_T56_control_exactly():
    m,h,s,n=sample()
    a=DiverseH4Trainer(deepcopy(m),h,s,n,seed=5114,weight=100,identity="test",candidates=2)
    b=MeanControlledH4Trainer(deepcopy(m),h,s,n,seed=5114,mean_weight=0,identity="test",candidates=2)
    for _ in range(3):
        x,y=a.update(),b.update()
        assert all(x[k]==y[k] for k in x)
        assert module_hash(a.model)==module_hash(b.model)


@pytest.mark.parametrize("beta",[0.,1.])
def test_recovery_binds_mean_coefficient(beta):
    m,h,s,n=sample()
    def make(w=beta):return MeanControlledH4Trainer(deepcopy(m),h,s,n,seed=1,mean_weight=w,identity="test",candidates=2)
    a=make();a.update();state=a.state_dict();expected=a.update()
    b=make();b.load_state_dict(state)
    assert b.update()==expected and module_hash(a.model)==module_hash(b.model)
    with pytest.raises(ValueError):make(2).load_state_dict(state)


@pytest.mark.parametrize("beta",[-1,101,float("nan")])
def test_invalid_mean_weight_rejected(beta):
    m,h,s,n=sample()
    with pytest.raises(ValueError):MeanControlledH4Trainer(m,h,s,n,seed=1,mean_weight=beta,identity="test",candidates=2)

