from copy import deepcopy
from itertools import combinations
import numpy as np
import pytest
import torch
from test_candidate_centered_h4 import sample
from aistheion.training.diverse_h4 import DiverseH4Trainer,corrected_slot_loss
from aistheion.training.candidate_centered_h4 import CandidateCenteredH4Trainer,centered_position_loss
from aistheion.training.cached_h4 import core_outputs,frozen_hash
from aistheion.training.block_dynamics import module_hash


def test_corrected_expectation_and_gradient_at_all_subsets():
    p=torch.tensor([[1.,2.],[5.,3.],[-2.,4.],[7.,1.]],requires_grad=True)
    y=torch.arange(8.).reshape(4,2).requires_grad_(True)
    full=centered_position_loss(p,y,torch.zeros(4,dtype=torch.long),torch.ones(4,dtype=torch.bool))
    estimates=[]
    for ids in combinations(range(4),2):
        estimates.append(corrected_slot_loss(p[list(ids)],y[list(ids)],torch.zeros(2,dtype=torch.long),
                          torch.tensor([4]),torch.ones(2,dtype=torch.bool)))
    estimate=torch.stack(estimates).mean()
    assert torch.allclose(full,estimate,atol=1e-10)
    assert torch.allclose(torch.autograd.grad(full,p,retain_graph=True)[0],
                          torch.autograd.grad(estimate,p,retain_graph=True)[0],atol=1e-10)
    assert torch.autograd.grad(estimate,y,allow_unused=True)[0] is None


def test_repeated_prefix_slots_stay_separate_and_padding_is_ignored():
    p=torch.tensor([[0.,0.],[2.,0.],[100.,0.],[102.,0.],[float("nan"),0.]],requires_grad=True)
    y=torch.zeros_like(p);slots=torch.tensor([0,0,1,1,1]);valid=torch.tensor([True]*4+[False])
    loss=corrected_slot_loss(p,y,slots,torch.tensor([48,49]),valid)
    expected=(2*47/48+2*48/49)/2/(2*256**2)
    assert torch.allclose(loss,torch.tensor(expected))
    loss.backward()
    assert torch.equal(p.grad[-1],torch.zeros(2))
    assert torch.allclose(p.grad[:2].sum(0),torch.zeros(2),atol=1e-10)
    assert torch.allclose(p.grad[2:4].sum(0),torch.zeros(2),atol=1e-10)


@pytest.mark.parametrize("kind",["population","mask","slot","empty_slot","too_small","nonfinite"])
def test_bad_slot_contract_rejected(kind):
    p=torch.ones(4,2);y=p.clone();s=torch.tensor([0,0,1,1]);n=torch.tensor([48,49]);v=torch.ones(4,dtype=torch.bool)
    if kind=="population":n=n.float()
    if kind=="mask":v=v.long()
    if kind=="slot":s[0]=2
    if kind=="empty_slot":v[2:]=False
    if kind=="too_small":n[0]=1
    if kind=="nonfinite":p[0,0]=float("nan")
    with pytest.raises(ValueError):corrected_slot_loss(p,y,s,n,v)


def make(m,h,s,n,w=0,**kw):
    return DiverseH4Trainer(deepcopy(m),h,s,n,seed=5114,weight=w,identity="test",candidates=2,**kw)


def test_source_stream_is_preserved_and_native_draws_are_matched():
    m,h,s,n=sample();a=make(m,h,s,n);b=make(m,h,s,n,100)
    old=CandidateCenteredH4Trainer(deepcopy(m),h,s,n,seed=5114,weight=0,identity="test")
    for _ in range(10):
        batch,ids=a.batch();other,js=b.batch();_,oldids=old.batch()
        assert ids==js and ids[0]==oldids[0]
        assert len(ids[1])==14
        for slot in range(7):
            rows=ids[1][slot*2:slot*2+2];groups=n["group"][rows]
            assert len(set(rows))==2 and len(set(groups))==1
            assert int(batch["native_population"][slot])==np.sum(n["group"]==groups[0])
    assert a.contract["correction"]==b.contract["correction"]


@pytest.mark.parametrize("weight",[0.,100.])
def test_exact_model_optimizer_sampler_recovery_and_contract(weight):
    m,h,s,n=sample();a=make(m,h,s,n,weight);f=frozen_hash(a.model)
    a.update();state=a.state_dict();expected=a.update()
    b=make(m,h,s,n,weight);b.load_state_dict(state)
    assert b.update()==expected and module_hash(a.model)==module_hash(b.model)
    assert frozen_hash(a.model)==f
    for key,val in a.optimizer.state_dict()["state"].items():
        assert all(torch.equal(x,b.optimizer.state_dict()["state"][key][k]) for k,x in val.items())
    with pytest.raises(ValueError):make(m,h,s,n,weight,group_draws=6).load_state_dict(state)


def test_zero_weight_is_explicit_domain_balanced_base_update():
    m,h,s,n=sample();a=make(m,h,s,n);b=make(m,h,s,n)
    batch,ids=b.batch();z,prop=core_outputs(b.model,batch["belief"],batch["actions"])
    loss=sum(.5*((z[sl]-batch["latent"][sl]).square().mean()+
                 (prop[sl]-batch["proprio"][sl]).square().mean()) for sl in (slice(0,32),slice(32,None)))
    loss.backward();torch.nn.utils.clip_grad_norm_([p for p in b.model.parameters() if p.requires_grad],1)
    b.optimizer.step()
    assert a.update()["indices"]==ids and module_hash(a.model)==module_hash(b.model)


def test_candidate_count_rejects_small_population():
    m,h,s,n=sample()
    with pytest.raises(ValueError):
        DiverseH4Trainer(m,h,s,n,seed=1,weight=0,identity="test",candidates=7)

