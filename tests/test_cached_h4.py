from copy import deepcopy
import numpy as np
import pytest
import torch
from aistheion.models import ModelConfig,AistheionModel
from aistheion.control.block_goal import GoalReadout
from aistheion.training.cached_h4 import CachedH4Trainer,frozen_hash,components

def setup():
    torch.manual_seed(10)
    model=AistheionModel(ModelConfig(width=16,heads=2,spatial_layers=1,temporal_layers=1,
        latent_dim=12,latent_hidden_dim=24,prediction_horizon=4)).eval()
    head=GoalReadout(torch.zeros(12),torch.ones(12),"linear").eval().requires_grad_(False)
    rng=np.random.default_rng(10)
    d={"belief":rng.normal(size=(8,16)).astype("float32"),"actions":rng.uniform(-1,1,size=(8,4,2)).astype("float32"),
       "latent":rng.normal(size=(8,12)).astype("float32"),"proprio":rng.normal(size=(8,2)).astype("float32"),
       "centroid":rng.uniform(0,512,size=(8,2)).astype("float32"),
       "role":np.array(["fit"]*8),"group":np.array(["a"]*2+["b"]*6)}
    return model,head,d

def test_frozen_coordinates_and_exact_optimizer_sampler_recovery():
    m,h,d=setup()
    def make():return CachedH4Trainer(deepcopy(m),h,d,d,seed=51,weight=.5,identity="test")
    a=make();initial=frozen_hash(a.model);a.update();state=a.state_dict()
    expected=a.update();b=make();b.load_state_dict(state)
    assert b.update()==expected
    assert frozen_hash(a.model)==initial==frozen_hash(b.model)
    assert all(torch.equal(x,y) for x,y in zip(a.model.parameters(),b.model.parameters()))
    for key,v in a.optimizer.state_dict()["state"].items():
        assert all(torch.equal(x,b.optimizer.state_dict()["state"][key][n]) for n,x in v.items())

def test_optimizer_rejects_audit_and_recovery_rejects_identity_change():
    m,h,d=setup();bad=dict(d,role=np.array(["audit"]*8))
    with pytest.raises(ValueError):CachedH4Trainer(m,h,bad,d,seed=1,weight=1,identity="test")
    a=CachedH4Trainer(m,h,d,d,seed=1,weight=1,identity="test");state=a.state_dict()
    state["contract"]["identity"]="other"
    with pytest.raises(ValueError):a.load_state_dict(state)

def test_frozen_readout_does_not_block_auxiliary_gradient():
    m,h,d=setup();a=CachedH4Trainer(m,h,d,d,seed=1,weight=1,identity="test")
    b,_=a.batch();_,extra=components(m,h,b);extra.backward()
    assert all(p.grad is None for p in h.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.transition.parameters())
    assert sum(float(p.grad.norm()) for p in m.transition.parameters())>0
