"""Local reset alignment and exclusion of unobserved/older information."""
import numpy as np
import pytest
import torch
from aistheion.models import ModelConfig,AistheionModel
from aistheion.diagnostics.history_control import three_observation_beliefs

def model(kind="attention"):
    torch.manual_seed(47)
    return AistheionModel(ModelConfig(image_size=16,patch_size=8,width=24,heads=3,
        spatial_layers=1,temporal_layers=1,temporal=kind)).eval().requires_grad_(False)

@pytest.mark.parametrize("kind",["attention","gru"])
def test_exact_three_observation_reset_and_permitted_actions(kind):
    m=model(kind);f=torch.randn(10,24);p=torch.randn(10,2);a=torch.randn(9,2)
    got=three_observation_beliefs(m,f,p,a,np.array([2,6,9]))
    for j,t in enumerate((2,6,9)):
        previous=torch.cat((torch.zeros(1,2),a[t-2:t]))[None]
        with torch.no_grad():
            fused=m.fusion(f[t-2:t+1][None],p[t-2:t+1][None],previous)
            direct=m.belief_norm(m.backbone(fused,None)[0])[0,-1]
        torch.testing.assert_close(got[j],direct,rtol=0,atol=0)

@pytest.mark.parametrize("kind",["attention","gru"])
def test_information_outside_local_history_has_no_effect(kind):
    m=model(kind);f=torch.randn(10,24);p=torch.randn(10,2);a=torch.randn(9,2)
    base=three_observation_beliefs(m,f,p,a,np.array([6]))
    f[:4]+=100;p[:4]-=100;a[:4]+=100
    f[7:]+=100;p[7:]-=100;a[6:]+=100
    same=three_observation_beliefs(m,f,p,a,np.array([6]))
    torch.testing.assert_close(base,same,rtol=0,atol=0)

@pytest.mark.parametrize("anchors",[[0],[1],[],[10],[2.5]])
def test_no_padding_or_fractional_anchors(anchors):
    m=model()
    with pytest.raises(ValueError):
        three_observation_beliefs(m,torch.zeros(10,24),torch.zeros(10,2),torch.zeros(9,2),np.array(anchors))

def test_source_and_frozen_state_not_mutated():
    m=model();f=torch.randn(10,24);p=torch.randn(10,2);a=torch.randn(9,2)
    sources=[x.clone() for x in (f,p,a)]
    state={k:v.clone() for k,v in m.state_dict().items()}
    three_observation_beliefs(m,f,p,a,np.array([2,5]))
    for old,new in zip(sources,(f,p,a)):torch.testing.assert_close(old,new,rtol=0,atol=0)
    for k,v in state.items():torch.testing.assert_close(v,m.state_dict()[k],rtol=0,atol=0)
    m.train()
    with pytest.raises(ValueError,match="frozen"):
        three_observation_beliefs(m,f,p,a,np.array([2]))
