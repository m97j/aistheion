"""Window alignment, frozen-state and future-leakage tests."""
import numpy as np
import pytest
import torch
from aistheion.models import ModelConfig,AistheionModel
from aistheion.diagnostics.belief_support import parent_start,belief_from_features,matched_arms

@pytest.mark.parametrize("length,t,expected",[(16,2,0),(16,12,0),(16,14,None),(24,10,0),(24,14,8),(24,18,8),(15,2,None)])
def test_complete_earliest_parent_window(length,t,expected):
    assert parent_start(length,t)==expected

def test_all_parent_indices_match_original_window_contract():
    for length in range(16,50):
        windows=list(range(0,length-15,8))
        for t in range(2,length-3,4):
            eligible=[s for s in windows if s<=t<=s+12]
            assert parent_start(length,t)==(min(eligible) if eligible else None)

def test_matched_arm_capacity_and_first_action():
    b=np.ones((3,32));h=np.arange(54.).reshape(3,18);a=np.arange(24.).reshape(3,8)
    arms=matched_arms(b,h,a)
    assert {x.shape for x in arms.values()}=={(3,40)}
    np.testing.assert_array_equal(arms["belief_history"][:,-8:],0)
    np.testing.assert_array_equal(arms["belief_first"][:,-8:],np.tile(a[:,:2],(1,4)))
    a[:,2:]+=300;new=matched_arms(b,h,a)
    np.testing.assert_array_equal(new["belief_first"],arms["belief_first"])
    np.testing.assert_array_equal(new["belief_history"],arms["belief_history"])

@pytest.mark.parametrize("kind",["attention","gru"])
def test_parent_forward_prefix_and_current_action_exclusion(kind):
    torch.manual_seed(2)
    c=ModelConfig(image_size=16,patch_size=8,width=24,heads=3,spatial_layers=1,
        temporal_layers=1,temporal=kind,latent_dim=16,latent_hidden_dim=32,prediction_horizon=4)
    m=AistheionModel(c).eval().requires_grad_(False)
    rgb=torch.rand(1,9,3,16,16);p=torch.rand(1,9,2);a=torch.rand(1,8,2)
    state={k:v.clone() for k,v in m.state_dict().items()}
    with torch.no_grad():
        f=m.encode(rgb[:,:8]);b=belief_from_features(m,f,p[:,:8],a)
        direct=m.forward_latent(rgb,p,a)["belief"]
        torch.testing.assert_close(b,direct,rtol=1e-5,atol=1e-6)
        changed=a.clone();changed[:,3:]+=100
        newer=belief_from_features(m,f,p[:,:8],changed)
        torch.testing.assert_close(b[:,:4],newer[:,:4],rtol=0,atol=0)
        short=belief_from_features(m,f[:,:4],p[:,:4],a[:,:4])
        torch.testing.assert_close(short,b[:,:4],rtol=1e-5,atol=1e-6)
        mutated=f.clone();mutated[:,4:]+=100
        newer=belief_from_features(m,mutated,p[:,:8],a)
        torch.testing.assert_close(b[:,:4],newer[:,:4],rtol=0,atol=0)
    for k,v in state.items():torch.testing.assert_close(v,m.state_dict()[k],rtol=0,atol=0)
    m.train()
    with pytest.raises(ValueError,match="frozen"):belief_from_features(m,f,p[:,:8],a)

def test_no_unsupported_feature_contract():
    with pytest.raises(ValueError):matched_arms(np.zeros((2,10)),np.zeros((2,18)),np.zeros((2,8)))
