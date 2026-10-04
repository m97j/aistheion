import numpy as np
import pytest
import torch
from aistheion.training.anchored_h4 import anchored_batch, anchor_rollout, readout_gate
from aistheion.models.objectives import _loss_masks

def sample():
    return [np.zeros((7,3,96,96),np.uint8),np.zeros((7,2),np.float32),
            np.zeros((6,2),np.float32),np.ones((7,2),np.float32),np.ones(7,bool)]

def test_only_anchor_two_selected_and_invalid_intermediate_label_allowed():
    data=sample();data[-1][4]=False;data[-2][4]=np.nan
    batch=anchored_batch(*data)
    selected=_loss_masks(batch)[-1].unfold(1,4,1).all(-1)
    assert selected.tolist()==[[False,False,True]]
    assert batch["rgb"].shape==(1,7,3,96,96)

@pytest.mark.parametrize("defect",["padding","future_shape","invalid_anchor","invalid_endpoint","bad_action","nonfinite"])
def test_reject_bad_windows(defect):
    data=sample()
    if defect=="padding":data[0]=data[0][:-1]
    if defect=="future_shape":data[2]=data[2][:-1]
    if defect=="invalid_anchor":data[-1][2]=False
    if defect=="invalid_endpoint":data[-1][6]=False
    if defect=="bad_action":data[2][2,0]=2
    if defect=="nonfinite":data[1][0,0]=np.nan
    with pytest.raises(ValueError):anchored_batch(*data)

def test_readout_gate_requires_endpoint_and_displacement():
    cal=dict(endpoint_rms=14.,displacement_rms=4.,persistence_rms=5.)
    assert readout_gate(cal,cal)["passed"]
    assert not readout_gate(dict(cal,endpoint_rms=16.),cal)["passed"]
    assert not readout_gate(dict(cal,displacement_rms=5.),cal)["passed"]
    with pytest.raises(ValueError):readout_gate(dict(cal,endpoint_rms=np.nan),cal)

def test_rollout_uses_production_path_and_preserves_gradients():
    from aistheion.models import ModelConfig,AistheionModel
    model=AistheionModel(ModelConfig(width=16,heads=2,spatial_layers=1,temporal_layers=1,
        latent_dim=12,latent_hidden_dim=24,prediction_horizon=4)).eval()
    belief=torch.randn(2,16);actions=torch.randn(2,4,2)
    pred=anchor_rollout(model,belief,actions)
    h=belief
    for action in actions.unbind(1):h=h+model.transition(torch.cat((h,action),-1))
    assert torch.equal(pred,model.latent_predictor(h))
    pred.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.transition.parameters())
