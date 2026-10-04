from copy import deepcopy
import pytest
import torch
from aistheion.models import ModelConfig,AistheionModel
from aistheion.models.objectives import ObjectiveConfig,latent_loss_terms
from aistheion.control.block_goal import GoalReadout
from aistheion.training.block_dynamics import block_prediction_loss,freeze_coordinates


def head():
    r=GoalReadout(torch.zeros(2),torch.ones(2),"linear")
    with torch.no_grad():r.network.weight.copy_(torch.eye(2));r.network.bias.zero_()
    return r.eval().requires_grad_(False)


def example():
    z=torch.zeros(2,3,2,requires_grad=True)
    b={"actions":torch.zeros(2,4,2),"block_centroid":torch.full((2,5,2),256.),
       "block_centroid_valid":torch.ones(2,5,dtype=torch.bool)}
    return {"horizon":2,"next_latent":z},b


def test_target_alignment_ignores_past_frames_and_masks_invalid_endpoints():
    out,b=example()
    b["block_centroid"][:,:2]=10000
    loss,_=block_prediction_loss(out,b,head());assert loss==0
    b["block_centroid"][:,2]=512
    loss,_=block_prediction_loss(out,b,head());assert torch.allclose(loss,torch.tensor(1/3))
    b["block_centroid_valid"][:,2]=False
    b["block_centroid"][:,2]=float("nan")
    loss,metrics=block_prediction_loss(out,b,head());assert loss==0 and metrics["block_targets"]==4


def test_target_is_detached_and_head_frozen_but_prediction_has_gradient():
    out,b=example();b["block_centroid"].fill_(512).requires_grad_();r=head()
    loss,_=block_prediction_loss(out,b,r);loss.backward()
    assert b["block_centroid"].grad is None
    assert all(p.grad is None for p in r.parameters())
    assert torch.isfinite(out["next_latent"].grad).all() and out["next_latent"].grad.norm()>0


def test_action_window_requires_all_selected_transitions():
    out,b=example();b["prediction_loss_mask"]=torch.tensor([[True,False,True,True]]*2)
    _,terms=block_prediction_loss(out,b,head());assert terms["block_targets"]==2
    b["prediction_loss_mask"].zero_()
    with pytest.raises(ValueError):block_prediction_loss(out,b,head())


@pytest.mark.parametrize("defect",["trainable_head","head_train_mode","wrong_target_shape","no_valid"])
def test_auxiliary_rejects_invalid_contract(defect):
    out,b=example();r=head()
    if defect=="trainable_head":r.requires_grad_(True)
    if defect=="head_train_mode":r.train()
    if defect=="wrong_target_shape":b["block_centroid"]=torch.zeros(2,4,2)
    if defect=="no_valid":b["block_centroid_valid"].zero_()
    with pytest.raises(ValueError):block_prediction_loss(out,b,r)


def test_fp32_auxiliary_under_cpu_bf16_and_directional_derivative():
    out,b=example();b["block_centroid"].fill_(350);r=head()
    with torch.autocast("cpu",dtype=torch.bfloat16):loss,_=block_prediction_loss(out,b,r)
    assert loss.dtype==torch.float32
    grad=torch.autograd.grad(loss,out["next_latent"])[0];direction=torch.ones_like(grad)
    eps=.001
    p=dict(out,next_latent=(out["next_latent"].detach()+eps*direction))
    m=dict(out,next_latent=(out["next_latent"].detach()-eps*direction))
    fd=(block_prediction_loss(p,b,r)[0]-block_prediction_loss(m,b,r)[0])/(2*eps)
    assert torch.allclose(fd,(grad*direction).sum(),rtol=.001,atol=1e-4)


def test_optional_output_does_not_change_original_loss_or_rng():
    torch.manual_seed(42)
    model=AistheionModel(ModelConfig(width=16,heads=2,spatial_layers=1,temporal_layers=1,
        latent_dim=12,latent_hidden_dim=24,prediction_horizon=2))
    b={"rgb":torch.rand(2,5,3,32,32),"proprio":torch.rand(2,5,2),"actions":torch.rand(2,4,2)}
    objective=ObjectiveConfig(name="latent_sigreg",sigreg_projections=8)
    state=torch.get_rng_state()
    loss,terms=latent_loss_terms(model,b,1,0,objective)
    torch.set_rng_state(state)
    other,_,out=latent_loss_terms(model,b,1,0,objective,return_output=True)
    assert torch.equal(loss,other) and out["next_latent"].shape==(2,3,12)
    names=freeze_coordinates(model)
    assert names and all(n.startswith(("transition.","latent_predictor.")) for n in names)
    assert not model.training and all(not p.requires_grad for p in model.vision.parameters())
