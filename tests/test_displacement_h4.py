from copy import deepcopy
import numpy as np
import pytest
import torch
from aistheion.control.block_goal import GoalReadout
from aistheion.models import ModelConfig, AistheionModel
from aistheion.training.cached_h4 import CachedH4Trainer, frozen_hash
from aistheion.training.displacement_h4 import displacement_loss, DisplacementH4Trainer


def linear_head():
    head = GoalReadout(torch.zeros(2), torch.ones(2), "linear").eval().requires_grad_(False)
    with torch.no_grad():
        head.network.weight.copy_(torch.eye(2)); head.network.bias.zero_()
    return head


def test_gradients_do_not_reach_anchor_or_image_labels():
    head = linear_head()
    pred = torch.tensor([[.4, .3]], requires_grad=True)
    anchor = torch.tensor([[.1, .2]], requires_grad=True)
    end = torch.tensor([[310., 300.]], requires_grad=True)
    start = torch.tensor([[280., 280.]], requires_grad=True)
    loss = displacement_loss(head, pred, anchor, end, start)
    loss.backward()
    assert pred.grad is not None and pred.grad.norm() > 0
    assert anchor.grad is end.grad is start.grad is None
    assert all(p.grad is None for p in head.parameters())


def test_unbiased_anchor_reduces_to_endpoint_loss_and_joint_translation_cancels():
    head = linear_head(); pred = torch.tensor([[.5, .1]], requires_grad=True)
    anchor = torch.tensor([[.1, .2]]); start = head(anchor).detach(); end = start + 10
    actual = displacement_loss(head, pred, anchor, end, start)
    expected = ((head(pred)-end)/256).square().mean()
    assert torch.allclose(actual, expected)
    assert torch.allclose(actual, displacement_loss(head, pred, anchor, end+30, start+30))
    bias = torch.tensor([[20., -12.]])
    shifted = end + head(anchor).detach() - (start+bias)
    assert torch.allclose(displacement_loss(head, pred, anchor, end, start+bias),
                          ((head(pred)-shifted)/256).square().mean())


@pytest.mark.parametrize("defect", ["trainable", "training", "wrong_anchor", "nonfinite", "wrong_xy"])
def test_reject_invalid_contract(defect):
    head = linear_head(); pred = torch.zeros(2,2); anchor = pred.clone()
    end = start = torch.ones(2,2)
    if defect == "trainable": head.requires_grad_(True)
    if defect == "training": head.train()
    if defect == "wrong_anchor": anchor = torch.zeros(2,3)
    if defect == "nonfinite": pred[0,0] = float("nan")
    if defect == "wrong_xy": end = torch.ones(1,2)
    with pytest.raises(ValueError): displacement_loss(head,pred,anchor,end,start)


def setup():
    torch.manual_seed(10)
    m = AistheionModel(ModelConfig(width=16,heads=2,spatial_layers=1,temporal_layers=1,
        latent_dim=12,latent_hidden_dim=24,prediction_horizon=4)).eval()
    h = GoalReadout(torch.zeros(12),torch.ones(12),"linear").eval().requires_grad_(False)
    rng = np.random.default_rng(10)
    d = {k:rng.normal(size=shape).astype("float32") for k,shape in
         {"belief":(8,16),"actions":(8,4,2),"latent":(8,12),"proprio":(8,2),
          "centroid":(8,2),"anchor":(8,2),"anchor_latent":(8,12)}.items()}
    d.update(role=np.array(["fit"]*8),group=np.array(["a"]*2+["b"]*6))
    return m,h,d


def test_zero_weight_preserves_old_control_update_exactly():
    m,h,d = setup()
    old = CachedH4Trainer(deepcopy(m),h,d,d,seed=5114,weight=0,identity="test")
    new = DisplacementH4Trainer(deepcopy(m),h,d,d,seed=5114,weight=0,identity="test")
    a,b = old.update(),new.update()
    for k in ("base","total","gradient_norm","indices"): assert a[k] == b[k]
    assert all(torch.equal(a,b) for a,b in zip(old.model.parameters(),new.model.parameters()))


def test_recovery_and_frozen_coordinates():
    m,h,d = setup()
    def make(): return DisplacementH4Trainer(deepcopy(m),h,d,d,seed=5114,weight=.5,identity="test")
    a = make(); initial = frozen_hash(a.model); a.update(); state = a.state_dict()
    expected = a.update(); b = make(); b.load_state_dict(state)
    assert b.update() == expected
    assert frozen_hash(a.model) == initial == frozen_hash(b.model)
    assert all(torch.equal(x,y) for x,y in zip(a.model.parameters(),b.model.parameters()))
    state["contract"]["auxiliary"] = "endpoint"
    with pytest.raises(ValueError): b.load_state_dict(state)
