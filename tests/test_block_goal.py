import numpy as np
import pytest
import torch
from aistheion.control.block_goal import (block_target, qualified_target,
    readout_partition, frame_indices, GoalReadout, block_goal_cost)


def test_component_ignores_remote_color_speck_without_location_prior():
    rgb=np.full((3,96,96),255,np.uint8)
    rgb[:,20:30,30:40]=np.array([143,163,184])[:,None,None]
    rgb[:,80,80]=np.array([119,136,153])
    original=rgb.copy();r=qualified_target(rgb)
    assert r["accepted"] and r["thresholds"]["25"]["mass"]==100
    assert np.allclose(r["centroid"],[35*512/96,25*512/96])
    assert np.array_equal(original,rgb)


def test_ambiguous_two_objects_and_empty_frame_fail_closed():
    rgb=np.full((3,96,96),255,np.uint8)
    assert not block_target(rgb)["valid"]
    rgb[:,10:20,10:20]=np.array([119,136,153])[:,None,None]
    rgb[:,60:70,60:70]=np.array([119,136,153])[:,None,None]
    assert not qualified_target(rgb)["accepted"]


def test_partition_is_order_invariant_and_episode_disjoint():
    ids=[str(i) for i in range(144)]
    p=readout_partition(ids)
    assert p==readout_partition(ids[::-1])
    assert [len(x) for x in p.values()]==[100,22,22]
    assert len(set(sum(p.values(),[])))==144
    assert frame_indices(20)[0]==0 and frame_indices(20)[-1]==20


def test_metric_only_uses_selected_readout_and_goal_not_nuisance_dimensions():
    r=GoalReadout(torch.zeros(3),torch.ones(3),"linear")
    with torch.no_grad():
        r.network.weight.copy_(torch.tensor([[1.,0,0],[0,1.,0]]));r.network.bias.zero_()
    z=torch.tensor([[.5,0,100.],[.5,0,-100.]])
    cost=block_goal_cost(r,z,torch.zeros(1,3),torch.zeros(2,4,2))
    assert torch.equal(cost,torch.tensor([.25,.25]))
    cost.sum().backward()
    assert torch.isfinite(r.network.weight.grad).all()


@pytest.mark.parametrize("invalid",["nonfinite","action_range","goal_batch"])
def test_metric_rejects_invalid_inputs(invalid):
    r=GoalReadout(torch.zeros(3),torch.ones(3),"linear")
    z=torch.zeros(2,3);g=torch.zeros(1,3);a=torch.zeros(2,4,2)
    if invalid=="nonfinite":z[0,0]=float("nan")
    if invalid=="action_range":a[0,0,0]=2
    if invalid=="goal_batch":g=torch.zeros(2,3)
    with pytest.raises(ValueError):block_goal_cost(r,z,g,a)


def test_normalization_does_not_alias_or_accept_zero_scale():
    a=torch.zeros(3);s=torch.ones(3);r=GoalReadout(a,s,"linear")
    a.add_(100);s.mul_(5)
    assert r.mean.sum()==0 and r.scale.sum()==3
    with pytest.raises(ValueError):GoalReadout(a,torch.zeros(3),"mlp")


def test_target_contract_is_json_serializable():
    import json
    rgb=np.full((3,96,96),255,np.uint8)
    rgb[:,20:30,30:40]=np.array([143,163,184])[:,None,None]
    assert json.loads(json.dumps(qualified_target(rgb)))["accepted"] is True
