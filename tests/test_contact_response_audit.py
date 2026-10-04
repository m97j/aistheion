import numpy as np
import pytest
from aistheion.diagnostics.contact_response_audit import (
    stats,net_wrench,projected,push_components,contact_geometry)
from aistheion.control.contact_feedback import rotation


def test_signed_wrench_uses_start_frame_and_actual_inertia():
    before=dict(block_velocity=[4.,5.],block_angular_velocity=.2,block_angle_unwrapped=np.pi/2)
    after=dict(block_velocity=[4.,7.],block_angular_velocity=.3)
    np.testing.assert_allclose(net_wrench(before,after),[20.,0.,3000./45.],atol=1e-12)
    with pytest.raises(ValueError):
        net_wrench(before,after,dt=0)


def test_null_plan_is_not_zero_force_observation():
    assert projected({"mode":"hold"}) is None
    assert stats([None])["count"]==0
    assert stats([None])["mean"] is None
    assert stats([0.])["count"]==1
    with pytest.raises(ValueError):
        stats([float("nan")])


def test_projected_wrench_preserves_center_of_gravity_lever():
    # Contact0=(-30,0), inward normal=(0,1), tangent=(1,0).
    p=projected(dict(contact_id=0,force_coefficients=[10.,4.]))
    np.testing.assert_allclose(p,[4.,10.,(-30*10+45*4)/45])
    with pytest.raises(ValueError):
        projected(dict(contact_id=99,force_coefficients=[1.,0.]))


@pytest.mark.parametrize("block_index",[0,1])
def test_body_side_points_and_rotated_geometry(block_index):
    r=rotation(.7);origin=np.array([200.,210.]);world=origin+r@[-30.,0.]
    bodies=["block","agent"] if block_index==0 else ["agent","block"]
    event=dict(agent_block=True,bodies=bodies,tick=2,substep=1,impulse=[2.,0.],normal=(-r@[0.,1.]).tolist())
    point={"a":world.tolist() if block_index==0 else [999,999],
           "b":world.tolist() if block_index==1 else [999,999]}
    step=dict(after=dict(block_angle=.7,block_position=origin.tolist()))
    out=contact_geometry(event,point,step,dict(contact_id=0))
    np.testing.assert_allclose(out["local_point"],[-30.,0.],atol=1e-12)
    assert out["selected_edge_matches"] and out["selected_point_distance"]<1e-12
    assert out["normal_unoriented_angle"]<1e-7


def test_command_decomposition_includes_nonimpulse_position_correction():
    decision=dict(mode="push",contact_id=0,force_coefficients=[10.,0.],
                  local_agent=[-30.,-18.],desired_agent_velocity=[0.,0.])
    state=dict(block_angle_unwrapped=0.,block_velocity=[0.,0.],block_angular_velocity=0.)
    first=push_components(decision,state)
    np.testing.assert_allclose(first["correction"],[0.,20.])
    raw=np.array(first["prelimit"])
    decision["desired_agent_velocity"]=(raw*min(1.,140/np.linalg.norm(raw))).tolist()
    final=push_components(decision,state)
    assert final["target_reconstruction_error"]==0
    assert final["correction_dominates"]
    assert push_components({"mode":"hold"},state) is None


def test_corner_tie_does_not_force_one_edge_label():
    event=dict(agent_block=True,bodies=["agent","block"],tick=0,substep=1,impulse=[1.,0.],normal=[0.,1.])
    out=contact_geometry(event,dict(a=[0,0],b=[60,0]),
        dict(after=dict(block_angle=0.,block_position=[0,0])),dict(contact_id=2))
    assert out["nearest_exposed_edges"]==[0,1]
    assert out["selected_edge_matches"]
