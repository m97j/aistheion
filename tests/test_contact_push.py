from pathlib import Path
import inspect
import json
import numpy as np
import pytest
from aistheion.control.contact_push import (
    visible_tee_pose, contact_command_from_poses, contact_push_command,
)

ROOT=Path(__file__).resolve().parents[1]

def settings():
    return json.loads((ROOT/"configs/evaluation/contact_control_v1.json").read_text(encoding="utf-8"))["settings"]

def silhouette(angle, origin=(256.,220.)):
    y,x=np.mgrid[:96,:96]
    xy=np.stack(((x+.5)*512/96,(y+.5)*512/96),axis=-1)
    r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    local=(xy-np.array(origin))@r
    bar=(abs(local[...,0])<=60)&(local[...,1]>=0)&(local[...,1]<=30)
    stem=(abs(local[...,0])<=15)&(local[...,1]>=30)&(local[...,1]<=120)
    rgb=np.full((3,96,96),255,np.uint8)
    rgb[:,bar|stem]=np.array([142,163,183],np.uint8)[:,None]
    return rgb

def pose(origin=(256.,220.),angle=0.):
    return dict(origin=np.array(origin),angle=angle,rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]))

@pytest.mark.parametrize("angle",np.arange(8)*np.pi/4+np.pi/8)
def test_visible_orientation_sign_and_origin_from_pixels(angle):
    image=silhouette(angle)
    out=visible_tee_pose(image)
    error=abs((out["angle"]-angle+np.pi)%(2*np.pi)-np.pi)
    assert error<np.deg2rad(3)
    assert np.linalg.norm(out["origin"]-[256,220])<3

def test_missing_visual_information_returns_hold():
    empty=np.zeros((3,96,96),np.uint8)
    action,trace=contact_push_command(empty,np.zeros(4),empty,settings())
    np.testing.assert_array_equal(action,[0,0])
    assert trace["status"]=="missing_or_ambiguous_shape"

def test_realign_near_contact_retreats_before_lateral_motion():
    current=pose();goal=pose((256.,270.))
    action,trace=contact_command_from_poses(current,goal,np.array([286.,205.,0.,0.]),settings())
    assert trace["status"]=="retreat_before_align"
    assert action[0]==0 and action[1]<0

def test_centerline_aligned_push_and_reached_goal():
    current=pose();goal=pose((256.,270.))
    action,trace=contact_command_from_poses(current,goal,np.array([256.,180.,0.,0.]),settings())
    assert trace["status"]=="contact_push" and action[1]>0 and action[0]==0
    action,trace=contact_command_from_poses(current,current,np.array([256.,180.,0.,0.]),settings())
    assert trace["status"]=="pose_goal_reached" and not action.any()

def test_rotation_feedback_sign_requests_restoring_offset():
    current=pose();goal=pose((256.,270.),.1)
    _,trace=contact_command_from_poses(current,goal,np.array([256.,180.,0.,0.]),settings())
    assert trace["torque_offset"]>0

def test_outside_forward_domain_is_explicit_and_bounded():
    action,trace=contact_command_from_poses(pose(),pose((200.,210.)),np.array([256.,180.,0.,0.]),settings())
    assert trace["status"]=="outside_forward_contact_domain" and not action.any()

def test_rgb_entrypoint_has_only_permitted_observations_and_settings():
    assert list(inspect.signature(contact_push_command).parameters)==["rgb","proprio","goal_rgb","settings"]
    image=silhouette(.3);goal=silhouette(.3,(250.,270.));before=image.copy()
    for prop in ([200.,120.,0.,0.],[500.,500.,0.,0.],[0.,0.,0.,0.]):
        action,_=contact_push_command(image,np.array(prop),goal,settings())
        assert np.isfinite(action).all() and np.max(abs(action))<=.400001
    np.testing.assert_array_equal(image,before)

def test_stateless_repeat_is_identical():
    args=(silhouette(.3),np.array([250.,170.,0.,0.]),silhouette(.3,(260.,270.)),settings())
    a,da=contact_push_command(*args);b,db=contact_push_command(*args)
    np.testing.assert_array_equal(a,b)
    assert da==db
