import numpy as np
import pytest
from aistheion.control.contact_feedback import (
    contacts,inside,clear_segment,route,cone_fit,ContactFeedback,rotation,velocity_command)


def test_geometry_normals_and_unique_contacts():
    points=contacts()
    assert len(points)==24 and len({p[0] for p in points})==24
    for _,p,n,t in points:
        assert np.linalg.norm(n)==pytest.approx(1)
        assert n@t==pytest.approx(0)
    # Two bar-underhang samples are occluded by the stem for a finite-radius agent.
    blocked=[i for i,p,n,t in points if inside(p-18*n)]
    assert blocked==[8,18]
    np.testing.assert_array_equal(points[0][2],[0,1])


@pytest.mark.parametrize("start,end,clear",[
    ([0,-40],[0,150],False),([-90,-40],[-90,150],True),
    ([0,-18],[70,-18],True),([0,0],[100,0],False),
    ([90,60],[40,60],True),([0,60],[0,60],False)])
def test_inflated_segment_intersections(start,end,clear):
    assert clear_segment(start,end)==clear


def test_navigation_avoids_union_and_handles_identity():
    start=np.array([0.,-40.]);goal=np.array([0.,150.])
    length=0.
    for _ in range(10):
        waypoint,distance=route(start,goal)
        assert clear_segment(start,waypoint)
        length+=np.linalg.norm(waypoint-start)
        start=waypoint
        if np.array_equal(start,goal):
            break
    np.testing.assert_array_equal(start,goal)
    assert length>190
    p,d=route(goal,goal)
    assert d==0 and np.array_equal(p,goal)
    assert route([0,0],goal) is None


@pytest.mark.parametrize("mu",[0.,1.])
def test_cone_solution_is_feasible_and_beats_grid(mu):
    rng=np.random.default_rng(7901)
    for _,p,n,t in contacts()[::5]:
        for _ in range(4):
            desired=rng.normal(size=3)*30
            force,error=cone_fit(p,n,t,desired,mu)
            assert force[0]>=0 and abs(force[1])<=mu*force[0]+1e-9
            lever=p-[0,45]
            for fn in np.linspace(0,80,7):
                for ft in np.linspace(-mu*fn,mu*fn,7):
                    f=n*fn+t*ft
                    predicted=np.r_[f,(lever[0]*f[1]-lever[1]*f[0])/45]
                    assert error<=np.sum((predicted-desired)**2)+1e-8


def state(theta=0.):
    return dict(state7=[0,0,200,200,theta,0,0],block_angle_unwrapped=theta,
                block_velocity=[0.,0.],block_angular_velocity=0.)


def test_privileged_access_and_prefix():
    with pytest.raises(ValueError):
        ContactFeedback(1,access="actor")
    controller=ContactFeedback(1,access="evaluator_only")
    p=[200,160,0,0];g=[20,20,200,260,0,0,0]
    for tick in (0,1):
        cmd,trace=controller.command(p,state(),g,tick,access="evaluator_only")
        np.testing.assert_array_equal(cmd,[0,0])
        assert trace["mode"]=="shared_prefix"
    with pytest.raises(ValueError):
        controller.command(p,state(),g,2,access="actor")


def test_rotation_equivariance_before_world_clip():
    p=np.array([200.,160.,0.,0.]);g=np.array([20.,20.,200.,260.,0.,0.,0.])
    controller=ContactFeedback(1,access="evaluator_only")
    a,info=controller.command(p,state(),g,2,access="evaluator_only")
    r=rotation(.7);q=p.copy();q[:2]=np.array([200,200])+r@(p[:2]-[200,200])
    h=g.copy();h[2:4]=[200,200]+r@(g[2:4]-[200,200]);h[4]=.7
    b,other=ContactFeedback(1,access="evaluator_only").command(q,state(.7),h,2,access="evaluator_only")
    np.testing.assert_allclose(b,r@a,atol=1e-6)
    assert info["contact_id"]==other["contact_id"]


def test_velocity_inverse_and_saturation():
    p=np.array([100.,200.,5.,-3.]);v=np.array([20.,-15.])
    u=velocity_command(p,v)
    # Independent recurrence rather than another matrix-power inversion.
    pos=p[:2].copy();velocity=p[2:].copy();target=pos+u.astype(float)*100
    for _ in range(10):
        velocity+=(100*(target-pos)-20*velocity)*.01
        pos+=velocity*.01
    np.testing.assert_allclose(velocity,v,atol=3e-6)
    assert np.max(abs(velocity_command(p,[1e6,-1e6])))<=.40000001
    with pytest.raises(ValueError):
        velocity_command(p,[float("nan"),0])
