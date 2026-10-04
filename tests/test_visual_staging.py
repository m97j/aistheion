from pathlib import Path
import inspect
import json
import numpy as np
import pytest
import aistheion.control.visual_staging as m
from test_contact_push import silhouette

EMPTY=np.zeros((3,96,96),np.uint8)


@pytest.mark.parametrize("angle",[0.,.4,1.8,3.4])
def test_waypoints_from_real_pixels_agree_with_visible_geometry(angle):
    scene=silhouette(angle);goal=silhouette(angle,(270.,245.))
    plan=m.image_waypoints(scene,goal)
    current=m.visible_tee_pose(scene);target=m.visible_tee_pose(goal)
    r=current["rotation"];o=current["origin"]
    np.testing.assert_allclose(plan["rear"],o+r@[0,-25])
    local=r.T@(target["origin"]-o)
    np.testing.assert_allclose(plan["terminal"],o+r@[0,local[1]-15])
    assert plan["ignored_lateral_goal_offset"]==pytest.approx(local[0])


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("tick",[0,1,3,4,23])
def test_exact_sensor_and_donor_timing_without_mutation(arm,tick):
    rgb=np.full_like(EMPTY,80);donor=np.full_like(EMPTY,160)
    out=m.actor_scene(rgb,tick,arm,donor if arm=="shared_initial_blackout" else None)
    hidden=(arm in ("initial_blackout","shared_initial_blackout") and 1<=tick<4
            or arm=="wait_reveal" and tick<4)
    value=0 if hidden else 160 if arm=="shared_initial_blackout" and tick==0 else 80
    assert np.all(out==value)
    out.fill(33)
    assert np.all(rgb==80) and np.all(donor==160)


@pytest.mark.parametrize("capture",[0,4])
def test_single_capture_timing_fixed_approach_and_late_image_noninterference(monkeypatch,capture):
    calls=[]
    def extract(scene,goal):
        calls.append((scene.copy(),goal.copy()))
        return dict(rear=[-100.,100.],terminal=[100.,-100.])
    monkeypatch.setattr(m,"image_waypoints",extract)
    policy=m.VisualStagingPolicy(capture)
    for tick in range(24):
        rgb=np.full_like(EMPTY,tick);goal=np.full_like(EMPTY,50+tick)
        cmd,info=policy.command(rgb,np.zeros(4),goal,tick)
        start=1 if capture==0 else 4
        expected=[0,0] if tick<start else [-.4,.4] if tick<start+4 else [.4,-.4]
        np.testing.assert_array_equal(cmd,np.array(expected,np.float32))
        assert info["initialized"]==(tick>=capture)
    assert len(calls)==1
    assert np.all(calls[0][0]==capture) and np.all(calls[0][1]==50+capture)


def test_no_recapture_after_bad_initial_frame():
    p=m.VisualStagingPolicy()
    for tick in range(24):
        rgb=EMPTY if tick==0 else silhouette(.3)
        cmd,_=p.command(rgb,np.zeros(4),silhouette(.3,(250,260)),tick)
        assert not cmd.any()
    assert p.initialized and p.plan is None


def test_later_scene_and_goal_cannot_change_stored_commands():
    a=m.VisualStagingPolicy();b=m.VisualStagingPolicy()
    scene=silhouette(.3);goal=silhouette(.3,(250,260))
    for tick in range(24):
        prop=np.array([210.+tick,200.+2*tick,1.,2.])
        ca,_=a.command(scene,prop,goal,tick)
        cb,_=b.command(scene if tick==0 else EMPTY,prop,goal if tick==0 else EMPTY,tick)
        np.testing.assert_array_equal(ca,cb)
    assert a.plan==b.plan


def test_waiter_ignores_initial_scene_and_goal():
    a=m.VisualStagingPolicy(4);b=m.VisualStagingPolicy(4)
    for tick in range(24):
        scene=silhouette(.3);goal=silhouette(.3,(250,260))
        ca,_=a.command(scene,np.zeros(4),goal,tick)
        cb,_=b.command(EMPTY if tick<4 else scene,np.zeros(4),EMPTY if tick<4 else goal,tick)
        np.testing.assert_array_equal(ca,cb)


@pytest.mark.parametrize("capture",[-1,True,1,5])
def test_unregistered_capture_rejected(capture):
    with pytest.raises(ValueError):m.VisualStagingPolicy(capture)


@pytest.mark.parametrize("tick",[-1,True,1,24])
def test_nonconsecutive_tick_rejected(tick):
    with pytest.raises(ValueError):m.VisualStagingPolicy().command(EMPTY,np.zeros(4),EMPTY,tick)


@pytest.mark.parametrize("prop",[np.zeros(3),["0"]*4,[0,0,float("nan"),0]])
def test_invalid_proprio_rejected(prop):
    with pytest.raises(ValueError):m.VisualStagingPolicy().command(EMPTY,prop,EMPTY,0)


def test_no_evaluator_interface_and_donor_cannot_enter_ordinary_arm():
    assert list(inspect.signature(m.VisualStagingPolicy.command).parameters)==[
        "self","scene_rgb","proprio","goal_rgb","tick"]
    with pytest.raises(ValueError):m.actor_scene(EMPTY,0,"initial_live",EMPTY)
    with pytest.raises(ValueError):m.actor_scene(EMPTY,0,"shared_initial_blackout")


@pytest.mark.parametrize("key",["arms","criteria","budget","horizon","blackout","approach_ticks","scientific_admission"])
def test_contract_drift_rejected(key):
    c=json.loads((Path(__file__).resolve().parents[1]/"configs/evaluation/visual_staging_v1.json").read_text(encoding="utf-8"))
    m.validate_contract(c);c[key]=None
    with pytest.raises(ValueError):m.validate_contract(c)
