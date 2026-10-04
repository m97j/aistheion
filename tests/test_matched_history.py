from pathlib import Path
import inspect
import json
import numpy as np
import pytest
from test_contact_push import silhouette
from aistheion.diagnostics.matched_history import matched_cases,validate_contract
import aistheion.control.visual_motion as m


@pytest.mark.parametrize("case",matched_cases())
def test_initial_compensation_meets_same_pose_at_last_visible_tick(case):
    theta=case["state"][4];origin=np.array(case["state"][2:4])
    com0=origin+np.array([-45*np.sin(theta),45*np.cos(theta)])
    com2=com0+.2*np.array(case["block_velocity"])
    theta2=theta+.2*case["block_angular_velocity"]
    origin2=com2-np.array([-45*np.sin(theta2),45*np.cos(theta2)])
    np.testing.assert_allclose(com2,case["matched_com"],rtol=0,atol=1e-12)
    np.testing.assert_allclose(origin2,case["matched_origin"],rtol=0,atol=1e-12)
    assert theta2==pytest.approx(case["matched_angle"],abs=1e-15)


def test_counterbalancing_and_fresh_case_ownership():
    cases=matched_cases()
    assert len(cases)==8 and len({x["family_id"] for x in cases})==4
    for anchor in (0,1):
        for kind in ("translation","rotation"):
            assert {x["sign"] for x in cases if x["anchor"]==anchor and x["kind"]==kind}=={-1,1}
    cases[0]["state"][0]=999
    assert matched_cases()[0]["state"][0]==60


def test_two_frame_constant_motion_and_body_origin_rotation(monkeypatch):
    first=np.zeros((3,96,96),np.uint8);last=first.copy();last[0,0,0]=1
    def pose(rgb):
        return (np.array([100.,200.]),.2) if rgb[0,0,0]==0 else (np.array([108.,200.]),.28)
    monkeypatch.setattr(m,"visual_com_pose",pose)
    out=m.motion_forecast(first,last,.2,[.1,.4])
    np.testing.assert_allclose(out[:,:2],[[112,200],[124,200]])
    np.testing.assert_allclose(out[:,2],[.32,.44])
    np.testing.assert_allclose(out[:,3:],
        out[:,:2]-np.stack((-45*np.sin(out[:,2]),45*np.cos(out[:,2])),axis=-1))


def test_wrapped_angle_difference_not_spurious_full_turn(monkeypatch):
    images=[np.full((3,96,96),i,np.uint8) for i in (0,1)]
    monkeypatch.setattr(m,"visual_com_pose",lambda im:(np.zeros(2),3.1 if im[0,0,0]==0 else -3.1))
    out=m.motion_forecast(*images,.2,[.2])
    assert out[0,2]==pytest.approx(-3.1+(2*np.pi-6.2))


@pytest.mark.parametrize("angle",[.35,1.15,-1.2])
def test_identical_real_frames_reduce_to_static_without_mutation(angle):
    image=silhouette(angle);before=image.copy();times=np.array([.1,.2,.3,.4])
    a=m.static_forecast(image,times);b=m.motion_forecast(image,image,.2,times)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(image,before)
    np.testing.assert_array_equal(times,[.1,.2,.3,.4])


@pytest.mark.parametrize("elapsed",[0,-1,float("nan"),True,"0.2"])
def test_invalid_elapsed_rejected(elapsed):
    image=silhouette(.4)
    with pytest.raises(ValueError):m.motion_forecast(image,image,elapsed,[.1])


@pytest.mark.parametrize("offsets",[[],[0],[-1],[float("inf")],[[.1]],[".1"]])
def test_invalid_forecast_offsets(offsets):
    with pytest.raises(ValueError):m.static_forecast(silhouette(.4),offsets)


def test_missing_image_is_explicit_not_a_zero_prediction():
    with pytest.raises(m.MissingVisualPose):m.static_forecast(np.zeros((3,96,96),np.uint8),[.1])


def test_forecast_inputs_exclude_identity_numeric_state_and_future_frames():
    assert list(inspect.signature(m.static_forecast).parameters)==["rgb","offsets"]
    assert list(inspect.signature(m.motion_forecast).parameters)==["first_rgb","last_rgb","elapsed","offsets"]


@pytest.mark.parametrize("key",["cases","estimators","capture_ticks","forecast_ticks",
                               "require_exact_pixels","budget","match_position_tolerance","scientific_admission"])
def test_contract_drift_rejected(key):
    c=json.loads((Path(__file__).resolve().parents[1]/"configs/evaluation/matched_history_v1.json").read_text(encoding="utf-8"))
    validate_contract(c);c[key]=None
    with pytest.raises(ValueError):validate_contract(c)
