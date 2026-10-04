"""Contact timing, finite-edge clearance and moving-surface sign tests."""
import numpy as np
import pytest
from aistheion.diagnostics.contact_timing import geometry,contact_window,classify


@pytest.mark.parametrize("angle",[0.,.7,2.])
def test_rotation_and_translation_preserve_gap_and_closing_sign(angle):
    r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    origin=np.array([100.,200.])
    q=origin+r@np.array([6.,-20.])
    v=r@np.array([3.,10.])
    g=geometry(q,v,origin,angle,[0.,0.],0.,1)
    assert g["signed_gap"]==pytest.approx(5.)
    assert g["finite_gap"]==pytest.approx(5.)
    assert g["closing_speed"]==pytest.approx(10.)
    assert g["tangent_offset"]==pytest.approx(6.)


def test_rotating_surface_uses_com_not_origin():
    # Selected bottom-center point has lever (0,-45); omega2 -> surface (90,0).
    g=geometry([0,-15],[93,4],np.zeros(2),0.,[0,0],2.,1)
    assert g["tangential_speed"]==pytest.approx(3)
    assert g["closing_speed"]==pytest.approx(4)


def test_segment_endpoint_and_plane_gap_differ():
    g=geometry([72,-9],[0,0],np.zeros(2),0.,[0,0],0.,1)
    assert g["finite_gap"]==pytest.approx(0.)
    assert g["signed_gap"]==pytest.approx(-6.)
    assert g["edge_fraction"]>1


def event(sub,impulse=(0.,0.),body=True):
    return dict(substep=sub,impulse=list(impulse),agent_block=body)


def test_contact_occupancy_is_not_span_or_impulse_count():
    w=contact_window([event(2),event(2,(1,0)),event(5,(0,2)),event(10,body=False)])
    assert w["occupied"]==[2,5] and w["occupied_steps"]==2
    assert w["first"]==2 and w["last"]==5 and w["segments"]==2
    assert w["sampled_seconds"]==pytest.approx(.02)
    assert w["first_impulse"]==2 and w["impulse_norm_sum"]==3


@pytest.mark.parametrize("near,events,expected",[
    (True,[],"near_no_contact"),(False,[],"far_no_contact"),
    (True,[event(4)],"near_contact"),(False,[event(1)],"far_contact_substep1"),
    (False,[event(3)],"far_later_contact")])
def test_timing_classes(near,events,expected):
    assert classify(near,contact_window(events))==expected


def test_rejects_invalid_substep():
    with pytest.raises(ValueError): contact_window([event(11)])
