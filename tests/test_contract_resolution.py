import numpy as np
import pytest
from aistheion.diagnostics.contract_resolution import (
 normalize_agent_xy,validate_h4,proprio_units,constraint_slacks,secant_interval)
from aistheion.training.common_descent import common_acceptance


def test_geometry_conversion_and_radial_units():
    np.testing.assert_array_equal(normalize_agent_xy([[0,256],[512,128]]),[[-1,0],[1,-.5]])
    v=proprio_units(.5)
    assert v["canvas_radial_rms"]==256
    assert v["limit_canvas_radial_rms"]==pytest.approx(256*np.sqrt(1.001+2e-10))
    assert v["allowed_canvas_squared_error_increase"]==pytest.approx(2*256**2*(.0005+1e-10))


def test_target_after_four_actions_not_before():
    p=np.arange(14).reshape(7,2);a=np.arange(12).reshape(6,2);t=np.arange(7)*.1
    target,actions=validate_h4(p,a,t,np.array([2]))
    np.testing.assert_array_equal(target,p[[6]])
    np.testing.assert_array_equal(actions,a[2:6][None])


@pytest.mark.parametrize("mode",["short","clock","anchor"])
def test_alignment_rejects_invalid_windows(mode):
    p=np.ones((7,2));a=np.ones((6,2));t=np.arange(7)*.1;ix=np.array([2])
    if mode=="short":a=a[:-1]
    if mode=="clock":t[3]=t[2]
    if mode=="anchor":ix=np.array([3])
    with pytest.raises(ValueError):validate_h4(p,a,t,ix)


def test_secant_detects_narrow_gap_without_endpoint_success():
    v=secant_interval(.0625,{"progress":-.04,"guard":.07},.125,{"progress":.02,"guard":-.03})
    assert v["interval"]==pytest.approx([.1041666666667,.10625])
    assert v["lower_constraints"]==["progress"] and v["upper_constraints"]==["guard"]


def test_secant_is_not_a_nonlinear_certificate():
    v=secant_interval(.1,{"s":1.},.2,{"s":1.})
    assert v["interval"]==[.1,.2]
    # A nonlinear slack can equal one at both endpoints but fail inside.
    actual=lambda x:1-800*(x-.1)*(.2-x)
    assert actual(.15)<0


@pytest.mark.parametrize("s0,s1",[({"s":-1},{"s":-1}),({"a":-1,"b":.2},{"a":.2,"b":-1})])
def test_empty_intersections(s0,s1):
    assert secant_interval(.1,s0,.2,s1)["interval"] is None


@pytest.mark.parametrize("seed",range(4))
def test_slack_sign_matches_existing_checks(seed):
    rng=np.random.default_rng(seed)
    before={"native":{"centered_mse":1.,"endpoint_mean_mse":1.,"displacement_mean_mse":1.,"latent_mse":1.,"proprio_mse":1.},
            "source":{"latent_mse":1.,"proprio_mse":1.}}
    after={d:{k:v+rng.uniform(-.01,.01) for k,v in row.items()} for d,row in before.items()}
    slacks=constraint_slacks(before,after,.05,.1)
    assert {k:v>=0 for k,v in slacks.items()}==common_acceptance(before,after,.05,.1)
