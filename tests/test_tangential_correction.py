"""Analytic component properties and inherited controller boundaries; no physics."""
import numpy as np
import pytest
from aistheion.control.contact_feedback import ContactFeedback, rotation
from aistheion.control.tangential_correction import TangentialCorrection, limit_tangent


def test_signed_normal_preservation_tangent_bound_and_no_change_region():
    rng = np.random.default_rng(8300)
    for _ in range(500):
        n = rotation(rng.uniform(-np.pi, np.pi)) @ [0., 1.]
        t = np.array([n[1], -n[0]])
        c, d = rng.normal(size=(2, 2)) * rng.uniform(.01, 100)
        out = limit_tangent(c, d, n)
        assert out @ n == pytest.approx(c @ n, abs=1e-10)
        assert abs(out @ t) <= .5 * np.linalg.norm(d) + 1e-10
        if abs(c @ t) <= .5 * np.linalg.norm(d):
            np.testing.assert_array_equal(out, c)


@pytest.mark.parametrize("normal_amount", [-8., 0., 6.])
def test_zero_impulse_retains_inward_and_outward_normal(normal_amount):
    np.testing.assert_array_equal(limit_tangent([4., normal_amount], [0., 0.], [0., 1.]), [0., normal_amount])


@pytest.mark.parametrize("angle", [0., .7, 2.4])
def test_rotational_equivariance(angle):
    r = rotation(angle)
    c, d, n = np.array([3., -7.]), np.array([1., 2.]), np.array([0., 1.])
    np.testing.assert_allclose(limit_tangent(r @ c, r @ d, r @ n), r @ limit_tangent(c, d, n), atol=1e-12)


def test_invalid_vector_or_nonunit_normal_rejected():
    for c, d, n in [([np.nan, 0], [1, 2], [0, 1]), ([1], [1, 2], [0, 1]), ([1, 2], [1, 2], [0, 2])]:
        with pytest.raises(ValueError): limit_tangent(c, d, n)


@pytest.mark.parametrize("mode", ["shared_prefix", "approach", "retreat"])
def test_nonpush_identity_passthrough(monkeypatch, mode):
    cmd, info = np.array([.1, -.2], np.float32), dict(mode=mode)
    monkeypatch.setattr(ContactFeedback, "command", lambda *args, **kwargs: (cmd, info))
    out, result = TangentialCorrection(0., access="evaluator_only").command(None, None, None, 2, access="evaluator_only")
    assert out is cmd and result is info


def test_push_applies_outside_old_gate_and_preserves_selector_state(monkeypatch):
    def original(self, *args, **kwargs):
        self.previous = 1
        return np.array([.1, .2], np.float32), dict(mode="push",contact_id=1,
            local_agent=[6.,-20.],force_coefficients=[10.,0.],desired_agent_velocity=[100.,20.])
    monkeypatch.setattr(ContactFeedback, "command", original)
    ctl = TangentialCorrection(1., access="evaluator_only")
    cmd, info = ctl.command([0,0,0,0],dict(block_angle_unwrapped=0.,
        block_velocity=[0.,0.],block_angular_velocity=0.),[0]*7,2,access="evaluator_only")
    meta = info["tangential_control"]
    assert ctl.previous == 1
    assert meta["applied"][1] == pytest.approx(meta["original"][1])
    assert abs(meta["applied"][0]) == pytest.approx(.5)
    assert max(abs(cmd)) <= .40000001


def test_pre_speed_cap_property_is_not_whole_vector_nonreversal():
    d, c, n = np.array([0.,1.]), np.array([0.,-10.]), np.array([0.,1.])
    out = limit_tangent(c,d,n)
    assert d @ (d+out) < 0


def test_privileged_access_remains_required():
    with pytest.raises(ValueError): TangentialCorrection(0.,access="actor")
