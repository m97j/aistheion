"""Analytic and interface checks; no native physics or outcome search."""
import numpy as np
import pytest
from aistheion.control.contact_feedback import ContactFeedback
from aistheion.control.contact_correction import (
    ContactCorrection, bounded_correction, edge_distance,
)


def test_bound_and_nonreversal_random_vectors():
    rng = np.random.default_rng(8100)
    for _ in range(400):
        c = rng.normal(size=2) * 10 ** rng.uniform(-6, 6)
        d = rng.normal(size=2) * 10 ** rng.uniform(-6, 6)
        bounded = bounded_correction(c, d)
        assert np.linalg.norm(bounded) <= .5 * np.linalg.norm(d) * (1 + 1e-14)
        assert d @ (d + bounded) >= .5 * (d @ d) - 1e-12 * (d @ d)
        if np.linalg.norm(c) <= .5 * np.linalg.norm(d):
            np.testing.assert_array_equal(bounded, c)


def test_zero_impulse_and_zero_correction():
    np.testing.assert_array_equal(bounded_correction([2, -3], [0, 0]), [0, 0])
    np.testing.assert_array_equal(bounded_correction([0, 0], [2, 3]), [0, 0])


@pytest.mark.parametrize("q,expected", [([0, -15], 15), ([63, -4], 5), ([0, 0], 0)])
def test_finite_edge_not_infinite_line(q, expected):
    assert edge_distance(q, 1) == pytest.approx(expected)


@pytest.mark.parametrize("distance,active", [(15., True), (15.0000005, True), (15.000002, False), (20., False)])
def test_only_contact_gate_changes_push(monkeypatch, distance, active):
    original_velocity = np.array([100., 20.])
    original_command = np.array([.1, .2], np.float32)
    def original(self, proprio, state, goal, tick, *, access):
        self.previous = 1
        return original_command.copy(), dict(mode="push", tick=tick, contact_id=1,
            local_agent=[6., -distance], force_coefficients=[10., 0.],
            desired_agent_velocity=original_velocity.tolist())
    monkeypatch.setattr(ContactFeedback, "command", original)
    ctl = ContactCorrection(1., access="evaluator_only")
    cmd, info = ctl.command([0, 0, 0, 0],
        dict(block_angle_unwrapped=0., block_velocity=[0., 0.], block_angular_velocity=0.),
        [0] * 7, 2, access="evaluator_only")
    assert ctl.previous == 1
    assert info["correction_control"]["gate_active"] == active
    if not active:
        np.testing.assert_array_equal(cmd, original_command)
        np.testing.assert_array_equal(info["desired_agent_velocity"], original_velocity)
    else:
        assert np.linalg.norm(info["correction_control"]["applied"]) <= .5000000001
        assert np.linalg.norm(info["desired_agent_velocity"]) <= 140.00000001


@pytest.mark.parametrize("mode", ["shared_prefix", "approach", "retreat"])
def test_nonpush_exact_passthrough(monkeypatch, mode):
    cmd, trace = np.array([.1, -.2], np.float32), dict(mode=mode)
    monkeypatch.setattr(ContactFeedback, "command", lambda *args, **kwargs: (cmd, trace))
    out, result = ContactCorrection(0., access="evaluator_only").command(
        None, None, None, 2, access="evaluator_only")
    assert out is cmd and result is trace


def test_rejects_invalid_components_and_access():
    with pytest.raises(ValueError):
        bounded_correction([np.nan, 0], [1, 2])
    with pytest.raises(ValueError):
        edge_distance([0, 0], 24)
    with pytest.raises(ValueError):
        ContactCorrection(0., access="actor")
