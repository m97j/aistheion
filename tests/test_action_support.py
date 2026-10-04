"""Contract tests for episode-separated observable support diagnostics."""
import numpy as np
import pytest
from aistheion.diagnostics.action_support import (
    pd_tick, pd_position_prediction, observable_groups, nearest_distances,
    episode_quantile, fit_support, score_support,
)


def test_pd_recurrence_matches_independent_micro_simulation_and_detects_shift():
    rng = np.random.default_rng(48)
    actions = rng.uniform(100, 400, (30, 2))
    pos, vel = np.array([210., 220.]), np.array([12., -9.])
    history = [pos.copy()]
    for action in actions:
        for _ in range(10):
            vel += (100*(action-pos)-20*vel)*.01
            pos += vel*.01
        history.append(pos.copy())
    history = np.array(history)
    for lag in (-1, 0, 1):
        t, pred = pd_position_prediction(history, actions, lag)
        error = np.max(abs(pred-history[t+1]))
        assert (error < 1e-10) if lag == 0 else (error > 1)
    m, b = pd_tick()
    np.testing.assert_allclose(m@np.array([210., 12.])+b*actions[0, 0],
                               [history[1, 0], (m@np.array([210., 12.])+b*actions[0, 0])[1]])


def test_exclusion_is_whole_episode_not_same_row():
    x = np.array([[0.], [.01], [10.], [11.]])
    e = np.array(["a", "a", "b", "b"])
    np.testing.assert_allclose(nearest_distances(x, x, e, e), [10, 9.99, 9.99, 10.99])
    with pytest.raises(ValueError, match="cross-episode"):
        nearest_distances(x, x, np.zeros(4), np.zeros(4))


def test_episode_equal_quantile_resists_unequal_episode_size():
    assert episode_quantile([0]*100+[10], ["a"]*100+["b"], .75) == 10


def test_future_actions_cannot_change_geometry_or_history():
    h = np.arange(36).reshape(2, 18)/100
    a, b = observable_groups(h, np.zeros((2, 8))), observable_groups(h, np.ones((2, 8)))
    for name in list(a)[:4]:
        np.testing.assert_array_equal(a[name], b[name])
    assert np.all(b["future_absolute_targets"]-a["future_absolute_targets"] == 256)
    np.testing.assert_array_equal(a["future_target_increments"], b["future_target_increments"])


def test_fit_not_changed_by_query_and_marginal_support_is_separate():
    x = np.array([[0., 0.], [1., 1.], [2., 2.], [3., 3.]])
    fit = fit_support(x, ["a", "b", "c", "d"])
    before = fit["mean"].copy()
    d, flagged, outside = score_support([[100., 100.], [0., 3.]], fit)
    np.testing.assert_array_equal(fit["mean"], before)
    assert outside.tolist() == [True, False]
    assert d[0] > d[1] and flagged[0]


@pytest.mark.parametrize("lag", [-2, 2])
def test_invalid_timing_contract(lag):
    with pytest.raises(ValueError):
        pd_position_prediction(np.zeros((6, 2)), np.zeros((5, 2)), lag)
