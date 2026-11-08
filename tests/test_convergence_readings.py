"""P006 convergence readings: mutual-kNN alignment, its permutation calibration and the commutation error."""
import numpy as np
import pytest

from aistheion.diagnostics.convergence import (_membership, _overlap, apply_map, calibrated_alignment,
    commutation_error, fit_ridge_map, intervention_effect, knn_indices, map_error, mutual_knn)


def data(n=120, d=12, seed=0):
    return np.random.default_rng(seed).normal(size=(n, d))


def test_mutual_knn_is_one_under_rotation_and_scaling_and_near_chance_for_independent_rows():
    x = data()
    q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(12, 12)))
    assert mutual_knn(x, x) == 1.0
    assert mutual_knn(x, 3.0 * x @ q + 5.0) == pytest.approx(1.0)
    chance = [mutual_knn(x, data(seed=s), k=10) for s in range(2, 12)]
    assert abs(np.mean(chance) - 10 / 119) < 0.03


def test_permuted_overlap_equals_the_overlap_with_permuted_rows():
    x, y = data(seed=3), data(seed=3) + 0.5 * data(seed=4)
    rng = np.random.default_rng(5)
    member, knn_y = _membership(knn_indices(x, 7), len(x)), knn_indices(y, 7)
    for _ in range(5):
        permutation = rng.permutation(len(x))
        assert _overlap(member, knn_y, permutation) == pytest.approx(mutual_knn(x, y[permutation], k=7))


def test_calibration_separates_shared_structure_from_independence():
    xs = [data(seed=s) for s in (10, 11)]
    shared = calibrated_alignment(xs, [x + 0.1 * data(seed=20 + i) for i, x in enumerate(xs)], k=10, permutations=99)
    assert shared["p_value"] == pytest.approx(1 / 100) and shared["calibrated"] > 0.5
    assert shared["tau"] < 0.25 and shared["chance"] == pytest.approx(10 / 119)
    independent = calibrated_alignment(xs, [data(seed=30), data(seed=31)], k=10, permutations=99)
    assert independent["calibrated"] < 0.05 and independent["p_value"] > 0.01
    with pytest.raises(ValueError):
        calibrated_alignment(xs, xs[:1])


def test_ridge_map_recovers_a_linear_relation_and_the_commutation_error_reads_it():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(400, 10)); a = rng.normal(size=(10, 6))
    y = x @ a + 0.3 + 0.01 * rng.normal(size=(400, 6))
    groups = np.repeat(np.arange(40), 10)
    fitted = fit_ridge_map(x, y, groups)
    assert map_error(fitted, x, y) < 1e-3
    x_do = x + rng.normal(size=x.shape)
    assert commutation_error(fitted, x, x_do, y, x_do @ a + 0.3) < 1e-3
    unrelated = y + rng.normal(size=y.shape)
    assert commutation_error(fitted, x, x_do, y, unrelated) > 0.9
    assert commutation_error(fitted, x, x, y, unrelated) == pytest.approx(1.0)
    assert intervention_effect(y, y) == 0.0 and intervention_effect(x, x_do) > 0.5
    assert apply_map(fitted, x).shape == y.shape


def test_ridge_strength_is_chosen_by_grouped_cross_validation():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(60, 50)); y = x[:, :1] + rng.normal(size=(60, 1))
    fitted = fit_ridge_map(x, y, np.repeat(np.arange(12), 5))
    assert fitted["strength"] >= 1e-2  # few rows, many dimensions: the noise must be shrunk
    with pytest.raises(ValueError):
        fit_ridge_map(x, y, np.repeat(np.arange(2), 30))
