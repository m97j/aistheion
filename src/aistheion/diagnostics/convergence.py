"""Cross-model convergence readings (P006): calibrated mutual nearest-neighbour alignment and the commutation error.

Two independently trained models are compared on the same probe inputs (rows aligned across models).

* ``mutual_knn``: the mean fraction of shared k nearest neighbours of every row (Huh et al. 2024, the Platonic
  Representation Hypothesis), on per-model centered, unit-normalized rows (cosine). Chance is k / (n - 1).
* ``calibrated_alignment``: the permutation null of Groeger, Wen and Brbic (ICML 2026): the rows of the second model
  are permuted (one permutation per draw, applied to every slot that is aggregated, so the aggregate is calibrated as a
  whole); the critical value is the order statistic ceil((1 - alpha)(K + 1)) of the observed and null scores, the p-value
  is (1 + #{null >= observed}) / (K + 1), and the calibrated score is max((observed - tau) / (1 - tau), 0). Neighbourhood
  scores depend on the number of rows (Koepke et al. 2026): compare only at equal n and k.
* ``commutation_error``: a ridge map fitted on observational rows only, applied to the effect of an input intervention:
  sum ||f(x_do) - f(x) - (y_do - y)||^2 / sum ||y_do - y||^2. Zero means the cross-model map carries the intervention's
  effect exactly (the two models represent it alike); one means the map does no better than predicting no effect.

Evaluator-only diagnostics: they read stored representations and never train or select a policy.
"""
from __future__ import annotations

import math

import numpy as np


def unit_rows(x):
    """Center the rows over the probe set, then scale every row to unit length (cosine geometry)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) < 3:
        raise ValueError("representations must be [n, d] with n >= 3")
    x = x - x.mean(axis=0, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def knn_indices(x, k):
    """[n, k] indices of every row's k most cosine-similar other rows (ties broken by row index)."""
    u = unit_rows(x)
    n = len(u)
    if type(k) is not int or not 1 <= k < n - 1:
        raise ValueError("k must be an integer in [1, n - 2]")
    similarity = u @ u.T
    np.fill_diagonal(similarity, -np.inf)
    return np.argsort(-similarity, axis=1, kind="stable")[:, :k]


def _membership(indices, n):
    member = np.zeros((len(indices), n), dtype=bool)
    member[np.arange(len(indices))[:, None], indices] = True
    return member


def _overlap(member_x, knn_y, permutation=None):
    """Mean shared-neighbour fraction between x and y[permutation] from x's membership and y's neighbour indices."""
    n, k = knn_y.shape
    if permutation is None:
        neighbours = knn_y
    else:
        inverse = np.empty(n, dtype=np.int64)
        inverse[permutation] = np.arange(n)
        neighbours = inverse[knn_y[permutation]]
    return float(member_x[np.arange(n)[:, None], neighbours].sum()) / (n * k)


def mutual_knn(x, y, k=10):
    """Mutual k-nearest-neighbour alignment of two [n, d_x], [n, d_y] representations of the same n inputs."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) != len(y):
        raise ValueError("the two representations must describe the same rows")
    return _overlap(_membership(knn_indices(x, k), len(x)), knn_indices(y, k))


def calibrated_alignment(xs, ys, k=10, permutations=200, alpha=0.05, seed=0):
    """Aggregation-aware permutation calibration of the slot-averaged mutual-kNN alignment.

    ``xs`` and ``ys`` are equal-length lists of [n, d] arrays (one per slot) whose rows name the same n units in the
    same order (the units are exchangeable under the null); one permutation of the units is applied to every slot of
    ``ys`` per null draw.
    """
    if len(xs) != len(ys) or not xs:
        raise ValueError("xs and ys must be equal-length nonempty lists of slots")
    n = len(xs[0])
    if any(len(a) != n or len(b) != n for a, b in zip(xs, ys)):
        raise ValueError("every slot must hold the same n rows in both models")
    if type(permutations) is not int or permutations < 19:
        raise ValueError("at least 19 permutations are needed for alpha 0.05")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    members = [_membership(knn_indices(a, k), n) for a in xs]
    neighbours = [knn_indices(b, k) for b in ys]

    def score(permutation):
        return float(np.mean([_overlap(m, nb, permutation) for m, nb in zip(members, neighbours)]))

    per_slot = [_overlap(m, nb) for m, nb in zip(members, neighbours)]
    observed = float(np.mean(per_slot))
    rng = np.random.default_rng(seed)
    null = np.array([score(rng.permutation(n)) for _ in range(permutations)])
    combined = np.sort(np.concatenate([[observed], null]))
    tau = float(combined[math.ceil((1 - alpha) * (permutations + 1)) - 1])
    p_value = (1 + int((null >= observed).sum())) / (permutations + 1)
    calibrated = max((observed - tau) / (1 - tau), 0.0) if tau < 1 else 0.0
    return {"raw": observed, "per_slot": per_slot, "tau": tau, "p_value": p_value, "calibrated": calibrated,
            "null_mean": float(null.mean()), "null_sd": float(null.std()), "chance": k / (n - 1),
            "n": n, "k": k, "slots": len(xs), "permutations": permutations, "alpha": alpha, "seed": seed}


def _ridge(x, y, strength):
    """Ridge solution on centered data: (X^T X + strength * trace(X^T X) / d I)^-1 X^T Y."""
    gram = x.T @ x
    scale = np.trace(gram) / gram.shape[0]
    return np.linalg.solve(gram + strength * scale * np.eye(gram.shape[0]), x.T @ y)


def fit_ridge_map(x, y, groups, strengths=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0), folds=4):
    """A linear map y ~ x (intercept, standardized x) with the ridge strength chosen by grouped cross-validation.

    ``groups`` names every row's group (e.g. its family); whole groups form the folds (sorted group order, round robin),
    so a fold never shares a scene with its training rows. The strength is relative to the mean eigenvalue of the
    standardized Gram matrix. Returns the refit map on all rows with the chosen strength and every fold error.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    groups = np.asarray(groups)
    if len(x) != len(y) or len(x) != len(groups):
        raise ValueError("x, y and groups must describe the same rows")
    names = sorted(set(groups.tolist()))
    if len(names) < folds:
        raise ValueError("fewer groups than folds")
    fold_of = {name: i % folds for i, name in enumerate(names)}
    fold = np.array([fold_of[g] for g in groups.tolist()])
    mean_x, scale_x = x.mean(axis=0), x.std(axis=0) + 1e-8
    xs = (x - mean_x) / scale_x
    errors = {}
    for strength in strengths:
        residual = total = 0.0
        for f in range(folds):
            train, test = fold != f, fold == f
            xm, ym = xs[train].mean(axis=0), y[train].mean(axis=0)
            weight = _ridge(xs[train] - xm, y[train] - ym, strength)
            prediction = (xs[test] - xm) @ weight + ym
            residual += float(((prediction - y[test]) ** 2).sum())
            total += float(((y[test] - ym) ** 2).sum())
        errors[strength] = residual / total if total > 0 else math.inf
    chosen = min(strengths, key=lambda s: (errors[s], -s))
    xm, ym = xs.mean(axis=0), y.mean(axis=0)
    weight = _ridge(xs - xm, y - ym, chosen)
    return {"mean_x": mean_x, "scale_x": scale_x, "center": xm, "weight": weight, "bias": ym,
            "strength": chosen, "cv_errors": {str(s): e for s, e in errors.items()}}


def apply_map(fitted, x):
    xs = (np.asarray(x, dtype=np.float64) - fitted["mean_x"]) / fitted["scale_x"]
    return (xs - fitted["center"]) @ fitted["weight"] + fitted["bias"]


def map_error(fitted, x, y):
    """Normalized squared error of the map on [n, d] rows: sum ||f(x) - y||^2 / sum ||y - mean(y)||^2 (1 - R^2)."""
    y = np.asarray(y, dtype=np.float64)
    denominator = float(((y - y.mean(axis=0)) ** 2).sum())
    return float(((apply_map(fitted, x) - y) ** 2).sum()) / denominator if denominator > 0 else math.nan


def intervention_effect(observed, intervened):
    """Relative size of an intervention's effect: sum ||z_do - z||^2 / sum ||z - mean(z)||^2."""
    observed, intervened = np.asarray(observed, dtype=np.float64), np.asarray(intervened, dtype=np.float64)
    denominator = float(((observed - observed.mean(axis=0)) ** 2).sum())
    return float(((intervened - observed) ** 2).sum()) / denominator if denominator > 0 else math.nan


def commutation_error(fitted, x_observed, x_intervened, y_observed, y_intervened):
    """sum ||f(x_do) - f(x) - (y_do - y)||^2 / sum ||y_do - y||^2 for a map fitted on observational rows only."""
    carried = apply_map(fitted, x_intervened) - apply_map(fitted, x_observed)
    effect = np.asarray(y_intervened, dtype=np.float64) - np.asarray(y_observed, dtype=np.float64)
    denominator = float((effect ** 2).sum())
    return float(((carried - effect) ** 2).sum()) / denominator if denominator > 0 else math.nan
