"""Observable action-contract diagnostics; no outcome-dependent feature fitting."""
import numpy as np


def pd_tick(kp=100.0, kv=20.0, dt=0.01, substeps=10):
    """Semi-implicit position/velocity update of a kinematic PD-controlled agent."""
    if dt <= 0 or substeps < 1 or int(substeps) != substeps:
        raise ValueError("positive timestep and integer substeps required")
    micro = np.array([[1-kp*dt*dt, dt*(1-kv*dt), kp*dt*dt],
                      [-kp*dt, 1-kv*dt, kp*dt], [0., 0., 1.]])
    total = np.linalg.matrix_power(micro, int(substeps))
    return total[:2, :2], total[:2, 2]


def pd_position_prediction(positions, actions, lag=0):
    """Eliminate unobserved velocity using two consecutive controlled ticks.

    Predict p[t+1] from p[t], p[t-1], u[t+lag], u[t-1+lag].
    All lags use the same interior anchors. This is a source-derived response
    check, not an estimated causal model of the dataset generation process.
    """
    p, u = np.asarray(positions, float), np.asarray(actions, float)
    if p.shape != (len(u)+1, 2) or u.ndim != 2 or u.shape[1] != 2 or lag not in (-1, 0, 1):
        raise ValueError("T actions, T+1 XY positions and lag -1/0/1 required")
    t = np.arange(2, len(u)-1)
    m, b = pd_tick()
    pred = np.trace(m)*p[t] - np.linalg.det(m)*p[t-1]
    pred += b[0]*u[t+lag] + (m[0, 1]*b[1]-m[1, 1]*b[0])*u[t-1+lag]
    return t, pred


def observable_groups(history, future):
    """Fixed low-dimensional groups in canvas units, using only actor inputs."""
    h, f = np.asarray(history, float), np.asarray(future, float)
    if h.ndim != 2 or h.shape[1] != 18 or f.shape != (len(h), 8):
        raise ValueError("18 real history and 8 future-action coordinates required")
    if not np.isfinite(h).all() or not np.isfinite(f).all():
        raise ValueError("finite observations and targets required")
    return {
        "absolute_geometry": (h[:, :4]+1)*256,
        "agent_minus_block": h[:, 4:6]*256,
        "last_observed_motion": np.c_[h[:, 8:10], h[:, 12:14]]*256,
        "previous_targets_relative_to_agent": h[:, 14:18]*256,
        "future_absolute_targets": (f+1)*256,
        "future_targets_relative_to_agent": (f-np.tile(h[:, 2:4], (1, 4)))*256,
        "future_target_increments": np.diff(f.reshape(-1, 4, 2), axis=1).reshape(-1, 6)*256,
    }


def nearest_distances(query, reference, query_episode=None, reference_episode=None, chunk=64):
    """Standardized RMS distance; optional exclusion of the entire same episode."""
    q, r = np.asarray(query, float), np.asarray(reference, float)
    if q.ndim != 2 or r.ndim != 2 or q.shape[1] != r.shape[1] or not len(r):
        raise ValueError("compatible nonempty reference matrix required")
    if not np.isfinite(q).all() or not np.isfinite(r).all():
        raise ValueError("finite features required")
    if (query_episode is None) != (reference_episode is None):
        raise ValueError("both episode vectors required for exclusion")
    out = []
    for start in range(0, len(q), chunk):
        x = q[start:start+chunk]
        distance = np.mean((x[:, None]-r[None])**2, axis=2)
        if query_episode is not None:
            if len(query_episode) != len(q) or len(reference_episode) != len(r):
                raise ValueError("episode lengths differ")
            distance[np.asarray(query_episode)[start:start+len(x), None] == np.asarray(reference_episode)[None]] = np.inf
        out.append(np.sqrt(distance.min(axis=1)))
    result = np.concatenate(out) if out else np.empty(0)
    if not np.isfinite(result).all():
        raise ValueError("no cross-episode reference exists")
    return result


def episode_quantile(values, episodes, quantile=.95):
    """Empirical inverse-CDF quantile with equal total weight per episode."""
    v, e = np.asarray(values, float), np.asarray(episodes)
    if v.ndim != 1 or len(v) != len(e) or not len(v) or not 0 <= quantile <= 1:
        raise ValueError("valid values, groups and quantile required")
    _, inverse, counts = np.unique(e, return_inverse=True, return_counts=True)
    weights = 1.0/counts[inverse]
    order = np.argsort(v, kind="stable")
    cdf = np.cumsum(weights[order])/weights.sum()
    return float(v[order[min(np.searchsorted(cdf, quantile), len(v)-1)]])


def fit_support(reference, episodes):
    """Fit only on designated fit episodes. Threshold is descriptive, not an OOD test."""
    x = np.asarray(reference, float)
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 1.0)  # one-canvas-unit floor fixed before results
    z = (x-mean)/scale
    loo = nearest_distances(z, z, episodes, episodes)
    return {"mean": mean, "scale": scale, "reference": z,
            "minimum": x.min(0), "maximum": x.max(0),
            "threshold": episode_quantile(loo, episodes), "loo": loo}


def score_support(values, fit):
    x = np.asarray(values, float)
    distance = nearest_distances((x-fit["mean"])/fit["scale"], fit["reference"])
    outside = np.any((x < fit["minimum"]-1e-6) | (x > fit["maximum"]+1e-6), axis=1)
    return distance, distance > fit["threshold"], outside
