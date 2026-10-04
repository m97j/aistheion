"""Mean/residual diagnostics and finite-population candidate estimators."""
import numpy as np
import torch


def position_terms(prediction, labels):
    """One complete prefix group; squared coordinate losses scaled by 256."""
    if prediction.ndim != 2 or prediction.shape[1] != 2 or labels.shape != prediction.shape or len(prediction) < 2:
        raise ValueError("at least two paired 2D candidates required")
    if labels.device != prediction.device:
        raise ValueError("coordinate devices differ")
    p, y = prediction.float(), labels.detach().float()
    if not torch.isfinite(p).all() or not torch.isfinite(y).all():
        raise ValueError("nonfinite coordinates")
    error = (p - y) / 256
    mean = error.mean(0)
    return {"endpoint":error.square().mean(), "mean":mean.square().mean(),
            "centered":(error-mean).square().mean()}


def subset_correction(population, sample):
    """Uniform sampling without replacement; finite-bank variance uses 1/N.

    E[mean_sample((e-mean_sample(e))^2)] =
    N*(m-1)/(m*(N-1)) * mean_population((e-mean_population(e))^2).
    The reciprocal corrects both the value and its parameter gradient.
    """
    if type(population) is not int or type(sample) is not int or not 2 <= sample <= population:
        raise ValueError("integer population >= sample >= 2 required")
    return sample * (population - 1) / (population * (sample - 1))


def error_decomposition(prediction, target, groups):
    p, y, g = np.asarray(prediction, dtype=np.float64), np.asarray(target, dtype=np.float64), np.asarray(groups)
    if p.ndim != 2 or p.shape[1] != 2 or y.shape != p.shape or g.shape != (len(p),) or not len(p):
        raise ValueError("aligned coordinates and groups required")
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite coordinates")
    rows = []
    for identity in sorted(set(g)):
        a, b = p[g == identity], y[g == identity]
        e = a-b; mean = e.mean(0)
        rows.append({"group":str(identity), "count":len(a),
                     "total_mse":float(np.mean(np.sum(e*e, 1))),
                     "mean_mse":float(mean@mean),
                     "centered_mse":float(np.mean(np.sum((e-mean)**2, 1))),
                     "predicted_spread_mse":float(np.mean(np.sum((a-a.mean(0))**2, 1))),
                     "target_spread_mse":float(np.mean(np.sum((b-b.mean(0))**2, 1)))})
    keys = ("total_mse","mean_mse","centered_mse","predicted_spread_mse","target_spread_mse")
    result = {k:float(np.mean([r[k] for r in rows])) for k in keys}
    result["groups"] = rows
    result["identity_error"] = abs(result["total_mse"]-result["mean_mse"]-result["centered_mse"])
    return result


def vector_summary(vectors, target):
    """Finite Monte Carlo error about the exact population gradient."""
    x = np.asarray(vectors, dtype=np.float64); t = np.asarray(target, dtype=np.float64)
    if x.ndim != 2 or t.shape != x.shape[1:] or len(x) < 2:
        raise ValueError("gradient draws and population vector required")
    if not np.isfinite(x).all() or not np.isfinite(t).all():
        raise ValueError("nonfinite gradients")
    error = x-t
    return {"draws":len(x), "mean_squared_error":float(np.mean(np.sum(error**2,1))),
            "empirical_bias_squared":float(np.sum(error.mean(0)**2)),
            "sample_variance_trace":float(np.sum(np.var(x,axis=0,ddof=1))),
            "population_norm_squared":float(t@t)}


def routing(sampler, decomposition, conflicts):
    """Predeclared engineering priority; never a scientific adoption gate."""
    full = sampler["full_group"]
    independent = sampler["independent49"]
    diverse = sampler["diverse7x7"]
    variance = (full["base"]["mean_squared_error"] >= 2*independent["base"]["mean_squared_error"]
                and diverse["base"]["mean_squared_error"] <= .5*full["base"]["mean_squared_error"]
                and diverse["centered"]["mean_squared_error"] <= .5*full["centered"]["mean_squared_error"])
    mean_drift = all(decomposition[str(s)+"_centered"]["mean_mse"] >=
                     2*decomposition[str(s)+"_base"]["mean_mse"] for s in (5114,5115))
    antagonistic = all(conflicts[str(s)+"_centered"] < 0 for s in (5114,5115))
    if variance:
        route = "qualify_group_diversity_only"
    elif mean_drift and antagonistic:
        route = "qualify_mean_preservation_only"
    else:
        route = "inconclusive_no_new_training"
    return {"priority":route, "sampler_noise_criterion":variance,
            "both_mean_drift":mean_drift, "both_negative_mean_centered_cosine":antagonistic,
            "scientific_adoption":False}

