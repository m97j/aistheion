"""Offline candidate-response and finite-bank cost diagnostics, not a policy."""
import numpy as np


def center(value):
    x = np.asarray(value, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("at least two finite candidate vectors required")
    return x - x.mean(0, keepdims=True)


def response(prediction, target):
    p, y = center(prediction), center(target)
    if p.shape != y.shape:
        raise ValueError("paired candidate coordinates required")
    pp, yy = np.mean(np.sum(p*p,1)), np.mean(np.sum(y*y,1))
    error = np.mean(np.sum((p-y)**2,1))
    dot = np.mean(np.sum(p*y,1))
    return {"prediction_energy":float(pp),"target_energy":float(yy),"centered_error":float(error),
            "inner_product":float(dot),"prediction_rms":float(np.sqrt(pp)),
            "target_rms":float(np.sqrt(yy)),"spread_ratio":float(np.sqrt(pp/yy)) if yy>0 else None,
            "explained_fraction":float(1-error/yy) if yy>0 else None,
            "cosine":float(dot/np.sqrt(pp*yy)) if pp*yy>0 else None}


def aggregate_response(rows):
    if not rows:
        raise ValueError("nonempty group responses required")
    keys=("prediction_energy","target_energy","centered_error","inner_product")
    avg={k:float(np.mean([r[k] for r in rows])) for k in keys}
    pp,yy,error,dot=(avg[k] for k in keys)
    return {**avg,"prediction_rms":float(np.sqrt(pp)),"target_rms":float(np.sqrt(yy)),
            "spread_ratio":float(np.sqrt(pp/yy)) if yy>0 else None,
            "explained_fraction":float(1-error/yy) if yy>0 else None,
            "cosine":float(dot/np.sqrt(pp*yy)) if pp*yy>0 else None}


def mean_residual_swaps(prediction, target):
    """Oracle coordinate interventions; actual future target information is used."""
    p,y=np.asarray(prediction),np.asarray(target)
    center(p);center(y)
    if p.shape!=y.shape:
        raise ValueError("paired candidate coordinates required")
    pm,ym=p.mean(0,keepdims=True),y.mean(0,keepdims=True)
    pc,yc=p-pm,y-ym
    return {"pred_mean_pred_residual":pm+pc,"pred_mean_true_residual":pm+yc,
            "true_mean_pred_residual":ym+pc,"true_mean_true_residual":ym+yc}


def cost_summary(cost, physical_distance):
    """Physical outcomes score a fixed vector of costs; they never set costs."""
    c,d=np.asarray(cost,dtype=float),np.asarray(physical_distance,dtype=float)
    if c.ndim!=1 or c.shape!=d.shape or len(c)<2 or not np.isfinite(c).all() or not np.isfinite(d).all():
        raise ValueError("paired finite candidate costs and evaluator distances required")
    order=np.argsort(c,kind="stable");chosen=int(order[0])
    best=np.flatnonzero(d<=d.min()+1e-8)
    return {"selected":chosen,"regret":float(d[chosen]-d.min()),"physical_distance":float(d[chosen]),
            "top_two_margin":float(c[order[1]]-c[order[0]]),"cost_range":float(np.ptp(c)),
            "cost_advantage_over_physical_best":float(c[best].min()-c[chosen]),
            "near_tied_minimum_1e7":int(np.sum(c<=c.min()+1e-7))}


def routing(actual_readout, predicted_at_true_mean, true_at_predicted_mean):
    """Engineering routing only; never changes a scientific adoption criterion."""
    readable=actual_readout["explained_fraction"] is not None and actual_readout["explained_fraction"]>=.5
    weak=predicted_at_true_mean["spread_ratio"] is not None and predicted_at_true_mean["spread_ratio"]<.5
    responsive=true_at_predicted_mean["spread_ratio"] is not None and true_at_predicted_mean["spread_ratio"]>=.5
    if readable and weak and responsive:
        return "qualify_candidate_centered_supervision"
    if not readable:
        return "requalify_readout_candidate_information"
    return "inspect_coordinate_operating_point_before_training"
