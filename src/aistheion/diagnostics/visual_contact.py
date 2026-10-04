"""Image-based proximity/motion proxies, not physical contact labels."""
from __future__ import annotations
import numpy as np

PALETTE = np.array([[119.,136.,153.],[142.8,163.2,183.6]])


def visual_statistics(rgb, agent_xy, thresholds=(20.,25.,35.)):
    rgb=np.asarray(rgb);agent=np.asarray(agent_xy,dtype=np.float64)
    if rgb.ndim!=3 or rgb.shape[0]!=3 or rgb.dtype!=np.uint8 or min(rgb.shape[1:])<8:
        raise ValueError("expected CHW uint8 RGB")
    if agent.shape!=(2,) or not np.isfinite(agent).all():
        raise ValueError("expected finite agent canvas coordinates")
    if not thresholds or any(not np.isfinite(t) or t<=0 for t in thresholds):
        raise ValueError("positive finite color thresholds required")
    difference=rgb.astype(np.float64)[None]-PALETTE[:,:,None,None]
    distance=np.sqrt(np.sum(difference*difference,axis=1)).min(0)
    result={}
    for threshold in thresholds:
        ys,xs=np.nonzero(distance<=threshold)
        key=str(int(threshold))
        if len(xs)<8:
            result[key]={"found":False,"mass":len(xs),"centroid":None,"agent_surface_distance":None}
            continue
        points=np.column_stack(((xs+.5)*512/rgb.shape[2],(ys+.5)*512/rgb.shape[1]))
        result[key]={"found":True,"mass":len(xs),"centroid":points.mean(0).tolist(),
                     "agent_surface_distance":float(np.linalg.norm(points-agent,axis=1).min())}
    return result


def interval_proxies(features, *, horizon=4, near_distance=25., motion_distance=5.):
    """Every consecutive H-step interval; no crossing episode boundaries."""
    if type(horizon) is not int or horizon<1 or not np.isfinite([near_distance,motion_distance]).all() or min(near_distance,motion_distance)<=0:
        raise ValueError("invalid proxy horizon or threshold")
    result=[]
    for start in range(max(0,len(features)-horizon)):
        block=features[start:start+horizon+1]
        valid=all(x["found"] for x in block)
        movement=float(np.linalg.norm(np.array(block[-1]["centroid"])-block[0]["centroid"])) if valid else None
        near=any(x["found"] and x["agent_surface_distance"]<=near_distance for x in block)
        result.append({"valid":valid,"near":bool(near),"centroid_displacement":movement,
                       "motion":valid and movement>=motion_distance,
                       "near_and_motion":valid and near and movement>=motion_distance})
    return result


def window_exposure(length, *, context=16, stride=8, horizon=4):
    """Count how often each H-step target occurs in the exact window index."""
    if any(type(v) is not int for v in (length,context,stride,horizon)) or not 1<=horizon<=context or stride<1 or length<0:
        raise ValueError("invalid window contract")
    counts=np.zeros(max(0,length-horizon+1),dtype=np.int64)
    starts=list(range(0,length-context+1,stride))
    for start in starts:
        counts[start:start+context-horizon+1]+=1
    return starts,counts


def proxy_counts(rows,weights=None):
    weights=np.ones(len(rows),dtype=np.int64) if weights is None else np.asarray(weights)
    if weights.shape!=(len(rows),) or np.any(weights<0):
        raise ValueError("one nonnegative weight per interval required")
    return {"intervals":int(weights.sum()),
            **{key:int(sum(int(w) for r,w in zip(rows,weights) if r[key]))
               for key in ("valid","near","motion","near_and_motion")}}
