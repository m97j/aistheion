"""Native direct-probe scoring; physical outcomes never enter action costs."""
import numpy as np
from aistheion.control.cost_diagnostics import ranking_diagnostic

def history_features(centroids, proprio, applied):
    """Exactly two prior transitions; missing history is unsupported, not padded."""
    c=np.asarray(centroids,dtype=np.float64);p=np.asarray(proprio,dtype=np.float64)
    a=np.asarray(applied,dtype=np.float64)
    if c.shape!=(3,2) or p.shape!=(3,2) or a.shape!=(2,2):
        raise ValueError("three real observations and two executed actions required")
    if not all(np.isfinite(x).all() for x in (c,p,a)):raise ValueError("nonfinite history")
    block=c[-1]/256-1;agent=p[-1]
    return np.concatenate((block,agent,agent-block,(np.diff(c,axis=0)/256).ravel(),
                           np.diff(p,axis=0).ravel(),(a-agent).ravel()))

def probe_inputs(belief, actions, history=None):
    """One frozen belief, shared absolute candidate actions, optional real history."""
    b=np.asarray(belief,dtype=np.float64).reshape(-1)
    a=np.asarray(actions,dtype=np.float64)
    if b.shape!=(192,) or a.ndim!=3 or a.shape[1:]!=(4,2):
        raise ValueError("T36 width192 and H4 candidates required")
    if not np.isfinite(b).all() or not np.isfinite(a).all() or np.any(abs(a)>1):
        raise ValueError("finite model-space inputs required")
    base=np.repeat(b[None],len(a),axis=0);future=a.reshape(len(a),8)
    out={"belief_history":np.c_[base,np.zeros_like(future)],
         "belief_first":np.c_[base,np.tile(future[:,:2],(1,4))],
         "belief_future":np.c_[base,future]}
    if history is not None:
        h=np.asarray(history,dtype=np.float64)
        if h.shape!=(18,) or not np.isfinite(h).all():raise ValueError("18 finite history features required")
        coord=np.zeros_like(base);coord[:,:18]=h
        out.update(coordinate_history=np.c_[coord,np.zeros_like(future)],
                   coordinate_future=np.c_[coord,future])
    return out

def image_action_cost(displacement, anchor, goal, relative, penalty=.001):
    """Image-only centroid cost with the existing normalized action penalty."""
    d=np.asarray(displacement,dtype=np.float64);a=np.asarray(anchor);g=np.asarray(goal)
    r=np.asarray(relative,dtype=np.float64)
    if d.ndim!=2 or d.shape[1]!=2 or a.shape!=(2,) or g.shape!=(2,) or r.shape!=(len(d),4,2):
        raise ValueError("candidate and image-coordinate shapes disagree")
    if not all(np.isfinite(x).all() for x in (d,a,g,r)):raise ValueError("nonfinite action cost")
    return np.mean(((a+d-g)/256)**2,axis=-1)+penalty*np.mean(r*r,axis=(1,2))

def score_case(predicted, actual, anchor, goal, relative, distances, count=41):
    """Bank evaluation, never a closed-loop success estimate."""
    p=np.asarray(predicted)[:count];y=np.asarray(actual)[:count]
    if p.shape!=y.shape or p.shape!=(count,2):raise ValueError("paired candidate displacement required")
    pc=image_action_cost(p,anchor,goal,np.asarray(relative)[:count])
    rc=image_action_cost(y,anchor,goal,np.asarray(relative)[:count])
    dist=np.asarray(distances)[:count]
    err=np.sum((p-y)**2,axis=-1);moving=np.linalg.norm(y,axis=-1)>5
    centered=(p-p.mean(0))-(y-y.mean(0))
    rank=ranking_diagnostic(pc,rc,dist)
    return {"mse":float(err.mean()),"moving5_mse":float(err[moving].mean()) if moving.any() else None,
        "moving5_count":int(moving.sum()),"case_mean_error":(p-y).mean(0).tolist(),
        "centered_mse":float(np.mean(np.sum(centered**2,axis=-1))),
        "prediction_spread":float(np.sqrt(np.mean(np.sum((p-p.mean(0))**2,axis=-1)))),
        "actual_spread":float(np.sqrt(np.mean(np.sum((y-y.mean(0))**2,axis=-1)))),
        "hold_distance":float(dist[0]),"uniform_bank_distance":float(dist.mean()),
        "ranking":rank}
