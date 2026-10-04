"""Audit coordinate contracts and the coverage of a fixed finite-step search."""
import numpy as np


def normalize_agent_xy(raw):
    a=np.asarray(raw,dtype=np.float32)
    if a.ndim<1 or a.shape[-1]!=2 or not np.isfinite(a).all():
        raise ValueError("finite agent XY coordinates required")
    return a/np.float32(256)-np.float32(1)


def validate_h4(proprio,actions,timestamps,anchors):
    p,a,t=np.asarray(proprio),np.asarray(actions),np.asarray(timestamps)
    ix=np.asarray(anchors)
    if p.ndim!=2 or p.shape[1]!=2 or a.shape!=(len(p)-1,2) or t.shape!=(len(p),):
        raise ValueError("T+1 observations and T XY actions required")
    if not all(np.isfinite(x).all() for x in (p,a,t)) or np.any(np.diff(t)<=0):
        raise ValueError("finite arrays and strictly increasing observation clock required")
    if ix.ndim!=1 or ix.dtype.kind not in "iu" or not len(ix) or min(ix)<0 or max(ix)+4>=len(p):
        raise ValueError("complete four-action windows required")
    if not np.allclose(t[ix+4]-t[ix],.4,rtol=0,atol=1e-4):
        raise ValueError("H4 must span four 0.1 second controls")
    return p[ix+4].copy(),np.stack([a[i:i+4] for i in ix])


def proprio_units(mse):
    if not np.isfinite(mse) or mse<0:raise ValueError("finite nonnegative MSE required")
    limit=1.001*mse+1e-10
    before=256*np.sqrt(2*mse);after=256*np.sqrt(2*limit)
    return {"mse":float(mse),"limit_mse":float(limit),
            "canvas_radial_rms":float(before),"limit_canvas_radial_rms":float(after),
            "allowed_canvas_radial_rms_increase":float(after-before),
            "allowed_canvas_squared_error_increase":float(2*256**2*(limit-mse))}


def constraint_slacks(before,after,norm,radius):
    """Nonnegative means the existing T60/T62 condition passes, in its own units."""
    s={"nonzero":norm-max(1e-3*radius,1e-8),
       "norm_budget":radius*(1+1e-4)+1e-7-norm}
    b,n=before["native"],after["native"]
    s["centered_progress"]=b["centered_mse"]-n["centered_mse"]-max(b["centered_mse"]*1e-4,1e-6)
    for k in ("endpoint_mean_mse","displacement_mean_mse"):
        s[k]=b[k]*(1+1e-6)+1e-8-n[k]
        s[k+"_strict_progress"]=b[k]-n[k]-max(b[k]*1e-6,1e-8)
    for domain in ("native","source"):
        for k in ("latent_mse","proprio_mse"):
            s[domain+"_"+k]=1.001*before[domain][k]+1e-10-after[domain][k]
    if not all(np.isfinite(v) for v in s.values()):raise ValueError("nonfinite constraint")
    return {k:float(v) for k,v in s.items()}


def secant_interval(alpha0,slack0,alpha1,slack1):
    """Intersect affine interpolants only; never certify the nonlinear model."""
    if not 0<alpha0<alpha1 or not np.isfinite([alpha0,alpha1]).all():
        raise ValueError("finite ordered positive scales required")
    if not slack0 or slack0.keys()!=slack1.keys():
        raise ValueError("same nonempty constraint identities required")
    low,high=0.,1.;lower_keys=[];upper_keys=[]
    for k in sorted(slack0):
        s0,s1=float(slack0[k]),float(slack1[k])
        if not np.isfinite([s0,s1]).all():raise ValueError("finite slacks required")
        d=s1-s0
        if d==0:
            if s0<0:return {"interval":None,"model":"affine_slacks_only","empty_constraint":k}
            continue
        root=-s0/d
        if d>0 and root>low:low=root;lower_keys=[k]
        elif d>0 and root==low:lower_keys.append(k)
        if d<0 and root<high:high=root;upper_keys=[k]
        elif d<0 and root==high:upper_keys.append(k)
    if low>high or low>1 or high<0:
        return {"interval":None,"model":"affine_slacks_only","empty_constraint":None}
    return {"interval":[float(alpha0+(alpha1-alpha0)*low),float(alpha0+(alpha1-alpha0)*high)],
            "model":"affine_slacks_only","lower_constraints":lower_keys,"upper_constraints":upper_keys}
