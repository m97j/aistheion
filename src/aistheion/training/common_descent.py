"""Certified common descent for three objectives with a fixed step-norm budget."""
from itertools import combinations
import numpy as np
import torch
from .projected_step import parameter_vector,set_parameter_vector,fit_acceptance
from ..diagnostics.mean_target import restore_probe_state


def common_direction(gradients,required_margin=.01):
    """Minimum-norm point in a normalized gradient hull; return a unit descent."""
    g=np.asarray(gradients,dtype=np.float64)
    if g.ndim!=2 or not 1<=len(g)<=3 or not g.shape[1] or not np.isfinite(g).all():
        raise ValueError("one to three finite gradient rows required")
    if not np.isfinite(required_margin) or not 0<required_margin<=1:
        raise ValueError("positive normalized margin at most one required")
    norms=np.linalg.norm(g,axis=1);A=g/np.maximum(norms[:,None],1e-30);A[norms<=1e-20]=0
    G=A@A.T;candidates=[];n=len(A)
    for size in range(1,n+1):
        for face in combinations(range(n),size):
            ix=list(face);small=G[np.ix_(ix,ix)]
            K=np.block([[small,np.ones((size,1))],[np.ones((1,size)),np.zeros((1,1))]])
            sol=np.linalg.pinv(K,rcond=1e-12)@np.r_[np.zeros(size),1.]
            lam=np.zeros(n);lam[ix]=sol[:size]
            if min(lam)<-1e-10 or abs(lam.sum()-1)>1e-10:continue
            lam=np.maximum(lam,0);lam/=lam.sum()
            w=lam@A;value=float(w@w);support=G@lam-value
            if min(support)<-1e-9 or max(np.abs(lam*support))>1e-9:continue
            candidates.append((value,lam,w,face))
    if not candidates:raise ArithmeticError("no certified simplex optimum")
    value,lam,w,face=min(candidates,key=lambda x:x[0]);margin=float(np.sqrt(max(0,value)))
    unit=-w/margin if margin>1e-10 else np.zeros(g.shape[1])
    realized=-A@unit
    feasible=margin>=required_margin and min(realized)>=required_margin-1e-9
    status="feasible" if feasible else ("stationary_within_tolerance" if margin<=1e-10 else "margin_below_required")
    return unit,{"norms":norms.tolist(),"gram":G.tolist(),"weights":lam.tolist(),"active":list(face),
       "squared_hull_norm":value,"optimal_unit_margin":margin,"unit_margins":realized.tolist(),
       "support_slack":(G@lam-value).tolist(),"unit_norm":float(np.linalg.norm(unit)),
       "required_margin":required_margin,"status":status,"feasible":bool(feasible)}


def common_acceptance(before,after,realized_norm,radius):
    checks=fit_acceptance(before,after,realized_norm,radius)
    checks["norm_budget"]=realized_norm<=radius*(1+1e-4)+1e-7
    for key in ("endpoint_mean_mse","displacement_mean_mse"):
        checks[key+"_strict_progress"]=before["native"][key]-after["native"][key]>=max(before["native"][key]*1e-6,1e-8)
    return checks


def common_trial(trainer,before,proposal,direction,radius,scales,measure):
    """Select on fit data only; fully restore rejected or exceptional proposals."""
    restore_probe_state(trainer,before);origin=parameter_vector(trainer.model);baseline=measure();trace=[]
    try:
        for alpha in scales:
            restore_probe_state(trainer,proposal)
            set_parameter_vector(trainer.model,origin+float(alpha)*direction.to(origin))
            norm=float((parameter_vector(trainer.model)-origin).norm())
            value=measure();checks=common_acceptance(baseline,value,norm,radius)
            trace.append({"alpha":float(alpha),"norm":norm,"metrics":value,"checks":checks})
            if all(checks.values()):return {"accepted":True,"alpha":float(alpha),"trace":trace,"before":baseline}
        restore_probe_state(trainer,before)
        return {"accepted":False,"alpha":None,"trace":trace,"before":baseline}
    except BaseException:
        restore_probe_state(trainer,before)
        raise

