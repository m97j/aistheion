"""Bounded simplex enumeration and transactional descent across fixed fit blocks."""
from itertools import combinations
import numpy as np
import torch
from .common_descent import common_acceptance
from .projected_step import parameter_vector,set_parameter_vector
from ..diagnostics.mean_target import restore_probe_state


def block_direction(gradients,required_margin=.01):
    """Certify a common unit-ball margin for at most twelve normalized gradients."""
    g=np.asarray(gradients,dtype=np.float64)
    if g.ndim!=2 or not 1<=len(g)<=12 or not g.shape[1] or not np.isfinite(g).all():
        raise ValueError("one to twelve finite nonempty gradient rows required")
    if not np.isfinite(required_margin) or not 0<required_margin<=1:
        raise ValueError("positive normalized margin at most one required")
    norms=np.linalg.norm(g,axis=1)
    if not np.isfinite(norms).all():raise ValueError("gradient norms overflow")
    A=g/np.maximum(norms[:,None],1e-30);A[norms<=1e-20]=0
    G=A@A.T;n=len(A);candidates=[];examined=0
    for size in range(1,n+1):
        for face in combinations(range(n),size):
            ix=list(face);small=G[np.ix_(ix,ix)]
            K=np.block([[small,np.ones((size,1))],[np.ones((1,size)),np.zeros((1,1))]])
            sol=np.linalg.pinv(K,rcond=1e-12)@np.r_[np.zeros(size),1.]
            lam=np.zeros(n);lam[ix]=sol[:size];examined+=1
            if min(lam)<-1e-10 or abs(lam.sum()-1)>1e-10:continue
            lam=np.maximum(lam,0);lam/=lam.sum()
            value=float(lam@G@lam);support=G@lam-value
            if min(support)<-1e-9 or max(np.abs(lam*support))>1e-9:continue
            candidates.append((value,lam,face))
    if not candidates:raise ArithmeticError("no certified simplex candidate")
    _,lam,face=min(candidates,key=lambda x:x[0])
    w=lam@A;upper=float(np.linalg.norm(w))
    unit=-w/upper if upper>1e-10 else np.zeros(g.shape[1])
    margins=-A@unit;lower=float(margins.min());gap=upper-lower
    support=G@lam-upper**2
    if min(support)<-1e-9 or max(np.abs(lam*support))>1e-9:
        raise ArithmeticError("reconstructed certificate failed")
    if upper>1e-10 and (gap>1e-6 or gap< -1e-9):
        raise ArithmeticError("unit-ball certificate gap too large")
    feasible=upper>=required_margin and lower>=required_margin-1e-9
    status=("feasible" if feasible else "stationary_within_tolerance" if upper<=1e-10
            else "margin_below_required" if upper<required_margin else "threshold_unresolved")
    return unit,{"norms":norms.tolist(),"gram":G.tolist(),"weights":lam.tolist(),"active":list(face),
        "faces_examined":examined,"support_slack":support.tolist(),"unit_margins":margins.tolist(),
        "unit_norm":float(np.linalg.norm(unit)),"margin_lower":lower,"margin_upper":upper,
        "certificate_gap":gap,"required_margin":required_margin,"status":status,"feasible":bool(feasible)}


def block_acceptance(before,after,norm,radius):
    """Keep full-fit safeguards and impose the same checks within every block."""
    expected={"fit","block0","block1","block2","block3"}
    if set(before)!=expected or set(after)!=expected:
        raise ValueError("full fit and all four fixed blocks required")
    return {role:common_acceptance(before[role],after[role],norm,radius) for role in sorted(expected)}


def block_trial(trainer,before,proposal,direction,radius,scales,measure):
    """Select the first all-block passing step; preserve or restore complete state."""
    restore_probe_state(trainer,before);origin=parameter_vector(trainer.model)
    try:
        baseline=measure();trace=[]
        for alpha in scales:
            restore_probe_state(trainer,proposal)
            set_parameter_vector(trainer.model,origin+float(alpha)*direction.to(origin))
            norm=float((parameter_vector(trainer.model)-origin).norm())
            value=measure();checks=block_acceptance(baseline,value,norm,radius)
            trace.append({"alpha":float(alpha),"norm":norm,"metrics":value,"checks":checks})
            if all(all(c.values()) for c in checks.values()):
                return {"accepted":True,"alpha":float(alpha),"trace":trace,"before":baseline}
        restore_probe_state(trainer,before)
        return {"accepted":False,"alpha":None,"trace":trace,"before":baseline}
    except BaseException:
        restore_probe_state(trainer,before)
        raise
