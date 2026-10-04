"""Small-cone projection of an optimizer increment with transactional fit checks."""
from copy import deepcopy
from itertools import combinations
import numpy as np
import torch
from ..diagnostics.mean_target import restore_probe_state


def project_increment(increment, gradients):
    """Euclidean projection onto at most two homogeneous halfspaces, in FP64."""
    v=np.asarray(increment,dtype=np.float64);g=np.asarray(gradients,dtype=np.float64)
    if v.ndim!=1 or g.ndim!=2 or g.shape[1]!=len(v) or not 1<=len(g)<=2:
        raise ValueError("vector and one or two aligned constraint rows required")
    if not np.isfinite(v).all() or not np.isfinite(g).all():raise ValueError("finite projection inputs required")
    norms=np.linalg.norm(g,axis=1);A=g/np.maximum(norms[:,None],1e-30)
    A[norms<=1e-20]=0
    gram=A@A.T;rhs=A@v;candidates=[];tol=1e-10*max(1.,np.linalg.norm(v))
    for size in range(len(A)+1):
        for active in combinations(range(len(A)),size):
            lam=np.zeros(len(A))
            if active:
                ix=list(active);lam[ix]=np.linalg.pinv(gram[np.ix_(ix,ix)],rcond=1e-12)@rhs[ix]
            d=v-A.T@lam
            primal=A@d
            if min(lam)>=-tol and max(primal)<=tol and np.max(np.abs(lam*primal))<=tol:
                candidates.append((float(np.sum((d-v)**2)),d,lam,active))
    if not candidates:raise ArithmeticError("no numerically certified cone projection")
    cost,d,lam,active=min(candidates,key=lambda x:x[0])
    return d,{"normal_norms":norms.tolist(),"gram":gram.tolist(),"raw_dots":rhs.tolist(),
       "projected_dots":(A@d).tolist(),"multipliers":lam.tolist(),"active":list(active),
       "squared_correction":cost,"stationarity_norm":float(np.linalg.norm(d-v+A.T@lam)),
       "raw_norm":float(np.linalg.norm(v)),"projected_norm":float(np.linalg.norm(d))}


def parameter_vector(model):
    return torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad]).clone()


def set_parameter_vector(model, vector):
    count=0
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                size=p.numel();p.copy_(vector[count:count+size].reshape_as(p));count+=size
    if count!=len(vector):raise ValueError("parameter vector size mismatch")


def propose(trainer):
    """Restore the origin even if the raw optimizer update raises."""
    before=trainer.state_dict();old=parameter_vector(trainer.model)
    try:
        trace=trainer.update();after=trainer.state_dict()
        increment=parameter_vector(trainer.model)-old
        return before,after,increment,trace
    finally:restore_probe_state(trainer,before)


def fit_acceptance(before,after,realized_norm,raw_norm):
    checks={"nonzero":realized_norm>=max(1e-3*raw_norm,1e-8),
        "centered_progress":before["native"]["centered_mse"]-after["native"]["centered_mse"]>=max(1e-4*before["native"]["centered_mse"],1e-6)}
    for key in ("endpoint_mean_mse","displacement_mean_mse"):
        checks[key]=after["native"][key]<=before["native"][key]*(1+1e-6)+1e-8
    for domain in ("native","source"):
        for key in ("latent_mse","proprio_mse"):
            checks[domain+"_"+key]=after[domain][key]<=1.001*before[domain][key]+1e-10
    return checks


def guarded_trial(trainer,before,proposal,direction,raw_norm,scales,measure):
    """Commit first fit-accepted params with trial moments; roll back on rejection/error."""
    restore_probe_state(trainer,before)
    origin=parameter_vector(trainer.model);baseline=measure()
    trace=[]
    try:
        for alpha in scales:
            restore_probe_state(trainer,proposal)
            set_parameter_vector(trainer.model,origin+float(alpha)*direction.to(origin))
            norm=float((parameter_vector(trainer.model)-origin).norm())
            measured=measure();checks=fit_acceptance(baseline,measured,norm,raw_norm)
            trace.append({"alpha":float(alpha),"norm":norm,"metrics":measured,"checks":checks})
            if all(checks.values()):return {"accepted":True,"alpha":float(alpha),"trace":trace,"before":baseline}
        restore_probe_state(trainer,before)
        return {"accepted":False,"alpha":None,"trace":trace,"before":baseline}
    except BaseException:
        restore_probe_state(trainer,before)
        raise

