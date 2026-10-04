"""Mean-target identities and an independent standard AdamW update reference."""
import numpy as np
import torch


def mean_decomposition(prediction, target, anchor_prediction, anchor_target, groups):
    """Equal-group squared XY errors; a shared initial state is required per group."""
    p,y,a,t=[np.asarray(x,dtype=np.float64) for x in
             (prediction,target,anchor_prediction,anchor_target)]
    g=np.asarray(groups)
    if p.ndim!=2 or p.shape[1]!=2 or any(x.shape!=p.shape for x in (y,a,t)) or g.shape!=(len(p),):
        raise ValueError("paired XY coordinates and group identities required")
    if not len(p) or not all(np.isfinite(x).all() for x in (p,y,a,t)):
        raise ValueError("nonempty finite coordinates required")
    rows={}
    for key in sorted(set(g)):
        ix=g==key
        if max(np.max(np.abs(a[ix]-a[ix][0])),np.max(np.abs(t[ix]-t[ix][0])))>2e-4:
            raise ValueError("initial coordinates must be shared within a group")
        e=p[ix]-y[ix];ae=(a[ix]-t[ix]).mean(0);mu=e.mean(0)
        residual=e-mu
        rows[str(key)]={"endpoint_mean_mse":float(mu@mu),"anchor_mse":float(ae@ae),
          "cross_term":float(-2*mu@ae),"displacement_mean_mse":float((mu-ae)@(mu-ae)),
          "centered_mse":float(np.mean(np.sum(residual**2,axis=1))),
          "endpoint_mse":float(np.mean(np.sum(e**2,axis=1))),
          "displacement_mse":float(np.mean(np.sum((e-(a[ix]-t[ix]))**2,axis=1)))}
    avg={k:float(np.mean([r[k] for r in rows.values()])) for k in next(iter(rows.values()))}
    return {"summary":avg,"groups":rows}


def adamw_reference(parameter, gradient, state, group):
    """FP64 formula for non-AMSGrad, non-maximize AdamW with dense gradients."""
    if group.get("amsgrad",False) or group.get("maximize",False):
        raise ValueError("only standard AdamW is supported")
    p,g=parameter.detach().double(),gradient.detach().double()
    b1,b2=group["betas"];step=int(state.get("step",0))+1
    m=state.get("exp_avg",torch.zeros_like(p)).double()*b1+(1-b1)*g
    v=state.get("exp_avg_sq",torch.zeros_like(p)).double()*b2+(1-b2)*g.square()
    return p*(1-group["lr"]*group["weight_decay"])-group["lr"]*(m/(1-b1**step))/(torch.sqrt(v/(1-b2**step))+group["eps"])



def restore_probe_state(trainer, state):
    """Isolate the immutable reference from optimizer load_state_dict aliases."""
    from copy import deepcopy
    trainer.load_state_dict(deepcopy(state))
