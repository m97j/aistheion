"""Fixed-capacity data-addition probes with protected group splits and calibration."""
import copy
import numpy as np
import torch
from torch import nn
from .block_support import fit_normalization, score_prediction


def group_sampling(roles, groups, valid):
    roles, groups, valid = np.asarray(roles), np.asarray(groups), np.asarray(valid, bool)
    if roles.shape != groups.shape or roles.shape != valid.shape:
        raise ValueError("aligned group, role and validity arrays required")
    if set(roles) != {"fit", "calibration", "audit"}:
        raise ValueError("three roles required")
    if any(len(set(roles[groups == g])) != 1 for g in set(groups)):
        raise ValueError("group leakage across roles")
    fit = np.flatnonzero((roles == "fit") & valid)
    if not len(fit):
        raise ValueError("nonempty valid fit groups required")
    counts = {g: np.sum(groups[fit] == g) for g in set(groups[fit])}
    weight = np.array([1/counts[g] for g in groups[fit]], float)
    return fit, weight/weight.sum()


def fit_probe(source, native, treatment, seed, queries=None, checkpoints=(250,500,1000)):
    """Only native calibration labels can select the best ephemeral probe state.

    Each dict has x,y,role,group,valid. Source-only feature/target normalization
    is fixed across treatments. No audit/legacy query is used until selection.
    """
    if treatment not in ("source", "paired") or sorted(set(checkpoints)) != list(checkpoints):
        raise ValueError("registered treatment and ordered checkpoints required")
    sf, sw = group_sampling(source["role"], source["group"], source["valid"])
    nf, nw = group_sampling(native["role"], native["group"], native["valid"])
    sx, sy, nx, ny = [np.asarray(a, float) for a in (source["x"],source["y"],native["x"],native["y"])]
    if sx.shape[1:] != (200,) or nx.shape[1:] != (200,):
        raise ValueError("matched200input probes required")
    if sy.shape != (len(sx),2) or ny.shape != (len(nx),2):
        raise ValueError("pairedXY targets required")
    if not all(np.isfinite(x).all() for x in (sx,sy,nx,ny)):
        raise ValueError("finite probe data required")
    cal = np.flatnonzero((np.asarray(native["role"])=="calibration") & native["valid"])
    if not len(cal): raise ValueError("native calibration required")
    mean, scale, ym, ys = fit_normalization(sx,sy,sf)
    tx=torch.tensor((sx-mean)/scale,dtype=torch.float32)
    ty=torch.tensor((sy-ym)/ys,dtype=torch.float32)
    vx=torch.tensor((nx-mean)/scale,dtype=torch.float32)
    vy=torch.tensor((ny-ym)/ys,dtype=torch.float32)
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(200,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    sg=torch.Generator().manual_seed(seed);ng=torch.Generator().manual_seed(seed+100000)
    sf,nf=torch.tensor(sf),torch.tensor(nf)
    sw,nw=torch.tensor(sw,dtype=torch.float64),torch.tensor(nw,dtype=torch.float64)
    best=None;states=[];cal_predictions=[];chosen=None;max_grad=0.
    for step in range(1,max(checkpoints)+1):
        si=sf[torch.multinomial(sw,128,replacement=True,generator=sg)]
        ni=nf[torch.multinomial(nw,64,replacement=True,generator=ng)]
        if treatment=="source": bx,by=tx[si],ty[si]
        else: bx,by=torch.cat((tx[si[:64]],vx[ni])),torch.cat((ty[si[:64]],vy[ni]))
        opt.zero_grad(set_to_none=True)
        loss=(net(bx)-by).square().mean()
        if not torch.isfinite(loss):raise ValueError("nonfinite loss")
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in net.parameters()):
            raise ValueError("invalid gradient")
        max_grad=max(max_grad,float(max(p.grad.abs().max() for p in net.parameters())))
        opt.step()
        if step in checkpoints:
            with torch.no_grad(): pred=net(vx[cal]).numpy().astype(float)*ys+ym
            score=score_prediction(pred,ny[cal],np.asarray(native["group"])[cal])["episode_macro_rms"]
            states.append({"step":step,"native_calibration_rms":score})
            cal_predictions.append(pred)
            if best is None or score<best:
                best=score;chosen=step;best_state=copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state);net.eval()
    with torch.no_grad():
        predictions={"source":net(tx).numpy().astype(float)*ys+ym,"native":net(vx).numpy().astype(float)*ys+ym}
        for name,x in (queries or {}).items():
            q=torch.tensor((np.asarray(x,float)-mean)/scale,dtype=torch.float32)
            predictions[name]=net(q).numpy().astype(float)*ys+ym
    return {"selected_step":chosen,"checkpoints":states,"calibration_predictions":np.stack(cal_predictions),
        "predictions":predictions,"normalization":{"mean":mean.tolist(),"scale":scale.tolist(),"target_mean":ym.tolist(),"target_scale":ys.tolist()},
        "parameter_count":sum(p.numel() for p in net.parameters()),"max_gradient":max_grad,
        "updates":max(checkpoints),"source_samples":max(checkpoints)*(128 if treatment=="source" else 64),
        "native_samples":0 if treatment=="source" else max(checkpoints)*64}


def paired_metrics(pred,target,groups,valid):
    """Episode/group-weighted total, moving and within-group centered errors."""
    pred,target=np.asarray(pred),np.asarray(target);groups=np.asarray(groups);valid=np.asarray(valid,bool)
    p,y,g=pred[valid],target[valid],groups[valid]
    centered_p=p.copy();centered_y=y.copy()
    for name in set(g):
        take=g==name;centered_p[take]-=p[take].mean(0);centered_y[take]-=y[take].mean(0)
    moving=np.linalg.norm(y,axis=1)>5
    return {"all":score_prediction(p,y,g),"moving5":score_prediction(p[moving],y[moving],g[moving]),
        "centered":score_prediction(centered_p,centered_y,g)}
