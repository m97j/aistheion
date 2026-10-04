"""Train-corpus motion support and conditional prediction probes.

Image centroids are visible-mask measurements, not physical pose/contact truth.
All temporal features stop at the anchor except explicitly packed future actions.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn

def temporal_examples(centroids, valid, proprio, actions, horizon, stride=4):
    """Return disjoint-H4-future anchors with two ticks of observed history."""
    c=np.asarray(centroids,dtype=np.float64);v=np.asarray(valid,dtype=bool)
    p=np.asarray(proprio,dtype=np.float64);a=np.asarray(actions,dtype=np.float64)
    if c.shape!=p.shape or c.shape!=(len(a)+1,2) or v.shape!=(len(c),):
        raise ValueError("T+1 centroids/proprio and T actions required")
    if type(horizon)!=int or horizon<1 or type(stride)!=int or stride<1:
        raise ValueError("positive integer horizon/stride required")
    if not np.isfinite(p).all() or not np.isfinite(a).all() or not np.isfinite(c[v]).all():
        raise ValueError("nonfinite valid observations/actions")
    rows=[]
    for t in range(2,len(a)-horizon+1,stride):
        # Qualify all endpoint and history measurements used, never fill labels.
        if not v[[t-2,t-1,t,t+horizon]].all():continue
        block=c[t]/256-1;agent=p[t];rel=agent-block
        db=np.diff(c[t-2:t+1],axis=0)/256;dp=np.diff(p[t-2:t+1],axis=0)
        prev=a[t-2:t]-agent
        hist=np.concatenate([block,agent,rel,db.ravel(),dp.ravel(),prev.ravel()])
        future=(a[t:t+horizon]-agent).ravel()
        rows.append((t,hist,future,c[t+horizon]-c[t],c[t],256*np.linalg.norm(rel),
                     horizon*(c[t]-c[t-1])))
    if not rows:return None
    return {"anchor":np.array([r[0] for r in rows]),"history":np.stack([r[1] for r in rows]),
            "future":np.stack([r[2] for r in rows]),"target":np.stack([r[3] for r in rows]),
            "block":np.stack([r[4] for r in rows]),"proximity":np.array([r[5] for r in rows]),
            "velocity":np.stack([r[6] for r in rows])}

def episode_mse(pred,target,episodes):
    err=np.sum((np.asarray(pred)-np.asarray(target))**2,axis=-1)
    return {str(e):float(err[np.asarray(episodes)==e].mean()) for e in sorted(set(episodes))}

def score_prediction(pred,target,episodes):
    by=episode_mse(pred,target,episodes)
    return {"episode_macro_rms":float(np.sqrt(np.mean(list(by.values())))) if by else None,
            "pooled_rms":float(np.sqrt(np.mean(np.sum((np.asarray(pred)-target)**2,-1)))) if by else None,
            "episodes":len(by),"samples":len(target),"episode_mse":by}

def fit_normalization(x,y,fit):
    if len(fit)==0:raise ValueError("empty fit partition")
    mean=x[fit].mean(0);scale=x[fit].std(0).clip(1e-4)
    ymean=y[fit].mean(0);yscale=y[fit].std(0).clip(1.)
    return mean,scale,ymean,yscale

def select_probe(x,y,roles,episodes,seed,steps=1000,queries=None):
    """Ridge/MLP capacities share fit-only normalization and episode-macro selection."""
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    roles=np.asarray(roles);episodes=np.asarray(episodes)
    if set(roles)!={"fit","calibration","audit"}:raise ValueError("three roles required")
    if any(len(set(roles[episodes==e]))!=1 for e in set(episodes)):
        raise ValueError("episode leakage across roles")
    fit=np.flatnonzero(roles=="fit");cal=np.flatnonzero(roles=="calibration")
    mean,scale,ym,ys=fit_normalization(x,y,fit)
    norm=(x-mean)/scale;yn=(y-ym)/ys
    candidates={"ridge":[],"mlp":[]};predictions={};extra={}
    queries={} if queries is None else queries
    normalized_queries={k:(np.asarray(v)-mean)/scale for k,v in queries.items()}
    # Equal episode weight in both fitting and calibration.
    weight=np.array([1/np.sum(episodes[fit]==e) for e in episodes[fit]]);weight/=weight.sum()
    design=np.c_[norm,np.ones(len(norm))]
    for strength in (.0001,.01,1.,100.):
        d=design[fit];pen=np.eye(d.shape[1])*strength;pen[-1,-1]=0
        w=np.linalg.solve(d.T@(d*weight[:,None])+pen,d.T@(yn[fit]*weight[:,None]))
        pred=(design@w)*ys+ym;name="ridge_"+str(strength)
        predictions[name]=pred
        extra[name]={k:(np.c_[v,np.ones(len(v))]@w)*ys+ym for k,v in normalized_queries.items()}
        candidates["ridge"].append({"name":name,"calibration":score_prediction(pred[cal],y[cal],episodes[cal])["episode_macro_rms"]})
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(x.shape[1],128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    tx=torch.tensor(norm,dtype=torch.float32);ty=torch.tensor(yn,dtype=torch.float32)
    rng=torch.Generator().manual_seed(seed);prob=torch.tensor(weight,dtype=torch.float64)
    for step in range(1,steps+1):
        ind=torch.tensor(fit)[torch.multinomial(prob,128,replacement=True,generator=rng)]
        opt.zero_grad(set_to_none=True);loss=(net(tx[ind])-ty[ind]).square().mean()
        if not torch.isfinite(loss):raise ValueError("nonfinite probe loss")
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in net.parameters()):
            raise ValueError("invalid probe gradient")
        opt.step()
        if step in (250,500,1000):
            with torch.no_grad():pred=net(tx).numpy().astype(np.float64)*ys+ym
            name="mlp_"+str(step);predictions[name]=pred
            with torch.no_grad():extra[name]={k:net(torch.tensor(v,dtype=torch.float32)).numpy().astype(np.float64)*ys+ym for k,v in normalized_queries.items()}
            candidates["mlp"].append({"name":name,"calibration":score_prediction(pred[cal],y[cal],episodes[cal])["episode_macro_rms"]})
    selected={}
    for family,items in candidates.items():
        choice=min(items,key=lambda v:v["calibration"])
        selected[family]={"selected":choice["name"],"candidates":items,"prediction":predictions[choice["name"]],"queries":extra[choice["name"]]}
    return selected,{"mean":mean.tolist(),"scale":scale.tolist(),"target_mean":ym.tolist(),"target_scale":ys.tolist()}

def bootstrap_gain(base,action,seed=4413,repeats=2000):
    if set(base)!=set(action) or not base:raise ValueError("paired nonempty episodes required")
    names=sorted(base);b=np.array([base[k] for k in names]);a=np.array([action[k] for k in names])
    if b.mean()<=0:raise ValueError("undefined relative gain at zero base error")
    draws=np.random.default_rng(seed).integers(0,len(b),(repeats,len(b)))
    values=1-a[draws].mean(1)/np.maximum(b[draws].mean(1),1e-12)
    return {"episode_count":len(b),"gain":float(1-a.mean()/b.mean()),
            "bootstrap_95_interval":np.quantile(values,[.025,.975]).tolist(),"repeats":repeats}
