"""Frozen-perception H4 training with explicit fresh optimizer and RAM recovery."""
from copy import deepcopy
import hashlib
import json
import numpy as np
import torch
from .block_dynamics import freeze_coordinates, module_hash


def core_outputs(model, belief, actions):
    rolled=model.rollout_belief(belief[:,None].expand(-1,4,-1),actions)[:,0]
    return model.predict_latent(rolled), model.proprio_head(rolled)


def components(model, head, batch):
    pred,prop=core_outputs(model,batch["belief"],batch["actions"])
    # Frozen-only SIGReg/reconstruction/embedding-position terms are omitted.
    # They have zero derivative w.r.t. the registered trainable parameters.
    base=(pred.float()-batch["latent"].detach()).square().mean()
    base=base+(prop.float()-batch["proprio"].detach()).square().mean()
    with torch.autocast(pred.device.type,enabled=False):
        extra=((head(pred.float())-batch["centroid"].detach())/256).square().mean()
    return base,extra


def parameter_gradient(loss,model,retain=False):
    params=[p for p in model.parameters() if p.requires_grad]
    grad=torch.autograd.grad(loss,params,retain_graph=retain)
    return torch.cat([g.detach().flatten().float() for g in grad])


def frozen_hash(model):
    state={k:v for k,v in model.state_dict().items() if not k.startswith(("transition.","latent_predictor."))}
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class CachedH4Trainer:
    """Two-domain, group-uniform sampling; no audit rows accepted for fitting."""
    def __init__(self,model,head,source,native,*,seed,weight,identity):
        freeze_coordinates(model);self.model=model;self.head=head.eval().requires_grad_(False)
        self.weight=float(weight);self.seed=int(seed);self.step=0
        if not np.isfinite(self.weight) or self.weight<0:raise ValueError("invalid weight")
        self.data=[];self.indices=[];self.probabilities=[]
        for data in (source,native):
            if set(data["role"])!={"fit"}:raise ValueError("only fit rows accepted by optimizer")
            if len(data["group"])!=len(data["belief"]):raise ValueError("row identity mismatch")
            self.data.append({k:torch.as_tensor(data[k],dtype=torch.float32) for k in ("belief","actions","latent","proprio","centroid")})
            groups=np.asarray(data["group"])
            w=np.array([1/np.sum(groups==g) for g in groups])
            self.probabilities.append(torch.tensor(w/w.sum(),dtype=torch.float64))
        self.generators=[torch.Generator().manual_seed(seed),torch.Generator().manual_seed(seed+100000)]
        self.optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-5,weight_decay=.01)
        self.contract={"schema":"cached-h4-v1","weight":self.weight,"seed":seed,"identity":identity,
            "frozen_sha256":frozen_hash(model),"readout_sha256":module_hash(head),
            "batch":64,"source_fraction":.5,"lr":3e-5,"weight_decay":.01,"clip_norm":1.,
            "optimizer":"fresh AdamW over transition and latent_predictor only; no parent moments"}
        self.contract=json.loads(json.dumps(self.contract,sort_keys=True))
    def batch(self):
        idx=[torch.multinomial(p,32,replacement=True,generator=g) for p,g in zip(self.probabilities,self.generators)]
        return {k:torch.cat([d[k][i] for d,i in zip(self.data,idx)]) for k in self.data[0]},[i.tolist() for i in idx]
    def update(self):
        batch,idx=self.batch();self.optimizer.zero_grad(set_to_none=True)
        base,extra=components(self.model,self.head,batch);total=base+self.weight*extra
        if not torch.isfinite(total):raise FloatingPointError("nonfinite loss")
        total.backward()
        params=[p for p in self.model.parameters() if p.requires_grad]
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):raise FloatingPointError("invalid gradient")
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        self.optimizer.step();self.step+=1
        return {"step":self.step,"base":float(base.detach()),"block":float(extra.detach()),"total":float(total.detach()),
                "gradient_norm":float(norm),"indices":idx}
    def state_dict(self):
        return deepcopy({"contract":self.contract,"step":self.step,
            "transition":self.model.transition.state_dict(),"predictor":self.model.latent_predictor.state_dict(),
            "optimizer":self.optimizer.state_dict(),"generators":[g.get_state() for g in self.generators],
            "torch_rng":torch.get_rng_state()})
    def load_state_dict(self,state):
        if state["contract"]!=self.contract:raise ValueError("resume contract changed")
        if frozen_hash(self.model)!=self.contract["frozen_sha256"] or module_hash(self.head)!=self.contract["readout_sha256"]:
            raise ValueError("frozen state changed")
        self.model.transition.load_state_dict(state["transition"]);self.model.latent_predictor.load_state_dict(state["predictor"])
        self.optimizer.load_state_dict(state["optimizer"]);self.step=state["step"]
        for g,v in zip(self.generators,state["generators"]):g.set_state(v)
        torch.set_rng_state(state["torch_rng"])
