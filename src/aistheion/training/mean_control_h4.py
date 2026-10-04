"""Unbiased full-bank mean-position supervision on diverse candidate slots."""
import math
import torch
from .diverse_h4 import DiverseH4Trainer, corrected_slot_loss
from .cached_h4 import core_outputs


def slot_mean_loss(prediction, labels, slots, populations, valid):
    """Estimate the full-bank squared mean error, without clipping negative draws."""
    # Reuse the complete slot contract, including empty slots and valid populations.
    corrected_slot_loss(prediction,labels,slots,populations,valid)
    values=[]
    for slot,n in enumerate(populations.tolist()):
        take=(slots==slot)&valid
        error=(prediction[take].float()-labels[take].detach().float())/256
        m=len(error);mu=error.mean(0);variance=(error-mu).square().mean(0)
        values.append((mu.square()-(n-m)/(n*(m-1))*variance).mean())
    return torch.stack(values).mean()


def components(model,head,batch):
    if head.training or any(p.requires_grad for p in head.parameters()):
        raise ValueError("frozen evaluation-mode readout required")
    z,prop=core_outputs(model,batch["belief"],batch["actions"])
    n=batch["source_count"]
    if not 0<n<len(z):raise ValueError("both domains required")
    base=z.new_zeros((),dtype=torch.float32)
    for sl in (slice(0,n),slice(n,None)):
        base=base+.5*((z[sl].float()-batch["latent"][sl].detach()).square().mean()
                      +(prop[sl].float()-batch["proprio"][sl].detach()).square().mean())
    with torch.autocast(z.device.type,enabled=False):
        xy=head(z[n:].float())
        args=(xy,batch["centroid"][n:],batch["native_group"],batch["native_population"],batch["native_valid"])
        centered=corrected_slot_loss(*args);mean=slot_mean_loss(*args)
    return base,centered,mean


class MeanControlledH4Trainer(DiverseH4Trainer):
    """One additional term; source/native sampler and centered weight stay fixed."""
    def __init__(self,model,head,source,native,*,mean_weight,**kwargs):
        beta=float(mean_weight)
        if not math.isfinite(beta) or not 0<=beta<=100:
            raise ValueError("mean weight must be in [0,100]")
        super().__init__(model,head,source,native,weight=100.,**kwargs)
        self.mean_weight=beta
        self.contract.update(schema="mean-controlled-h4-v1",mean_weight=beta,
            mean_objective="unbiased full-bank absolute endpoint mean error; no clipping",
            joint_identity="beta*sample_endpoint + (100-beta)*corrected_centered",
            additional_candidate_forwards=0)

    def update(self):
        batch,indices=self.batch();self.optimizer.zero_grad(set_to_none=True)
        base,centered,mean=components(self.model,self.head,batch)
        total=base+100*centered
        if self.mean_weight:total=total+self.mean_weight*mean
        if not torch.isfinite(total) or float((100*centered+self.mean_weight*mean).detach()) < -1e-6:
            raise FloatingPointError("invalid mean-controlled objective")
        total.backward()
        params=[p for p in self.model.parameters() if p.requires_grad]
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError("invalid mean-controlled gradient")
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        self.optimizer.step();self.step+=1
        return {"step":self.step,"base":float(base.detach()),"block":float(centered.detach()),
                "mean":float(mean.detach()),"total":float(total.detach()),
                "gradient_norm":float(norm),"indices":indices}

