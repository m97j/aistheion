"""Diverse native candidate slots with an unbiased finite-bank objective."""
import torch
from .cached_h4 import core_outputs
from .candidate_centered_h4 import CandidateCenteredH4Trainer, centered_position_loss
from ..diagnostics.mean_residual import subset_correction


def corrected_slot_loss(prediction, labels, slots, populations, valid):
    """Each draw is a separate slot, even when its underlying prefix repeats.

    Population sizes count valid candidates before subset sampling. Masked padding
    is excluded first. Random subsets must be uniform without replacement.
    """
    if slots.ndim != 1 or slots.dtype != torch.long or valid.shape != slots.shape or valid.dtype != torch.bool:
        raise ValueError("integer slots and boolean validity required")
    if populations.ndim != 1 or populations.dtype != torch.long or not len(populations):
        raise ValueError("integer population sizes required")
    if prediction.shape != (len(slots), 2) or labels.shape != prediction.shape:
        raise ValueError("aligned position coordinates required")
    if any(x.device != prediction.device for x in (labels,slots,populations,valid)):
        raise ValueError("slot tensors must share a device")
    if (slots < 0).any() or (slots >= len(populations)).any():
        raise ValueError("slot identity outside population vector")
    losses=[]
    for slot,n in enumerate(populations.tolist()):
        take=(slots==slot)&valid
        m=int(take.sum())
        factor=subset_correction(n,m)
        p,y=prediction[take],labels[take]
        losses.append(factor*centered_position_loss(p,y,torch.zeros(m,dtype=torch.long,device=p.device),
                                                    torch.ones(m,dtype=torch.bool,device=p.device)))
    return torch.stack(losses).mean()


def components(model, head, batch):
    if head.training or any(p.requires_grad for p in head.parameters()):
        raise ValueError("frozen evaluation-mode readout required")
    pred,prop=core_outputs(model,batch["belief"],batch["actions"])
    n=batch["source_count"]
    if not 0<n<len(pred):
        raise ValueError("both domains required")
    base=pred.new_zeros((),dtype=torch.float32)
    for sl in (slice(0,n),slice(n,None)):
        base=base+.5*((pred[sl].float()-batch["latent"][sl].detach()).square().mean()
                      +(prop[sl].float()-batch["proprio"][sl].detach()).square().mean())
    with torch.autocast(pred.device.type,enabled=False):
        auxiliary=corrected_slot_loss(head(pred[n:].float()),batch["centroid"][n:],
                                     batch["native_group"],batch["native_population"],batch["native_valid"])
    return base,auxiliary


class DiverseH4Trainer(CandidateCenteredH4Trainer):
    """Retain T54 source stream, optimizer and objectives; change native sampling."""
    def __init__(self, model, head, source, native, *, group_draws=7, candidates=7, **kwargs):
        if type(group_draws) is not int or group_draws<1 or type(candidates) is not int or candidates<2:
            raise ValueError("positive group draws and at least two candidates required")
        super().__init__(model,head,source,native,**kwargs)
        if any(len(ids)<candidates for ids in self.native_indices):
            raise ValueError("not enough valid candidates for sampling without replacement")
        self.group_draws,self.candidates=group_draws,candidates
        self.contract.update(schema="diverse-h4-v1",native_groups_per_update=group_draws,
            candidates_per_group=candidates,batch=32+group_draws*candidates,
            native_sampling="uniform groups with replacement, uniform candidate subset without replacement, separate draw slots",
            correction="m*(N-1)/(N*(m-1)); N is valid full-bank size")

    def batch(self):
        source_idx=torch.multinomial(self.probabilities[0],32,replacement=True,generator=self.generators[0])
        choices=torch.randint(len(self.native_indices),(self.group_draws,),generator=self.generators[1])
        selected=[];populations=[]
        for choice in choices.tolist():
            pool=self.native_indices[choice];populations.append(len(pool))
            selected.append(pool[torch.randperm(len(pool),generator=self.generators[1])[:self.candidates]])
        native_idx=torch.cat(selected)
        batch={k:torch.cat([self.data[0][k][source_idx],self.data[1][k][native_idx]]) for k in self.data[0]}
        batch.update(source_count=32,native_group=torch.arange(self.group_draws).repeat_interleave(self.candidates),
                     native_population=torch.tensor(populations,dtype=torch.long),
                     native_valid=torch.ones(len(native_idx),dtype=torch.bool))
        return batch,[source_idx.tolist(),native_idx.tolist()]

    def update(self):
        batch,indices=self.batch()
        self.optimizer.zero_grad(set_to_none=True)
        base,auxiliary=components(self.model,self.head,batch)
        total=base+self.weight*auxiliary
        if not torch.isfinite(total):raise FloatingPointError("nonfinite diverse objective")
        total.backward()
        params=[p for p in self.model.parameters() if p.requires_grad]
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError("invalid diverse gradient")
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        self.optimizer.step();self.step+=1
        return {"step":self.step,"base":float(base.detach()),"block":float(auxiliary.detach()),
                "total":float(total.detach()),"gradient_norm":float(norm),"indices":indices}

