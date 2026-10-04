"""Same-prefix candidate supervision with matched, domain-balanced group batches."""
import hashlib
import json
import numpy as np
import torch
from .cached_h4 import CachedH4Trainer, core_outputs


def centered_position_loss(prediction, labels, groups, valid):
    """Equal group weight; average squared coordinate error within each group.

    Common *position* offsets cancel. The predicted mean stays differentiable.
    Invalid rows are excluded before arithmetic, including nonfinite padding.
    Group membership must identify a shared observed prefix, not an episode.
    """
    if prediction.ndim != 2 or prediction.shape[1] != 2 or labels.shape != prediction.shape:
        raise ValueError("paired N-by-2 coordinates required")
    if groups.shape != prediction.shape[:1] or groups.dtype != torch.long:
        raise ValueError("integer group labels required")
    if valid.shape != groups.shape or valid.dtype != torch.bool:
        raise ValueError("boolean candidate validity required")
    if any(v.device != prediction.device for v in (labels, groups, valid)):
        raise ValueError("all candidate tensors must share a device")
    if not valid.any():
        raise ValueError("no valid candidate groups")
    p, y, g = prediction[valid].float(), labels[valid].detach().float(), groups[valid]
    if not torch.isfinite(p).all() or not torch.isfinite(y).all():
        raise ValueError("nonfinite valid candidate")
    losses = []
    for identity in torch.unique(g, sorted=True):
        take = g == identity
        if int(take.sum()) < 2:
            raise ValueError("at least two valid candidates per group required")
        pp, yy = p[take], y[take]
        residual = (pp - pp.mean(0)) - (yy - yy.mean(0))
        losses.append((residual / 256).square().mean())
    return torch.stack(losses).mean()


def components(model, head, batch):
    if head.training or any(p.requires_grad for p in head.parameters()):
        raise ValueError("frozen evaluation-mode readout required")
    pred, prop = core_outputs(model, batch["belief"], batch["actions"])
    n = batch["source_count"]
    if not 0 < n < len(pred):
        raise ValueError("both source and native domains required")
    # Explicit domain weighting prevents 48/49-candidate counts changing balance.
    base = pred.new_zeros((), dtype=torch.float32)
    for sl in (slice(0, n), slice(n, None)):
        base = base + .5 * ((pred[sl].float()-batch["latent"][sl].detach()).square().mean()
                            + (prop[sl].float()-batch["proprio"][sl].detach()).square().mean())
    with torch.autocast(pred.device.type, enabled=False):
        xy = head(pred[n:].float())
        auxiliary = centered_position_loss(xy, batch["centroid"][n:],
                                           batch["native_group"], batch["native_valid"])
    return base, auxiliary


def data_digest(data):
    h = hashlib.sha256()
    for name in sorted(data):
        array = np.ascontiguousarray(data[name])
        if array.dtype.hasobject:
            raise ValueError("object arrays are not stable dataset identities")
        h.update(name.encode())
        h.update(str(array.dtype).encode())
        h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


class CandidateCenteredH4Trainer(CachedH4Trainer):
    """32 group-uniform source rows plus one uniformly drawn full native group.

    Candidate descendants retain manifest order. Invalid endpoints must already
    be excluded by the registered image validity mask. Both arms use this sampler,
    which is deliberately NOT an exact continuation of T52 row sampling.
    """
    def __init__(self, model, head, source, native, **kwargs):
        super().__init__(model, head, source, native, **kwargs)
        if head.training or any(p.requires_grad for p in head.parameters()):
            raise ValueError("frozen readout required")
        self.native_groups = sorted(set(native["group"]))
        self.native_indices = []
        for g in self.native_groups:
            take = np.flatnonzero(native["group"] == g)
            if len(take) < 2:
                raise ValueError("native groups require two candidates")
            for key in ("belief", "anchor", "anchor_latent"):
                values = np.asarray(native[key])[take]
                if not np.array_equal(values, np.broadcast_to(values[0], values.shape)):
                    raise ValueError("native candidates do not share observed prefix: " + key)
            self.native_indices.append(torch.tensor(take, dtype=torch.long))
        for domain in self.data:
            if any(not torch.isfinite(x).all() for x in domain.values()):
                raise ValueError("only valid finite rows may enter training")
        self.contract.update({
            "schema": "candidate-centered-h4-v1",
            "auxiliary": "same-prefix centered RGB endpoint coordinates; predicted mean differentiable",
            "source_batch": 32, "native_groups_per_update": 1,
            "native_group_sizes": [len(i) for i in self.native_indices],
            "native_group_ids": [str(g) for g in self.native_groups],
            "native_sampling": "uniform group with replacement, all valid candidates in manifest order",
            "domain_weights": [.5, .5], "batch": "32 + native group size",
            "data_sha256": [data_digest(d) for d in (source, native)],
        })
        self.contract = json.loads(json.dumps(self.contract, sort_keys=True))

    def batch(self):
        source_idx = torch.multinomial(self.probabilities[0], 32, replacement=True,
                                       generator=self.generators[0])
        g = int(torch.randint(len(self.native_indices), (1,), generator=self.generators[1]))
        native_idx = self.native_indices[g]
        batch = {k: torch.cat([self.data[0][k][source_idx], self.data[1][k][native_idx]])
                 for k in self.data[0]}
        batch.update(source_count=32, native_group=torch.zeros(len(native_idx), dtype=torch.long),
                     native_valid=torch.ones(len(native_idx), dtype=torch.bool))
        return batch, [source_idx.tolist(), native_idx.tolist()]

    def update(self):
        batch, indices = self.batch()
        self.optimizer.zero_grad(set_to_none=True)
        base, auxiliary = components(self.model, self.head, batch)
        total = base + self.weight * auxiliary
        if not torch.isfinite(total):
            raise FloatingPointError("nonfinite centered objective")
        total.backward()
        params = [p for p in self.model.parameters() if p.requires_grad]
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError("invalid centered gradient")
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        self.optimizer.step()
        self.step += 1
        return {"step": self.step, "base": float(base.detach()),
                "block": float(auxiliary.detach()), "total": float(total.detach()),
                "gradient_norm": float(norm), "indices": indices}

