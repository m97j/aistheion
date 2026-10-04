"""Displacement supervision in the existing frozen image-readout coordinates."""
import numpy as np
import torch
from .cached_h4 import CachedH4Trainer, core_outputs


def displacement_loss(readout, prediction, anchor_latent, endpoint_xy, anchor_xy):
    """Only predicted future latents receive gradients.

    Anchor features come from the observed decision image. RGB-derived numeric
    centroids are supervision only. No physical-state predictor input is added.
    """
    if readout.training or any(p.requires_grad for p in readout.parameters()):
        raise ValueError("a frozen evaluation-mode readout is required")
    if prediction.ndim != 2 or anchor_latent.shape != prediction.shape:
        raise ValueError("paired projected image latents are required")
    if endpoint_xy.shape != (len(prediction), 2) or anchor_xy.shape != endpoint_xy.shape:
        raise ValueError("paired image centroid targets are required")
    if not all(torch.isfinite(x).all() for x in (prediction, anchor_latent, endpoint_xy, anchor_xy)):
        raise ValueError("nonfinite displacement input")
    with torch.autocast(prediction.device.type, enabled=False):
        with torch.no_grad():
            anchor_readout = readout(anchor_latent.detach().float())
        predicted = readout(prediction.float()) - anchor_readout
        target = endpoint_xy.detach().float() - anchor_xy.detach().float()
        return ((predicted - target) / 256).square().mean()


def components(model, head, batch):
    prediction, proprio = core_outputs(model, batch["belief"], batch["actions"])
    base = (prediction.float() - batch["latent"].detach()).square().mean()
    base = base + (proprio.float() - batch["proprio"].detach()).square().mean()
    auxiliary = displacement_loss(head, prediction, batch["anchor_latent"],
                                  batch["centroid"], batch["anchor"])
    return base, auxiliary


class DisplacementH4Trainer(CachedH4Trainer):
    """Same sampler, optimizer and recovery engine; one new auxiliary target."""
    def __init__(self, model, head, source, native, **kwargs):
        super().__init__(model, head, source, native, **kwargs)
        for original, destination in zip((source, native), self.data):
            for key, shape in (("anchor", (len(original["belief"]), 2)),
                               ("anchor_latent", (len(original["belief"]), model.config.latent_dim))):
                value = np.asarray(original[key])
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError("invalid observed anchor: " + key)
                destination[key] = torch.as_tensor(value, dtype=torch.float32)
        self.contract["schema"] = "displacement-h4-v1"
        self.contract["auxiliary"] = "frozen-readout displacement; detached observed anchor"

    def update(self):
        batch, indices = self.batch()
        self.optimizer.zero_grad(set_to_none=True)
        base, auxiliary = components(self.model, self.head, batch)
        total = base + self.weight * auxiliary
        if not torch.isfinite(total):
            raise FloatingPointError("nonfinite displacement loss")
        total.backward()
        params = [p for p in self.model.parameters() if p.requires_grad]
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError("invalid displacement gradient")
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        self.optimizer.step()
        self.step += 1
        return {"step": self.step, "base": float(base.detach()), "block": float(auxiliary.detach()),
                "total": float(total.detach()), "gradient_norm": float(norm), "indices": indices}
