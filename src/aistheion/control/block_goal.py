"""Image-only block targets and frozen-feature readouts for metric qualification.

This translation diagnostic predicts visible mask centroids, not physical body
origins or object pose. No simulator state is accepted by the target/readout API.
"""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from torch import nn

PALETTE = np.array([[119., 136., 153.], [142.8, 163.2, 183.6]])


def block_target(rgb, threshold=25.):
    """Largest four-connected block-color component, with no location prior."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.dtype != np.uint8:
        raise ValueError("CHW uint8 RGB required")
    if min(rgb.shape[1:]) < 8 or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("valid resolution and positive color threshold required")
    distance = np.linalg.norm(rgb.astype(float)[None] - PALETTE[:, :, None, None], axis=1).min(0)
    mask = distance <= threshold
    unseen = set(map(tuple, np.argwhere(mask)))
    components = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        stack, found = [start], []
        while stack:
            y, x = stack.pop()
            found.append((y, x))
            for point in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if point in unseen:
                    unseen.remove(point)
                    stack.append(point)
        components.append(found)
    if not components:
        return {"valid": False, "centroid": None, "mass": 0, "total_mass": 0, "component_fraction": 0.}
    largest = max(components, key=len)
    pts = np.asarray(largest)
    centroid = [(pts[:, 1].mean()+.5)*512/rgb.shape[2], (pts[:, 0].mean()+.5)*512/rgb.shape[1]]
    fraction = len(largest)/int(mask.sum())
    return {"valid": len(largest) >= 8 and fraction >= .9, "centroid": centroid,
            "mass": len(largest), "total_mass": int(mask.sum()), "component_fraction": fraction}


def qualified_target(rgb):
    targets = {str(t): block_target(rgb, t) for t in (20, 25, 35)}
    primary = targets["25"]
    spread = max(np.linalg.norm(np.asarray(v["centroid"])-primary["centroid"]) for v in targets.values()) if all(v["valid"] for v in targets.values()) else None
    return {"accepted": bool(spread is not None and spread <= 5.), "centroid": primary["centroid"],
            "threshold_spread": None if spread is None else float(spread), "thresholds": targets}


def readout_partition(episode_ids):
    """Disjoint label-fit/calibration/audit partitions within existing train only."""
    if len(episode_ids) != 144 or len(set(episode_ids)) != 144:
        raise ValueError("exactly 144 distinct training episodes required")
    order = sorted(episode_ids, key=lambda x: hashlib.sha256(("t41-v1:"+x).encode()).hexdigest())
    return {name: order[start:end] for name, start, end in (("fit", 0, 100), ("calibration", 100, 122), ("audit", 122, 144))}


def frame_indices(length):
    if type(length) is not int or length < 1:
        raise ValueError("positive episode transition count required")
    return np.unique(np.linspace(0, length, min(16, length+1), dtype=int)).tolist()


def rms(pred, target):
    return float(np.sqrt(np.mean(np.sum((np.asarray(pred)-np.asarray(target))**2, axis=-1))))


class GoalReadout(nn.Module):
    """Normalized frozen-latent readout; outputs unbounded canvas coordinates."""
    def __init__(self, mean, scale, kind):
        super().__init__()
        mean, scale = torch.as_tensor(mean).float(), torch.as_tensor(scale).float()
        if mean.ndim != 1 or mean.shape != scale.shape or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("finite fit-only feature normalization required")
        self.register_buffer("mean", mean.clone())
        self.register_buffer("scale", scale.clone())
        if kind == "linear":
            self.network = nn.Linear(len(mean), 2)
        elif kind == "mlp":
            self.network = nn.Sequential(nn.Linear(len(mean), 256), nn.SiLU(),
                nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))
        else:
            raise ValueError("unknown readout family")
        self.kind = kind

    def forward(self, latent):
        if latent.ndim != 2 or latent.shape[1] != len(self.mean) or not torch.isfinite(latent).all():
            raise ValueError("finite paired latent features required")
        return (self.network((latent-self.mean)/self.scale)+1)*256


def block_goal_cost(readout, latent, goal_latent, relative_actions):
    """Allowed-input metric: learned centroid distance / 512, plus old penalty.

    Goal image features and predicted future latents may be supplied; no actual
    future image, numeric evaluator goal or simulator state is accepted.
    """
    if goal_latent.shape != (1, latent.shape[-1]):
        raise ValueError("one goal feature required")
    if relative_actions.shape != (len(latent), 4, 2) or not torch.isfinite(relative_actions).all() or relative_actions.abs().max() > 1:
        raise ValueError("four bounded relative commands per candidate required")
    xy, target = readout(latent), readout(goal_latent)
    cost = torch.linalg.vector_norm(xy-target, dim=-1)/512
    return cost + .001*relative_actions.square().mean((1, 2))
