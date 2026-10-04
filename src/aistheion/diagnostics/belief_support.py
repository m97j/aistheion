"""Frozen-belief displacement probes with explicit parent-window semantics."""
import numpy as np
import torch


def parent_start(length, anchor, horizon=4, context=16, stride=8):
    """Earliest complete parent window containing the anchor and future target.

    One window per anchor avoids silently weighting duplicated training windows.
    Earliest eligible start gives the longest available parent-window history.
    """
    if length < 0 or anchor < 0 or horizon < 1 or context < horizon or stride < 1:
        raise ValueError("invalid window contract")
    for start in range(0, length-context+1, stride):
        if start <= anchor and anchor+horizon <= start+context:
            return start
    return None


@torch.no_grad()
def belief_from_features(model, features, proprio, actions):
    """Reproduce the parent's reset and previous-action shift, in eval mode."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("frozen eval model required")
    if model.config.fusion == "cross_attention":
        raise ValueError("cached pooled features require non-cross-attention fusion")
    if features.shape[:2] != proprio.shape[:2] or actions.shape[:2] != features.shape[:2]:
        raise ValueError("matching window lengths required")
    previous = torch.cat((torch.zeros_like(actions[:, :1]), actions[:, :-1]), 1)
    fused = model.fusion(features, proprio, previous)
    hidden, _ = model.backbone(fused, None)
    return model.belief_norm(hidden)


def matched_arms(belief, history, future):
    """All arms have identical width; zero slots retain identical initialization."""
    belief=np.asarray(belief);history=np.asarray(history);future=np.asarray(future)
    if belief.ndim!=2 or history.ndim!=2 or future.ndim!=2:
        raise ValueError("matrix inputs required")
    if len(belief)!=len(history) or len(belief)!=len(future) or history.shape[1]>belief.shape[1] or future.shape[1]!=8:
        raise ValueError("incompatible matched H4 inputs")
    coord=np.zeros_like(belief);coord[:,:history.shape[1]]=history
    first=np.tile(future[:,:2],(1,4))
    return {
        "coordinate_history":np.c_[coord,np.zeros_like(future)],
        "coordinate_future":np.c_[coord,future],
        "belief_history":np.c_[belief,np.zeros_like(future)],
        "belief_first":np.c_[belief,first],
        "belief_future":np.c_[belief,future],
    }
