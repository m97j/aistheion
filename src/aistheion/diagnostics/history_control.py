"""Local three-observation reset intervention on a frozen belief encoder."""
import numpy as np
import torch
from .belief_support import belief_from_features

@torch.no_grad()
def three_observation_beliefs(model, features, proprio, actions, anchors):
    """Use observations t-2:t+1 and only executed actions t-2:t.

    The first previous action is zero after the local reset. The third action
    slot is a dummy that the previous-action shift discards, never action[t].
    """
    f=features;p=proprio;a=actions;t=np.asarray(anchors)
    if f.ndim!=2 or p.ndim!=2 or a.ndim!=2 or len(f)!=len(p) or len(f)!=len(a)+1:
        raise ValueError("T+1 features/proprio and T actions required")
    if t.ndim!=1 or not np.issubdtype(t.dtype,np.integer) or len(t)==0 or np.any(t<2) or np.any(t>=len(f)):
        raise ValueError("nonempty integer anchors with three observations required")
    if not all(torch.isfinite(x).all() for x in (f,p,a)):raise ValueError("nonfinite source inputs")
    rows=[]
    for i in t:
        prev_source=torch.cat((a[int(i)-2:int(i)],torch.zeros_like(a[:1])),0)[None]
        b=belief_from_features(model,f[int(i)-2:int(i)+1][None],p[int(i)-2:int(i)+1][None],prev_source)
        rows.append(b[0,-1])
    return torch.stack(rows)
