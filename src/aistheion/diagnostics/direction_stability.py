"""Group-preserving partitions and descriptive directional influence summaries."""
import hashlib
import math
import numpy as np


def fixed_folds(groups, count=4, salt="aistheion-t61-fixed-folds-v1"):
    """Hash unique identities; row order and candidate multiplicity do not matter."""
    g=np.asarray(groups)
    if g.ndim!=1 or not len(g) or g.dtype.kind not in "US":
        raise ValueError("nonempty string group vector required")
    keys=sorted(set(g.tolist()))
    if not isinstance(count,int) or not 2<=count<=len(keys):
        raise ValueError("valid fold count required")
    rank=sorted(keys,key=lambda s:(hashlib.sha256((salt+"\0"+s).encode()).hexdigest(),s))
    return [sorted(rank[i::count]) for i in range(count)]


def select_groups(data, selected):
    """Keep every row of selected fit groups; reject empty, unknown or mixed roles."""
    g=np.asarray(data["group"]);keys=list(selected)
    if not keys or len(keys)!=len(set(keys)) or not set(keys)<=set(g):
        raise ValueError("nonempty distinct known groups required")
    if set(data["role"])!={"fit"}:
        raise ValueError("only fit groups may form direction partitions")
    keep=np.isin(g,keys)
    if any(len(v)!=len(g) for v in data.values()):
        raise ValueError("row alignment mismatch")
    return {k:np.asarray(v)[keep].copy() for k,v in data.items()}


def slope_summary(slopes):
    """Macro directional slopes and positive-mass concentration, without selection."""
    a=np.asarray(slopes,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=3 or not len(a) or not np.isfinite(a).all():
        raise ValueError("finite nonempty three-objective group slopes required")
    positive=np.maximum(a[:,0],0);mass=float(positive.sum())
    top=math.ceil(len(a)/4)
    return {"macro_slopes":a.mean(0).tolist(),
            "all_three_descent_groups":int(np.all(a<0,axis=1).sum()),
            "harmful_absolute_mean_groups":int((a[:,0]>0).sum()),
            "absolute_mean_harm_top_quartile_share":float(np.sort(positive)[-top:].sum()/mass) if mass else 0.,
            "group_count":len(a)}
