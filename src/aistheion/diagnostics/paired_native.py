"""Fresh grouped native data contracts, independent of learned policies."""
import hashlib
import numpy as np
from aistheion.control.cost_diagnostics import candidate_bank


def state_key(state):
    """Canonical pose identity for leakage guards; velocity is deliberately ignored."""
    a = np.asarray(state, dtype=float)
    if a.shape != (7,) or not np.isfinite(a).all():
        raise ValueError("finite seven-coordinate evaluator state required")
    pose = a[:5].copy()
    pose[4] = pose[4] % (2*np.pi)
    return tuple(np.round(pose, 6))


def protected_identities(value):
    """Read only identities from archived evaluation evidence, never fit its outcomes."""
    states, images, seeds = set(), set(), set()
    def visit(obj):
        if isinstance(obj, dict):
            for key, child in obj.items():
                if key in ("state", "start_state", "goal_state") and isinstance(child, list) and len(child) == 7:
                    states.add(state_key(child))
                elif "rgb_sha256" in key and isinstance(child, str):
                    images.add(child)
                elif key == "seed" and isinstance(child, int):
                    seeds.add(child)
                visit(child)
        elif isinstance(obj, list):
            for child in obj:
                visit(child)
    visit(value)
    return states, images, seeds


def claim_identity(key, owner, owners, protected=()):
    """All descendants of one initial-state group stay together, including replay."""
    if key in protected:
        raise ValueError("protected evaluation identity reused")
    if key in owners and owners[key] != owner:
        raise ValueError("identity shared across initial-state groups")
    owners[key] = owner


def collection_cases(seed=490014, count=72):
    """Independent positions/angles; stratified split by approach side, before outcomes."""
    if count != 72:
        raise ValueError("registered pilot requires72 groups")
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(count):
        side, index = i % 4, i // 4
        block = rng.uniform(185, 295, 2)
        theta = float(rng.uniform(0, 2*np.pi))
        gap, tangent = float(rng.uniform(8, 16)), float(rng.uniform(-8, 8))
        normals = np.array([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
        surface = np.array([[-60., 15+tangent], [60., 15+tangent],
                            [tangent, 0.], [tangent, 120.]])[side]
        c, s = np.cos(theta), np.sin(theta)
        rotation = np.array([[c, -s], [s, c]])
        normal = rotation@normals[side]
        agent = block+rotation@surface+normal*(15+gap)
        # A distant agent goal prevents success truncation without modifying the
        # backend termination rule; the standard block-goal marker is retained.
        goal = [20., 20., 256., 256., float(np.pi/4), 0., 0.]
        role = "fit" if index < 12 else "calibration" if index < 15 else "audit"
        cases.append({"group_id": f"paired49-{i:03d}", "role": role,
            "family": f"side-{side}", "seed": seed+i, "candidate_seed": seed+10000+i,
            "state": [*agent.tolist(), *block.tolist(), theta, 0., 0.],
            "goal_state": goal, "prefix_delta": (-normal*(gap+10)).tolist()})
    return cases


def paired_candidates(seed):
    """The common41 bank plus8 gradually changing target sequences; fresh RNG seeds."""
    names, bank = candidate_bank(seed=seed, horizon=4, random_count=32)
    rng = np.random.default_rng(seed+1000000)
    smooth = []
    for i in range(8):
        end = rng.uniform(-1, 1, 2).astype(np.float32)
        smooth.append(np.linspace(.25, 1, 4, dtype=np.float32)[:, None]*end)
        names.append(f"smooth_{i}")
    return names, np.concatenate((bank, np.array(smooth, dtype=np.float32)))


def payload_hash(arrays):
    """Content identity independent of ZIP container metadata and output directory."""
    h = hashlib.sha256()
    for key in sorted(arrays):
        a = np.ascontiguousarray(arrays[key])
        h.update(key.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()
