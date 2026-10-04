"""Independent trace checks for the new task; old 24-tick archives are incompatible."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np

from ..environments.pusht import array_hash


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_trace(record, arrays, identity, expected_case):
    if record.get("identity_sha256") != identity or record.get("case") != expected_case:
        raise ValueError("trace identity/case mismatch")
    if record["contract_id"] != "pusht-early-interception-v1":
        raise ValueError("incompatible task version")
    tick = record["metrics"]["tick"]
    if type(tick) is not int or not 1 <= tick <= 20:
        raise ValueError("invalid final tick")
    actions = arrays["actions"]
    if (actions.shape != (tick,2) or actions.dtype != np.float32
            or not np.isfinite(actions).all() or (abs(actions)>np.float32(.4)).any()):
        raise ValueError("invalid applied actions")
    if not np.array_equal(actions, np.asarray(record["actions"],dtype=np.float32)):
        raise ValueError("serialized action mismatch")
    if np.any(actions[:2] != 0):
        raise ValueError("nonzero shared prefix")
    for k in ("raw_rgb","actor_rgb"):
        if arrays[k].shape != (tick+1,3,96,96) or arrays[k].dtype != np.uint8:
            raise ValueError("RGB shape/type")
    if arrays["proprio"].shape != (tick+1,4) or not np.isfinite(arrays["proprio"]).all():
        raise ValueError("proprio invalid")
    if not np.array_equal(arrays["previous_action"],np.vstack([np.zeros((1,2),dtype=np.float32),actions])):
        raise ValueError("previous-action shift")
    for k in range(tick+1):
        expected = np.zeros((3,96,96),dtype=np.uint8) if 3<=k<10 else arrays["raw_rgb"][k]
        if not np.array_equal(arrays["actor_rgb"][k],expected):
            raise ValueError("mask leakage")
    if array_hash(arrays["goal"]) != record["goal_sha256"]:
        raise ValueError("goal checksum")
    if record["actor_fields"] != sorted(["masked_rgb","proprio_xy_vxy",
            "previous_applied_action","goal_rgb","step_id","timestamp"]):
        raise ValueError("actor access")
    receipt = record["reset_receipt"]
    if not receipt["full_reset"] or receipt["snapshot_restore"]:
        raise ValueError("reset contract")
    after = receipt["after"]
    if (not np.allclose(after["state7"],expected_case["state7"],atol=1e-8,rtol=0)
            or after["block_velocity"] != expected_case["velocity"]
            or after["space_damping"] != 1 or after["block_angular_velocity"] != 0):
        raise ValueError("initial state/motion")
    if any(s["friction"] != 0 or s["elasticity"] != 0 for s in record["materials"]["after"]):
        raise ValueError("material contract")
    physics = record["physics"]
    if len(physics) != tick*10 or len(record["observer_substeps"]) != tick*10:
        raise ValueError("missing physics observations")
    center = np.array(expected_case["goal_center"])
    axis = np.array(expected_case["boundary_axis"])
    normal = np.array([-axis[1],axis[0]])
    angle0 = expected_case["state7"][4]
    first, lateral, angle, margin = None, 0., 0., 30.
    for i,(sample,observed) in enumerate(zip(physics,record["observer_substeps"]),1):
        if sample["physics_index"] != i or sample["time"] != i*.01:
            raise ValueError("physics clock")
        state = observed["after"]
        phi = state["block_angle"]
        origin = np.array(state["block_position"])
        com = origin + np.array([-45*math.sin(phi),45*math.cos(phi)])
        if not np.allclose(sample["com"],com,atol=1e-8,rtol=0):
            raise ValueError("COM/world-origin mapping")
        if sample["velocity"] != state["block_velocity"] or sample["omega"] != state["block_omega"]:
            raise ValueError("physics observer mismatch")
        if i >= 20:
            delta = com-center
            s = float(delta@axis)
            lateral = max(lateral,abs(float(delta@normal)))
            angle = max(angle,abs(math.atan2(math.sin(phi-angle0),math.cos(phi-angle0))))
            margin = min(margin,30-abs(s))
            if abs(s)>=30 and first is None:
                first = dict(physics_index=i,time=i*.01)
    expected_exit = record["metrics"]["first_exit"]
    if (first is None) != (expected_exit is None):
        raise ValueError("absorbing exit mismatch")
    if first is not None:
        if first["physics_index"] != expected_exit["physics_index"] or tick != math.ceil(first["physics_index"]/10):
            raise ValueError("post-terminal rollout or incorrect event time")
    m=record["metrics"]
    for key,value in (("max_lateral",lateral),("max_angle",angle),("min_margin",margin)):
        if not math.isclose(m[key],value,rel_tol=1e-9,abs_tol=1e-8):
            raise ValueError("metric mismatch: "+key)
    speed=math.hypot(*physics[-1]["velocity"]); omega=abs(physics[-1]["omega"])
    survived=first is None and tick==20
    success=survived and speed<=5 and omega<=.1 and lateral<=40 and angle<=math.pi/6
    if m["success"] != success or m["survived_to_20"] != survived:
        raise ValueError("success mismatch")
    return dict(status="TRACE_VALID",success=success,first_exit=first)


def check_pairs(traces):
    """Return all declared pair failures; never filter to passing signs."""
    grouped={}
    for record,arrays in traces:
        grouped.setdefault(record["case"]["family_id"],[]).append((record,arrays))
    if len(grouped)!=2 or any(len(v)!=2 for v in grouped.values()):
        raise ValueError("complete two development pairs required")
    rows=[]
    for name,pair in grouped.items():
        pair.sort(key=lambda x:x[0]["case"]["sign"])
        (a,x),(b,y)=pair
        if [a["case"]["sign"],b["case"]["sign"]]!=[-1,1]:
            raise ValueError("unbalanced pair")
        pose_a=np.array(a["controls"][1]["state"])
        pose_b=np.array(b["controls"][1]["state"])
        expected=np.array([*a["case"]["state7"][:2],256.,220.,a["case"]["state7"][4],0.,0.])
        checks=dict(
            fork_pose=bool(np.allclose(pose_a,expected,rtol=0,atol=1e-8)
                           and np.allclose(pose_b,expected,rtol=0,atol=1e-8)),
            fork_rgb=bool(np.array_equal(x["raw_rgb"][2],y["raw_rgb"][2])),
            fork_proprio=bool(np.array_equal(x["proprio"][2],y["proprio"][2])),
            goal=bool(np.array_equal(x["goal"],y["goal"])),
            prefix_history_differs=bool(not np.array_equal(x["raw_rgb"][:2],y["raw_rgb"][:2])),
            prefix_no_contact=not any(e["tick"]<2 for r in (a,b) for e in r["contacts"]))
        rows.append(dict(family_id=name,checks=checks,passed=all(checks.values()),
            fork_rgb_different_values=int(np.count_nonzero(x["raw_rgb"][2]!=y["raw_rgb"][2])),
            fork_pose_max_difference=float(np.max(abs(pose_a-pose_b)))))
    return dict(passed=all(r["passed"] for r in rows),pairs=rows,scientific_admission=False)


def load_record(root, entry, identity, expected_case):
    root=Path(root).resolve()
    paths={}
    for kind in ("json","npz"):
        p=(root/entry[kind]).resolve()
        if not p.is_relative_to(root) or digest(p)!=entry[kind+"_sha256"]:
            raise ValueError("archive path/hash mismatch")
        paths[kind]=p
    record=json.loads(paths["json"].read_text(encoding="utf-8"))
    with np.load(paths["npz"],allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    validate_trace(record,arrays,identity,expected_case)
    return record,arrays


def retain_references(pair_id, identity, witnesses, references, required):
    """Only verified, whole-pair compatible references count; loader supplies trust."""
    known={r["reference_id"] for r in references}
    missing=set(required)-known
    blockers=[]; invalid=[]
    for ref in references:
        if not ref.get("verified") or ref.get("identity_sha256")!=identity or ref.get("pair_id")!=pair_id:
            if ref["reference_id"] in required: invalid.append(ref["reference_id"])
            continue
        if ref["kind"] in ("common","delayed") and ref["successes"]==[True,True]:
            blockers.append(ref["reference_id"])
    return dict(complete_pair_competence=witnesses==[True,True],blockers=blockers,
        missing=sorted(missing),invalid=invalid,
        finite_screen=bool(witnesses==[True,True] and not blockers and not missing and not invalid),
        scientific_admission=False)
