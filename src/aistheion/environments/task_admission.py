"""Prospective family roles and sensor-only native contact admission contracts."""
import hashlib
import math
import numpy as np


def validate_contract(c):
    if c["schema"] != "aistheion.contact-feedback-admission.v1":raise ValueError("unknown schema")
    if (c["horizon"],c["resolution"],c["blackout"],c["engineering_count"]) != (24,96,[6,10],8):raise ValueError("fixed fixture changed")
    if c["split_counts"] != {"fit":32,"developer":8,"final_reserved":8} or c["study_family_count"] != 48:raise ValueError("split budget changed")
    if any(c[k] is not False for k in ("scientific_training_permitted","final_access_permitted","post_training_permitted","study_family_geometry_materialized")):raise ValueError("unearned admission")
    if c["modes"] != ["visual_feedback","frozen_first_scene","blackout_reactive"]:raise ValueError("control plan changed")
    if c["candidate_horizon"] != 4 or c["candidate_commands"] != [[0,0],[-.4,0],[.4,0],[0,-.4],[0,.4]]:raise ValueError("branch plan changed")
    if c["budget"] != dict(native_transition_cap_total=1600,full_repeats=1,cpu_execution_seconds_cap=300,gpu_hours=0,training_updates=0):raise ValueError("budget changed")
    return c


def family_plan(c):
    """Assign ancestor families before geometry, descendants or outcomes exist."""
    validate_contract(c)
    ids=[f"{c['namespace']}-family-{i:03d}" for i in range(48)]
    order=sorted(ids,key=lambda x:hashlib.sha256(f"{c['split_seed']}:{x}".encode()).hexdigest())
    roles={name:("fit" if i<32 else "developer" if i<40 else "final_reserved") for i,name in enumerate(order)}
    return [dict(family_id=name,role=roles[name],geometry_materialized=False) for name in ids]


def validate_lineage(entries,plan,*,purpose):
    """Reject role reassignment and cross-family reset duplication before windowing.

    This is an exact-identity guard. It cannot certify near-duplicate absence or
    infer unknown ancestry; producer provenance and visual audits remain required.
    """
    roles={r["family_id"]:r["role"] for r in plan}
    if len(roles)!=len(plan):raise ValueError("duplicate family")
    allowed={"fit":{"fit"},"developer":{"developer"},"engineering":{"engineering"}}
    if purpose not in allowed:raise ValueError("final access is not admitted")
    seen={};names=set()
    for e in entries:
        ancestor=e["ancestor_family_id"]
        if ancestor not in roles or e["role"]!=roles[ancestor] or e["role"] not in allowed[purpose]:raise ValueError("ancestry/role mismatch")
        if e["episode_id"] in names:raise ValueError("duplicate episode")
        names.add(e["episode_id"])
        for kind in ("reset_pose_key","reset_rgb_sha256"):
            key=(kind,str(e[kind]))
            if key in seen and seen[key]!=ancestor:raise ValueError("reset identity crosses families")
            seen[key]=ancestor
    return len(entries)


def engineering_cases(c):
    """Eight excluded fixed fixtures; no study/final geometry is generated."""
    validate_contract(c)
    cases=[]
    for i in range(8):
        theta=math.pi/8+i*math.pi/4
        rotation=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
        block=np.array([233.+13*(i%3),237.+11*(i//3)])
        agent=block+rotation@np.array([-8. if i%2 else 8.,-24.])
        target=block+rotation@np.array([0.,44.])
        cases.append(dict(family_id=f"{c['namespace']}-engineering-{i:02d}",role="engineering",seed=670100+i,
                          state=[*agent.tolist(),*block.tolist(),theta,0.,0.],goal_state=[*agent.tolist(),*target.tolist(),theta,0.,0.]))
    return cases


def scene_input(rgb,tick,mode,first_rgb,c):
    """All-scene mask only from public tick; never from object or evaluator state."""
    expected=(3,c["resolution"],c["resolution"])
    if type(tick) is not int or not 0<=tick<=c["horizon"]:raise ValueError("invalid observation tick")
    for value in (rgb,first_rgb):
        if not isinstance(value,np.ndarray) or value.shape!=expected or value.dtype!=np.uint8:raise ValueError("RGB geometry/type mismatch")
    if mode not in c["modes"]:raise ValueError("unknown control mode")
    if mode=="frozen_first_scene":return first_rgb.copy()
    if mode=="blackout_reactive" and c["blackout"][0]<=tick<c["blackout"][1]:return np.zeros_like(rgb)
    return rgb.copy()


def admission_state(c,engineering):
    """Engineering competence never fills outstanding scientific evidence slots."""
    validate_contract(c)
    return dict(engineering_passed=bool(engineering),scientific_training_permitted=False,final_access_permitted=False,
                post_training_permitted=False,pending=list(c["admission_requires"]),praxworld_required_for_selected_fixture=False)
