"""Offline contact timing and intervention exposure from immutable native traces."""
import numpy as np
from aistheion.control.contact_feedback import BOUNDARY, contacts, rotation
from aistheion.diagnostics.contact_response_audit import push_components, stats

CONTACTS = {i: (p, n, t) for i, p, n, t in contacts()}


def geometry(agent, agent_velocity, origin, angle, velocity, omega, identity):
    """Signed plane clearance and finite segment geometry; positive speed closes."""
    point, normal, tangent = CONTACTS[identity]
    r = rotation(angle)
    q = r.T @ (np.asarray(agent) - origin)
    a, b = BOUNDARY[identity // 3], BOUNDARY[(identity // 3 + 1) % 8]
    edge = b - a
    fraction = float((q - a) @ edge / (edge @ edge))
    closest = a + np.clip(fraction, 0, 1) * edge
    lever = r @ (point - [0., 45.])
    surface = np.asarray(velocity) + omega * np.array([-lever[1], lever[0]])
    relative = np.asarray(agent_velocity) - surface
    return dict(local_agent=q.tolist(),
        finite_gap=float(np.linalg.norm(q - closest) - 15.),
        signed_gap=float(-(q - point) @ normal - 15.),
        tangent_offset=float((q - point) @ tangent),edge_fraction=fraction,
        closing_speed=float(relative @ (r @ normal)),
        tangential_speed=float(relative @ (r @ tangent)))


def contact_window(events):
    """Count occupied post-solve samples, avoiding double counting two polygons."""
    selected = [e for e in events if e["agent_block"]]
    occupied = sorted({e["substep"] for e in selected})
    if any(type(i) is not int or not 1 <= i <= 10 for i in occupied):
        raise ValueError("substeps must be integers from 1 through 10")
    active = sorted({e["substep"] for e in selected if np.linalg.norm(e["impulse"]) > 1e-12})
    runs = sum(i == 0 or s != occupied[i - 1] + 1 for i, s in enumerate(occupied))
    return dict(occupied=occupied,first=occupied[0] if occupied else None,
        last=occupied[-1] if occupied else None,occupied_steps=len(occupied),
        sampled_seconds=.01 * len(occupied),segments=runs,
        first_impulse=active[0] if active else None,
        impulse_norm_sum=float(sum(np.linalg.norm(e["impulse"]) for e in selected)))


def classify(near, window):
    if not window["occupied"]:
        return "near_no_contact" if near else "far_no_contact"
    if near:
        return "near_contact"
    return "far_contact_substep1" if window["first"] == 1 else "far_later_contact"


def analyze(cohort, record, arrays):
    if len(record["telemetry"]) != 25 or len(record["substeps"]) != 240:
        raise ValueError("complete 24-control source required")
    rows = []
    for tick, decision in enumerate(record["decisions"]):
        events = [e for e in record["events"] if e["tick"] == tick]
        window = contact_window(events)
        previous = any(e["agent_block"] and e["tick"] == tick-1 and e["substep"] == 10
            for e in record["events"])
        row = dict(tick=tick,mode=decision["mode"],window=window,
            previous_final_contact=previous,geometry=None,substeps=[],exposure=None,
            selected_contact_id=decision.get("contact_id"))
        identity = decision.get("contact_id")
        if identity is not None:
            state = record["telemetry"][tick]
            g = geometry(arrays["proprio"][tick,:2],arrays["proprio"][tick,2:],
                np.array(state["state7"][2:4]),state["block_angle_unwrapped"],
                state["block_velocity"],state["block_angular_velocity"],identity)
            np.testing.assert_allclose(g["local_agent"],decision["local_agent"],atol=1e-10,rtol=0)
            row["geometry"] = g
            near = g["finite_gap"] <= 1e-6
            row["proximity_class"] = classify(near,window)
            for sub in record["substeps"][10*tick:10*(tick+1)]:
                item = dict(substep=sub["substep"])
                for phase in ("before","after"):
                    s = sub[phase]
                    item[phase] = geometry(s["agent_position"],s["agent_velocity"],
                        np.array(s["block_position"]),s["block_angle"],s["block_velocity"],
                        s["block_omega"],identity)
                selected = record["events"][sub["event_start"]:sub["event_end"]]
                assert all(e["tick"]==tick and e["substep"]==sub["substep"] for e in selected)
                item["contact"] = any(e["agent_block"] for e in selected)
                item["impulse_norm_sum"] = float(sum(np.linalg.norm(e["impulse"]) for e in selected if e["agent_block"]))
                row["substeps"].append(item)
            if decision["mode"] == "push":
                base = dict(decision)
                meta = base.get("correction_control")
                if meta:
                    base["desired_agent_velocity"] = meta["original_velocity"]
                pieces = push_components(base,state)
                assert pieces["target_reconstruction_error"] < 1e-10
                cn,dn=pieces["correction_norm"],pieces["impulse_norm"]
                applied=np.array(meta["applied"] if meta else pieces["correction"])
                row["exposure"] = dict(
                    geometric_gate=near,actual_gate=bool(meta and meta["gate_active"]),
                    correction_norm=cn,impulse_norm=dn,
                    needs_cap=cn > .5*dn+1e-10,
                    reduced=float(np.linalg.norm(applied)) < cn-1e-10,
                    correction_normal=float(np.array(pieces["correction"]) @
                        (rotation(state["block_angle_unwrapped"]) @ CONTACTS[identity][1])))
                if meta:
                    assert meta["gate_active"] == near
            # Associate actual block-side manifold points with the selected finite edge.
            point_errors,edge_errors=[],[]
            a,b=BOUNDARY[identity//3],BOUNDARY[(identity//3+1)%8]
            for event in events:
                if not event["agent_block"]:
                    continue
                sub=record["substeps"][10*tick+event["substep"]-1]["after"]
                r=rotation(sub["block_angle"])
                body_key="a" if event["bodies"][0]=="block" else "b"
                for pt in event["points"]:
                    local=r.T@(np.asarray(pt[body_key])-sub["block_position"])
                    z=a+np.clip((local-a)@(b-a)/((b-a)@(b-a)),0,1)*(b-a)
                    edge_errors.append(float(np.linalg.norm(local-z)))
                    point_errors.append(float(np.linalg.norm(local-CONTACTS[identity][0])))
            row["actual_selected_edge_distance"]=stats(edge_errors)
            row["actual_selected_point_distance"]=stats(point_errors)
        rows.append(row)
    return dict(cohort=cohort,key=record["key"],case=record["case"]["case_id"],
        friction=record["friction"],arm=record["arm"],metrics=record["metrics"],controls=rows)


def aggregate(trials):
    groups=[]
    for cohort in ("T79","T81"):
        for mu in (0.,1.):
            for arm in ("immediate","delayed"):
                chosen=[t for t in trials if t["cohort"]==cohort and t["friction"]==mu and t["arm"]==arm]
                pushes=[c for t in chosen for c in t["controls"] if c["mode"]=="push"]
                classes={name:sum(c["proximity_class"]==name for c in pushes) for name in
                    ("near_contact","near_no_contact","far_contact_substep1","far_later_contact","far_no_contact")}
                groups.append(dict(cohort=cohort,friction=mu,arm=arm,traces=len(chosen),
                    pushes=len(pushes),classes=classes,
                    needs_cap=sum(c["exposure"]["needs_cap"] for c in pushes),
                    reduced=sum(c["exposure"]["reduced"] for c in pushes),
                    gate_misses_with_contact=sum(not c["exposure"]["geometric_gate"] and bool(c["window"]["occupied"]) for c in pushes),
                    boundary_contact_outside_gate=sum(not c["exposure"]["geometric_gate"] and c["previous_final_contact"] and c["window"]["first"]==1 for c in pushes),
                    occupied_steps=sum(c["window"]["occupied_steps"] for c in pushes),
                    first_contact=stats([c["window"]["first"] for c in pushes]),
                    start_gap=stats([c["geometry"]["finite_gap"] for c in pushes])))
    return groups
