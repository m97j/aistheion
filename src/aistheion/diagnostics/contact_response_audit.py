"""Offline contact realization diagnostics; never import or step a simulator."""
import numpy as np
from aistheion.control.contact_feedback import contacts,rotation,BOUNDARY,cross
from aistheion.diagnostics.contact_action_bank import endpoint_metrics

CONTACTS={i:(p,n,t) for i,p,n,t in contacts()}


def stats(values):
    x=np.asarray([v for v in values if v is not None],float)
    if not len(x):
        return dict(count=0,mean=None,median=None,rms=None,p90=None,max=None)
    if not np.isfinite(x).all():
        raise ValueError("finite statistics required")
    return dict(count=len(x),mean=float(x.mean()),median=float(np.median(x)),
                rms=float(np.sqrt(np.mean(x*x))),p90=float(np.quantile(x,.9)),max=float(x.max()))


def net_wrench(before,after,dt=.1,mass=1.,moment=3000.):
    if dt<=0:
        raise ValueError("positive physical interval required")
    force=mass*(np.asarray(after["block_velocity"])-before["block_velocity"])/dt
    torque=moment*(after["block_angular_velocity"]-before["block_angular_velocity"])/dt
    return np.r_[rotation(before["block_angle_unwrapped"]).T@force,torque/45.]


def projected(decision):
    identity=decision.get("contact_id")
    if identity is None:
        return None
    if identity not in CONTACTS:
        raise ValueError("unknown registered contact")
    point,normal,tangent=CONTACTS[identity]
    fn,ft=decision["force_coefficients"]
    force=fn*normal+ft*tangent
    return np.r_[force,cross(point-[0.,45.],force)/45.]


def push_components(decision,state):
    if decision["mode"]!="push":
        return None
    point,normal,tangent=CONTACTS[decision["contact_id"]]
    r=rotation(state["block_angle_unwrapped"])
    lever=r@(point-[0.,45.])
    perp=np.array([-lever[1],lever[0]])
    surface=np.asarray(state["block_velocity"])+state["block_angular_velocity"]*perp
    fn,ft=decision["force_coefficients"]
    force=r@(normal*fn+tangent*ft)
    impulse=.1*(force+cross(lever,force)/3000.*perp)
    correction=r@((point-15.*normal-np.asarray(decision["local_agent"]))/.15)
    raw=surface+impulse+correction
    scale=min(1.,140./max(float(np.linalg.norm(raw)),1e-12))
    error=float(np.max(abs(raw*scale-decision["desired_agent_velocity"])))
    return dict(surface=surface.tolist(),impulse=impulse.tolist(),correction=correction.tolist(),
        prelimit=raw.tolist(),speed_scale=scale,target_reconstruction_error=error,
        impulse_norm=float(np.linalg.norm(impulse)),correction_norm=float(np.linalg.norm(correction)),
        correction_dominates=bool(np.linalg.norm(correction)>np.linalg.norm(impulse)),
        correction_opposes_impulse=bool(correction@impulse<0))


def segment_distance(q,a,b):
    edge=b-a
    t=float(np.clip((q-a)@edge/(edge@edge),0,1))
    return float(np.linalg.norm(q-a-t*edge))


def contact_geometry(event,point,substep,decision):
    if not event["agent_block"]:
        raise ValueError("agent-block event required")
    body_index=event["bodies"].index("block")
    world=np.asarray(point["a" if body_index==0 else "b"])
    after=substep["after"]
    r=rotation(after["block_angle"])
    local=r.T@(world-after["block_position"])
    distances=[segment_distance(local,a,b) for a,b in zip(BOUNDARY,np.roll(BOUNDARY,-1,axis=0))]
    minimum=min(distances)
    edges=[i for i,d in enumerate(distances) if d<=minimum+1e-6]
    identity=decision.get("contact_id")
    result=dict(tick=event["tick"],substep=event["substep"],local_point=local.tolist(),
        block_point_key="a" if body_index==0 else "b",nearest_exposed_edges=edges,
        exposed_surface_distance=minimum,impulse_norm=float(np.linalg.norm(event["impulse"])),
        selected_contact_id=identity,selected_edge_matches=None,selected_point_distance=None,
        normal_unoriented_angle=None)
    if identity is not None:
        planned,normal,_=CONTACTS[identity]
        # Absolute alignment avoids assigning an unverified impulse/normal body sign.
        cosine=float(np.clip(abs(np.asarray(event["normal"])@(r@normal)),0,1))
        result.update(selected_edge_matches=identity//3 in edges,
            selected_point_distance=float(np.linalg.norm(local-planned)),
            normal_unoriented_angle=float(np.arccos(cosine)))
    return result


def analyze_record(record,arrays):
    controls,geometry=[],[]
    states=record["telemetry"]
    if len(states)!=25 or len(record["trace"])!=24:
        raise ValueError("complete T79 trace required")
    if any(s["space_damping"]!=1 or s["gravity"]!=[0.,0.] or s["block_mass"]!=1 or s["block_moment"]!=3000
           or s["block_force"]!=[0.,0.] or s["block_torque"]!=0 for s in states):
        raise ValueError("net wrench assumptions changed")
    scores=[endpoint_metrics(s["state7"],record["case"]) for s in states]
    for tick,decision in enumerate(record["decisions"]):
        actual=net_wrench(states[tick],states[tick+1])
        plan=projected(decision)
        desired=np.array(decision["desired_wrench"]) if "desired_wrench" in decision else None
        events=[e for e in record["events"] if e["tick"]==tick and e["agent_block"]]
        for e in events:
            substep=record["substeps"][tick*10+e["substep"]-1]
            if substep["tick"]!=tick or substep["substep"]!=e["substep"]:
                raise ValueError("contact clock mismatch")
            geometry += [contact_geometry(e,p,substep,decision) for p in e["points"]]
        change=None
        if tick and decision.get("contact_id") is not None and record["decisions"][tick-1].get("contact_id") is not None:
            change=decision["contact_id"]!=record["decisions"][tick-1]["contact_id"]
        alignment=None
        if plan is not None and np.linalg.norm(plan)>1e-7 and np.linalg.norm(actual)>1e-7:
            alignment=float(plan@actual/(np.linalg.norm(plan)*np.linalg.norm(actual)))
        controls.append(dict(tick=tick,mode=decision["mode"],selected_contact_id=decision.get("contact_id"),
            actual_wrench=actual.tolist(),desired_wrench=None if desired is None else desired.tolist(),
            projected_wrench=None if plan is None else plan.tolist(),
            projection_error=None if plan is None or desired is None else float(np.linalg.norm(plan-desired)),
            realization_error=None if plan is None else float(np.linalg.norm(actual-plan)),
            net_error=None if desired is None else float(np.linalg.norm(actual-desired)),
            cosine=alignment,contact_events=len(events),contact_switch=change,
            cost_before=scores[tick]["cost"],cost_after=scores[tick+1]["cost"],
            cost_change=scores[tick+1]["cost"]-scores[tick]["cost"],
            command_saturated=bool(np.any(abs(arrays["commands"][tick])>=np.float32(.4)-1e-8)),
            endpoint_velocity_error=None if "desired_agent_velocity" not in decision else
                float(np.linalg.norm(arrays["proprio"][tick+1,2:]-decision["desired_agent_velocity"])),
            push_components=push_components(decision,states[tick])))
    pushes=[r for r in controls if r["mode"]=="push"]
    comparisons=[r for r in pushes if r["projected_wrench"] is not None]
    projected_points=[g for g in geometry if g["selected_contact_id"] is not None and g["impulse_norm"]>1e-7]
    goal=record["case"]["goal_state"]
    goal_com=np.array(goal[2:4])+rotation(goal[4])@[0.,45.]
    start=np.array(states[0]["block_com_world"]);axis=goal_com-start
    axis=axis/np.linalg.norm(axis)
    signed=[float((np.array(s["block_com_world"])-goal_com)@axis) for s in states]
    entries=[i for i,s in enumerate(scores) if s["success"]]
    summary=dict(key=record["key"],friction=record["friction"],arm=record["arm"],
        case_id=record["case"]["case_id"],kind=record["case"]["kind"],sign=record["case"]["sign"],
        final_metrics=record["metrics"],modes={m:sum(r["mode"]==m for r in controls) for m in sorted(set(r["mode"] for r in controls))},
        contact_switches=sum(r["contact_switch"] is True for r in controls),
        contact_ticks=sum(r["contact_events"]>0 for r in controls),
        first_contact_tick=next((r["tick"] for r in controls if r["contact_events"]),None),
        push_ticks=len(pushes),push_without_contact=sum(r["contact_events"]==0 for r in pushes),
        push_cost_increase=sum(r["cost_change"]>0 for r in pushes),
        push_opposed_net_wrench=sum(r["cosine"] is not None and r["cosine"]<0 for r in comparisons),
        push_projection_error=stats([r["projection_error"] for r in comparisons]),
        push_realization_error=stats([r["realization_error"] for r in comparisons]),
        push_command_velocity_error=stats([r["endpoint_velocity_error"] for r in pushes]),
        correction_dominates=sum(r["push_components"]["correction_dominates"] for r in pushes),
        correction_opposes_impulse=sum(r["push_components"]["correction_opposes_impulse"] for r in pushes),
        correction_norm=stats([r["push_components"]["correction_norm"] for r in pushes]),
        impulse_norm=stats([r["push_components"]["impulse_norm"] for r in pushes]),
        speed_limited_pushes=sum(r["push_components"]["speed_scale"]<1 for r in pushes),
        saturated_controls=sum(r["command_saturated"] for r in controls),
        selected_point_comparisons=len(projected_points),
        selected_edge_mismatches=sum(not g["selected_edge_matches"] for g in projected_points),
        selected_point_distance=stats([g["selected_point_distance"] for g in projected_points]),
        selected_normal_angle=stats([g["normal_unoriented_angle"] for g in projected_points]),
        first_goal_entry=entries[0] if entries else None,
        goal_entered_then_endpoint_failed=bool(entries and not scores[-1]["success"]),
        best_cost_tick=int(np.argmin([s["cost"] for s in scores])),
        best_cost=min(s["cost"] for s in scores),
        first_past_goal_plane=next((i for i,s in enumerate(signed) if s>=0),None))
    return dict(summary=summary,controls=controls,contacts=geometry)


def aggregate(trials):
    groups=[]
    for mu in (0.,1.):
        for arm in ("immediate","delayed","hold","donor0","donor1"):
            selected=[t for t in trials if t["summary"]["friction"]==mu and t["summary"]["arm"]==arm]
            controls=[r for t in selected for r in t["controls"]]
            push=[r for r in controls if r["mode"]=="push"]
            points=[g for t in selected for g in t["contacts"] if g["selected_contact_id"] is not None and g["impulse_norm"]>1e-7]
            groups.append(dict(friction=mu,arm=arm,traces=len(selected),controls=len(controls),push_ticks=len(push),
                contact_ticks=sum(r["contact_events"]>0 for r in controls),
                push_without_contact=sum(r["contact_events"]==0 for r in push),
                push_opposed_net=sum(r["cosine"] is not None and r["cosine"]<0 for r in push),
                projection_error=stats([r["projection_error"] for r in push]),
                realization_error=stats([r["realization_error"] for r in push]),
                command_velocity_error=stats([r["endpoint_velocity_error"] for r in push]),
                correction_dominates=sum(r["push_components"]["correction_dominates"] for r in push),
                correction_opposes=sum(r["push_components"]["correction_opposes_impulse"] for r in push),
                correction_norm=stats([r["push_components"]["correction_norm"] for r in push]),
                impulse_norm=stats([r["push_components"]["impulse_norm"] for r in push]),
                saturated_controls=sum(r["command_saturated"] for r in controls),
                selected_points=len(points),selected_edge_mismatches=sum(not g["selected_edge_matches"] for g in points),
                point_distance=stats([g["selected_point_distance"] for g in points]),
                normal_angle=stats([g["normal_unoriented_angle"] for g in points])))
    return groups
