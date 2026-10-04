"""Offline descriptive metrics over saved control traces; no physics imports."""
import numpy as np


def pd_reconstruct(initial_proprio, commands):
    """Reconstruct the pinned kinematic PD equations, without block inputs."""
    initial=np.asarray(initial_proprio,dtype=np.float64)
    commands=np.asarray(commands)
    if initial.shape!=(4,) or commands.shape!=(24,2) or commands.dtype.kind not in "fiu" or not np.isfinite(initial).all() or not np.isfinite(commands).all():
        raise ValueError("finite initial proprioception and 24 commands required")
    pos=initial[:2].copy();vel=initial[2:].copy();out=[initial.copy()]
    for cmd in commands.astype(np.float32):
        target=pos+cmd*100
        for _ in range(10):
            vel+=(100*(target-pos)-20*vel)*.01
            pos+=vel*.01
        out.append(np.concatenate((pos.copy(),vel.copy())))
    return np.array(out)


def trace_metrics(proprio, commands, velocity, angular_velocity, counts):
    p=np.asarray(proprio);u=np.asarray(commands);v=np.asarray(velocity);w=np.asarray(angular_velocity)
    counts=np.asarray(counts)
    if p.shape!=(25,4) or u.shape!=(24,2) or v.shape!=(25,2) or w.shape!=(25,) or counts.shape!=(24,):
        raise ValueError("full fixed-horizon traces required")
    if not all(np.isfinite(x).all() for x in (p,u,v,w,counts)) or np.any(counts<0) or np.any(np.diff(counts)<0):
        raise ValueError("finite traces and monotone contact counts required")
    inc=np.diff(np.r_[0,counts]);events=np.flatnonzero(inc>0)
    speed=np.linalg.norm(v,axis=1)
    native,native_target_error=native_pd_reconstruct(p[0],u)
    return dict(first_contact_action=int(events[0]) if events.size else None,
        contact_action_count=int(events.size),gap_contact_actions=int(np.count_nonzero(inc[3:7])),
        reveal_or_later_contact_actions=int(np.count_nonzero(inc[7:])),
        saturated_world_components=int(np.count_nonzero(abs(u)>=.4-1e-7)),
        command_components=int(u.size),endpoint_speed=float(speed[-1]),
        speed_decrease_actions=int(np.count_nonzero(np.diff(speed)<-1e-8)),
        pd_max_error=float(np.max(abs(native-p))),
        ideal_float64_pd_max_error=float(np.max(abs(pd_reconstruct(p[0],u)-p))),
        nominal_vs_native_target_max_error=native_target_error,
        terminal_angular_speed=float(abs(w[-1])))


def motion_geometry(case, com_at_fork, initial_velocity, terminal_velocity):
    """Body-frame free-flight requirement; not an impulse or reachability bound."""
    angle=float(case["matched_angle"]);co,si=np.cos(angle),np.sin(angle)
    rotation=np.array([[co,-si],[si,co]])
    goal=np.asarray(case["goal_state"])
    goal_com=goal[2:4]+np.array([-45*np.sin(goal[4]),45*np.cos(goal[4])])
    required=(goal_com-np.asarray(com_at_fork))/2.2
    initial=rotation.T@np.asarray(initial_velocity)
    terminal=rotation.T@np.asarray(terminal_velocity)
    required_local=rotation.T@required
    return dict(initial_velocity_local=initial.tolist(),
        required_mean_velocity_local=required_local.tolist(),
        required_velocity_correction_local=(required_local-initial).tolist(),
        terminal_velocity_local=terminal.tolist(),
        net_velocity_change_local=(terminal-initial).tolist(),
        note="constant-velocity average-to-goal comparison; contact timing and rotation can change requirements")


def search_metrics(searches):
    if len(searches)!=4:raise ValueError("four saved iterations required")
    p=np.array([s["parameters"] for s in searches])
    if p.shape!=(4,32,4,2) or not np.isfinite(p).all():raise ValueError("complete proposal population required")
    std=np.array(searches[-1]["std_after"])
    if std.shape!=(4,2):raise ValueError("four-phase final spread required")
    return dict(parameter_boundary_components=int(np.count_nonzero(abs(p)>=.4)),
        parameter_components=int(p.size),final_std_median=float(np.median(std)),
        final_std_min=float(std.min()),final_std_max=float(std.max()),
        floor_coordinates=int(np.count_nonzero(std<=.015+1e-12)),
        best_cost_by_iteration=[float(s["incumbent_cost"]) for s in searches],
        final_mean=searches[-1]["mean_after"],final_std=std.tolist())


def native_pd_reconstruct(initial_proprio, commands):
    """Preserve Vec2d/Python-float/NumPy-float32 scalar promotion in NumPy 2.

    This is arithmetic only. No body, collision or Space.step is evaluated.
    """
    initial=np.asarray(initial_proprio,dtype=np.float64);u=np.asarray(commands)
    if initial.shape!=(4,) or u.shape!=(24,2) or not np.isfinite(initial).all() or not np.isfinite(u).all():
        raise ValueError("finite initial proprioception and 24 commands required")
    if int(np.__version__.split(".")[0])!=2:
        raise ValueError("this pinned scalar-promotion reconstruction requires NumPy 2")
    pos=initial[:2].copy();vel=initial[2:].copy();out=[initial.copy()];target_errors=[]
    for cmd in u.astype(np.float32):
        target=np.array([float(pos[j])+cmd[j]*100 for j in range(2)])
        target_errors.append(float(np.max(abs(target-(pos+cmd*100)))))
        for _ in range(10):
            for j in range(2):
                acceleration=(target[j]-float(pos[j]))*100+(-float(vel[j]))*20
                vel[j]=float(float(vel[j])+acceleration*.01)
            pos+=vel*.01
        out.append(np.concatenate((pos.copy(),vel.copy())))
    return np.array(out),max(target_errors)
