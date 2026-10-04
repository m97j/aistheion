"""Privileged, finite contact-program diagnostic over matched motion pairs.

Programs use fixed registered waypoints and agent proprioception only.
Selection by native outcome is an evaluator reference, never a deployed policy.
"""
import numpy as np
from .matched_history import matched_cases, rotation


def contact_cases():
    cases = matched_cases()
    for c in cases:
        origin = np.array(c["matched_origin"])
        normal = rotation(c["matched_angle"])[:, 1]
        c["case_id"] = c["case_id"].replace("matched-history-74", "contact-bank-75")
        c["family_id"] = c["family_id"].replace("matched-history-74", "contact-bank-75")
        c["seed"] = 750100 + c["anchor"]
        c["state"][:2] = (origin - 40 * normal).tolist()
        c["goal_state"][2:4] = (origin + 60 * normal).tolist()
    return cases


def programs():
    return [dict(name="hold", start=None, lateral=0.)] + [
        dict(name=f"{label}_{side}", start=start, lateral=offset)
        for label, start in (("immediate", 2), ("wait", 7))
        for side, offset in (("left", -30.), ("center", 0.), ("right", 30.))
    ]


def contract():
    return dict(unit="T75", horizon=24, resolution=96, fork_tick=2,
                blackout=[3, 7], cases=contact_cases(), programs=programs(),
                agent_rear_distance=40., goal_forward_distance=60.,
                approach_ticks=4, approach_normal=-25., terminal_normal=45.,
                command_component_limit=.4, action_scale=100.,
                cost="sqrt(endpoint_origin_distance^2 + (45*wrapped_angle_error)^2)",
                criteria=dict(success_distance=20., success_angle=float(np.pi/9),
                              min_relative_hold_improvement=.2,
                              material_regret=5., packet_position_tolerance=1e-9),
                budget=dict(native_attempts=3100, full_resets=128, complete_runs=2,
                            phase_seconds=600, gpu_hours=0, training_updates=0),
                selection="native per-case hindsight minimum; deterministic bank-order ties",
                wait_scope="same fixed waypoint bank, delayed to reveal; no visual replan",
                scientific_admission=False, deployable_baseline=False)


def validate_contract(c):
    if c != contract():
        raise ValueError("registered contact-bank contract changed")
    return c


def command(case, program, proprio, tick):
    if program not in programs() or type(tick) is not int or not 0 <= tick < 24:
        raise ValueError("unregistered program or tick")
    p = np.asarray(proprio)
    if p.shape != (4,) or p.dtype.kind not in "fiu" or not np.isfinite(p).all():
        raise ValueError("finite numeric agent proprioception required")
    if program["start"] is None or tick < program["start"]:
        return np.zeros(2, dtype=np.float32)
    normal = -25. if tick < program["start"] + 4 else 45.
    target = np.array(case["matched_origin"]) + rotation(case["matched_angle"]) @ np.array([program["lateral"], normal])
    return (np.clip(target-p[:2], -40., 40.)/100.).astype(np.float32)


def endpoint_metrics(state, case):
    a = np.asarray(state)
    if a.shape != (7,) or not np.isfinite(a).all():
        raise ValueError("finite state7 required")
    goal = np.array(case["goal_state"])
    distance = float(np.linalg.norm(a[2:4]-goal[2:4]))
    angle = float(abs((a[4]-goal[4]+np.pi) % (2*np.pi)-np.pi))
    return dict(distance=distance, angle=angle,
                cost=float(np.hypot(distance, 45*angle)),
                success=bool(distance <= 20. and angle <= np.pi/9))


def summarize_pair(costs, successes, matched):
    """Rows are opposite motions; columns follow the registered seven programs."""
    x = np.asarray(costs, dtype=float)
    s = np.asarray(successes, dtype=bool)
    if x.shape != (2,7) or s.shape != (2,7) or not np.isfinite(x).all() or np.any(x<0):
        raise ValueError("finite nonnegative paired 2x7 costs and successes required")
    best = np.argmin(x, axis=1)
    minima = x[np.arange(2), best]
    regret = x-minima[:,None]
    common = int(np.argmin(np.max(regret, axis=0)))
    wait_best = 4+np.argmin(x[:,4:], axis=1)
    wait_regret = x[np.arange(2),wait_best]-minima
    competent = s[np.arange(2),best] & (minima <= .8*x[:,0]) & (x[:,0] > 0)
    common_success = bool(np.all(s[:,common]))
    material = float(np.max(regret[:,common])) > 5.
    return dict(best_indices=best.tolist(), best_costs=minima.tolist(),
                best_competent=competent.tolist(), regrets=regret.tolist(),
                common_index=common, common_costs=x[:,common].tolist(),
                common_max_regret=float(np.max(regret[:,common])),
                common_both_success=common_success,
                wait_best_indices=wait_best.tolist(), wait_best_regrets=wait_regret.tolist(),
                wait_best_success=s[np.arange(2),wait_best].tolist(),
                different_best=bool(best[0]!=best[1]),
                bounded_action_conflict=bool(matched and np.all(competent) and material),
                waiting_comparable=bool(np.all(s[np.arange(2),wait_best]) and np.all(wait_regret<=5.)),
                # This stringent narrow screen is still not scientific task admission.
                narrow_screen_passed=bool(matched and np.all(competent) and material and np.all(wait_regret>5.)))
