"""Privileged finite-shooting programs for a bounded reachability diagnostic.

These programs use initial evaluator poses. Native rollout scoring selects a
trajectory; neither the planner nor its score is a sensor-only policy baseline.
"""
import numpy as np


def _vector(value, size):
    a = np.asarray(value)
    if a.shape != (size,) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("finite numeric vector required")
    return a.astype(np.float64, copy=True)


def program_bank():
    """Fixed bank; no refinement after observing native outcomes."""
    return [dict(id="hold", approach_ticks=0, terminal_offset=0.0)] + [
        dict(id=f"rear{ticks}_offset{offset:+d}", approach_ticks=ticks,
             terminal_offset=float(offset))
        for ticks in (2, 4, 6) for offset in (-4, 0, 4)
    ]


def waypoints(state, goal, program, *, access):
    if access != "evaluator_only":
        raise ValueError("initial evaluator pose access must be explicit")
    state, goal = _vector(state, 7), _vector(goal, 7)
    if program not in program_bank():
        raise ValueError("unregistered program")
    angle = state[4]
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    origin = state[2:4]
    local_goal = rotation.T @ (goal[2:4] - origin)
    return dict(rear=origin + rotation @ np.array([0., -25.]),
                terminal=origin + rotation @ np.array(
                    [0., local_goal[1] - 15. + program["terminal_offset"]]),
                ignored_lateral_goal_offset=float(local_goal[0]))


def tracking_command(program, targets, proprio, tick):
    """Track fixed waypoints using only live agent proprioception after reset."""
    if program not in program_bank() or type(tick) is not int or not 0 <= tick < 24:
        raise ValueError("unregistered program or control tick")
    proprio = _vector(proprio, 4)
    if tick == 0 or program["id"] == "hold":
        return np.zeros(2, np.float32), proprio[:2].copy()
    target = _vector(targets["rear" if tick <= program["approach_ticks"] else "terminal"], 2)
    command = (np.clip(target - proprio[:2], -40., 40.) / 100.).astype(np.float32)
    return command, target


def endpoint(state, goal):
    state, goal = _vector(state, 7), _vector(goal, 7)
    distance = float(np.linalg.norm(state[2:4] - goal[2:4]))
    angle = float(abs((state[4] - goal[4] + np.pi) % (2*np.pi) - np.pi))
    return dict(distance=distance, angle_error=angle,
                success=bool(distance < 20. and angle < np.deg2rad(20.)))


def select_candidate(records):
    """Success first, then normalized endpoint error, then fixed bank order."""
    bank = program_bank()
    if len(records) != len(bank) or [r["program"] for r in records] != [p["id"] for p in bank]:
        raise ValueError("complete ordered bank required")
    for r in records:
        if not np.isfinite([r["distance"], r["angle_error"]]).all():
            raise ValueError("nonfinite score")
        if r["distance"] < 0 or not 0 <= r["angle_error"] <= np.pi:
            raise ValueError("invalid score")
        if type(r["success"]) is not bool or r["success"] != (
                r["distance"] < 20. and r["angle_error"] < np.deg2rad(20.)):
            raise ValueError("endpoint flag disagrees with score")
    return min(range(len(bank)), key=lambda i: (
        not records[i]["success"],
        records[i]["distance"]/20. + records[i]["angle_error"]/np.deg2rad(20.), i))


def validate_contract(config, parent):
    expected = dict(unit="T71", horizon=24, resolution=96, programs=program_bank(),
                    access="evaluator_only", max_delta=40.0,
                    scientific_admission=False, deployable_baseline=False,
                    endpoint=dict(distance=20.0, angle_degrees=20.0))
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError("unregistered feasibility contract: " + key)
    if parent["horizon"] != 24 or parent["resolution"] != 96 or (
            parent["criteria"]["success_distance"] != 20.0 or
            parent["criteria"]["success_angle_degrees"] != 20.0):
        raise ValueError("parent endpoint changed")
    if config["budget"] != dict(native_attempts=4500, phase_seconds=600,
                                 complete_runs=2, gpu_hours=0, training_updates=0):
        raise ValueError("unregistered budget")
    return config
