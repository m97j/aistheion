"""Explicitly privileged pose substitution for evaluator-only diagnostics."""
import numpy as np
from ..control.contact_push import contact_command_from_poses


def evaluator_pose(state, *, access):
    """Convert native [agent XY, block XY, angle, agent velocity] to block pose.

    The access marker prevents accidental use through a normal actor call.
    It is a software contract, not a security or information-theoretic boundary.
    """
    if access != "evaluator_only":
        raise ValueError("exact pose requires evaluator-only diagnostic access")
    value = np.asarray(state)
    if value.shape != (7,) or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
        raise ValueError("finite numeric seven-coordinate native state required")
    angle = float(value[4])
    return dict(origin=value[2:4].astype(np.float64, copy=True), angle=angle,
                rotation=np.array([[np.cos(angle), -np.sin(angle)],
                                   [np.sin(angle), np.cos(angle)]], dtype=np.float64))


def evaluator_contact_command(state, goal_state, proprio, settings, *, access):
    """No image path: exact current and goal pose replace only pose estimation."""
    return contact_command_from_poses(
        evaluator_pose(state, access=access), evaluator_pose(goal_state, access=access),
        proprio, settings)


def validate_pose_source_contract(config, parent):
    if config["schema"] != "aistheion.pose-source.v1" or config["unit"] != "T70":
        raise ValueError("unknown pose-source experiment")
    if config["arms"] != ["image_pose", "evaluator_pose"] or config["evaluator_arm_access"] != "evaluator_only":
        raise ValueError("pose-source arms or information label changed")
    for key in ("horizon", "resolution", "scripted_hold_ticks", "settings", "criteria", "budget"):
        if config[key] != parent[key]:
            raise ValueError("frozen parent contract changed: " + key)
    if config["scientific_admission"] is not False or config["deployable_baseline"] is not False:
        raise ValueError("privileged diagnostic cannot grant scientific adoption")
    return config
