"""Image-derived, shape-specific rear-contact pushing reference.

Uses the visible T silhouette and a declared geometry prior. No environment,
numeric state/goal, episode identity or success label enters the controller.
The line-of-action rule is a control heuristic, not exact contact dynamics.
"""
import numpy as np
from .visual_push import block_pixels
from .visual_push_filled import filled_block_image

AREA_CENTROID_Y = (3600 * 15 + 2700 * 75) / 6300
BODY_COG_Y = 45.0


def wrap_angle(value):
    return float((value + np.pi) % (2 * np.pi) - np.pi)


def visible_tee_pose(rgb):
    """PCA direction with silhouette skew to resolve the long-axis sign."""
    points = block_pixels(filled_block_image(rgb))
    if points is None:
        return None
    center = points.mean(0)
    centered = points - center
    values, vectors = np.linalg.eigh(centered.T @ centered / len(points))
    axis = vectors[:, -1]
    skew = float(np.mean((centered @ axis)**3))
    if values[-1] < 1 or values[-1] / max(values[0], 1e-9) < 1.1 or abs(skew) < 1:
        return None
    if skew < 0:
        axis = -axis
    theta = float(np.arctan2(-axis[0], axis[1]))
    rotation = np.array([[np.cos(theta), -np.sin(theta)],
                         [np.sin(theta), np.cos(theta)]])
    origin = center - axis * AREA_CENTROID_Y
    return {"origin": origin, "rotation": rotation, "angle": theta,
            "center": center, "eigen_ratio": float(values[-1]/values[0])}


def contact_command_from_poses(current, goal, proprio, settings):
    """Geometric controller core; the public RGB interface supplies both poses."""
    prop = np.asarray(proprio, dtype=np.float64)
    if prop.shape != (4,) or not np.isfinite(prop).all():
        raise ValueError("expected four finite proprioceptive values")
    zero = np.zeros(2, np.float32)
    if current is None or goal is None:
        return zero, {"status": "missing_or_ambiguous_shape"}
    rotation = current["rotation"]
    local_agent = rotation.T @ (prop[:2] - current["origin"])
    delta = rotation.T @ (goal["origin"] - current["origin"])
    distance = float(np.linalg.norm(delta))
    angle_error = wrap_angle(goal["angle"] - current["angle"])
    info = dict(distance=distance, angle_error=angle_error,
                local_agent=local_agent.tolist(), local_goal_delta=delta.tolist())
    if distance <= settings["stop_distance"] and abs(angle_error) <= np.deg2rad(settings["stop_angle_degrees"]):
        return zero, dict(info, status="pose_goal_reached")
    if delta[1] <= settings["forward_floor"]:
        return zero, dict(info, status="outside_forward_contact_domain")
    slope = float(np.clip(delta[0]/delta[1], -settings["max_slope"], settings["max_slope"]))
    torque_offset = float(np.clip(settings["angle_gain"]*angle_error, -settings["max_torque_offset"], settings["max_torque_offset"]))
    # A zero-moment force line passes through the declared body center of
    # gravity. The orientation term shifts it to request correcting torque.
    line_x = -(BODY_COG_Y-local_agent[1])*slope + torque_offset
    error = float(local_agent[0]-line_x)
    rear_y = -settings["standoff"]
    if abs(error) > settings["alignment_tolerance"]:
        if local_agent[1] > -settings["retreat_clearance"]:
            move = np.array([0., rear_y-local_agent[1]])
            status = "retreat_before_align"
        else:
            staged_x = -(BODY_COG_Y-rear_y)*slope + torque_offset
            move = np.array([staged_x-local_agent[0], rear_y-local_agent[1]])
            status = "rear_align"
    else:
        forward = min(settings["push_step"], max(settings["min_push_step"], 1.5*delta[1]))
        move = np.array([slope*forward-settings["lateral_gain"]*error, forward])
        status = "contact_push"
    move = np.clip(move, -settings["push_step"], settings["push_step"])
    world = np.clip(rotation @ move, -40, 40)
    action = ((np.clip(prop[:2]+world,0,512)-prop[:2])/100).astype(np.float32)
    return action, dict(info,status=status,line_error=error,slope=slope,
                        torque_offset=torque_offset)


def contact_push_command(rgb, proprio, goal_rgb, settings):
    """Permitted-input entrypoint, stateless except for externally given settings."""
    return contact_command_from_poses(visible_tee_pose(rgb), visible_tee_pose(goal_rgb), proprio, settings)
