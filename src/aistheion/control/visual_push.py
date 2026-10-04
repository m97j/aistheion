"""Translation-only native-render feedback reference with permitted inputs.

This is a classical color-segmentation controller, not a learned policy, generic
PushT solver, or partial-observation baseline. It consumes no simulator objects,
case descriptors, numeric goals, clocks, or evaluator state.
"""
from __future__ import annotations

import numpy as np

BLOCK_RGB = np.array([119, 136, 153], dtype=np.float64)


def block_pixels(rgb):
    """Locate visible native block-colored pixels in 512-unit canvas coordinates."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[1:]) < 8:
        raise ValueError("expected CHW uint8 RGB image")
    distance = np.linalg.norm(rgb.astype(np.float64) - BLOCK_RGB[:, None, None], axis=0)
    ys, xs = np.nonzero(distance <= 25.0)
    if len(xs) < 8:
        return None
    return np.column_stack(((xs + .5) * 512 / rgb.shape[2],
                            (ys + .5) * 512 / rgb.shape[1]))


def visual_push_command(rgb, proprio, goal_rgb):
    """Return a bounded native relative target and image-derived diagnostics."""
    agent = np.asarray(proprio, dtype=np.float64)
    if agent.shape != (4,) or not np.isfinite(agent).all():
        raise ValueError("expected four finite proprioceptive coordinates")
    points, goal_points = block_pixels(rgb), block_pixels(goal_rgb)
    if points is None or goal_points is None:
        return np.zeros(2, dtype=np.float32), {"status": "missing_visual_block"}
    center, goal = points.mean(0), goal_points.mean(0)
    delta = goal - center
    distance = float(np.linalg.norm(delta))
    if distance <= 5:
        return np.zeros(2, dtype=np.float32), {"status": "visual_goal_reached", "distance": distance}
    direction = delta / distance
    lateral = np.array([-direction[1], direction[0]])
    offset = float((agent[:2] - center) @ lateral)
    rear = float(np.min((points - center) @ direction))
    staging = center + direction * (rear - 23)
    if abs(offset) > 9 or float((agent[:2] - staging) @ direction) > 35:
        displacement = staging - agent[:2]
        status = "align"
    else:
        displacement = direction * min(40, max(8, 2 * distance)) - lateral * offset
        status = "push"
    # This reference shares the model planner's per-axis radius-40 target bound.
    displacement = np.clip(displacement, -40, 40)
    target = np.clip(agent[:2] + displacement, 0, 512)
    command = ((target - agent[:2]) / 100).astype(np.float32)
    return command, {"status": status, "distance": distance,
                     "lateral_offset": offset, "block_centroid": center.tolist(),
                     "goal_centroid": goal.tolist()}


def contact_cases():
    """Fixed reserved developer families; no sampling or outcome-based filtering.

    Four diagonal rotations, three lateral offsets, and reset/approach variants.
    Body coordinates come from the pinned T shape: its front bar is at local y=0.
    These are geometry descriptors for the evaluator, never actor inputs.
    """
    cases = []
    for family, angle in enumerate(np.pi / 4 + np.arange(4) * np.pi / 2):
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        origin = np.array([250 + (family % 2) * 12, 250 + (family // 2) * 12])
        for offset in (-12, 0, 12):
            for mode, y, prefix in (("near_reset", -22, 0), ("approach_prefix", -70, 2)):
                agent = origin + rotation @ np.array([offset, y])
                target = origin + rotation @ np.array([0, 40])
                start = [float(v) for v in [*agent, *origin, angle, 0., 0.]]
                goal = [float(v) for v in [*agent, *target, angle, 0., 0.]]
                index = len(cases)
                cases.append({"id": f"contact-{index:02d}", "index": index,
                              "family": f"diagonal-{family}", "split": "reserved_developer",
                              "mode": mode, "prefix_ticks": prefix, "lateral_offset": offset,
                              "pair": {"index": index, "seed": 39000 + index,
                                       "start_state": start, "goal_state": goal}})
    return cases
