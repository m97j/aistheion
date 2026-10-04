"""Causal sensor and classical controls for the T68 information audit.

These controls test shortcuts and sensor dependence. They are not trained
baselines, a general PushT solver or proof that learned memory is necessary.
"""
from __future__ import annotations

import math
import numpy as np

from ..control.visual_push import block_pixels
from ..control.visual_push_filled import filled_block_image, visual_push_filled_command

MODES = ("live", "blackout_reactive", "blackout_memory", "frozen_scene",
         "goal_direction", "hold", "goal_replay")


def validate_information_contract(c):
    if c["schema"] != "aistheion.contact-information.v1" or c["unit"] != "T68":
        raise ValueError("unknown information contract")
    if (c["horizon"], c["resolution"], c["blackout"], c["scripted_hold_ticks"],
        c["family_count"], c["variants_per_family"]) != (24, 96, [1, 4], 1, 4, 2):
        raise ValueError("registered geometry or timing changed")
    if c["modes"] != list(MODES):
        raise ValueError("registered controls changed")
    if c["budget"] != dict(native_attempts=3000, phase_seconds=300,
                           complete_runs=2, training_updates=0, gpu_hours=0):
        raise ValueError("execution allowance changed")
    if any(c[k] is not False for k in
           ("scientific_admission", "study_family_materialization", "final_access")):
        raise ValueError("scientific admission is not earned")
    return c


def information_cases(c):
    """Four paired ancestors; fixed nuisance variation, never outcome sampling."""
    validate_information_contract(c)
    cases = []
    for family in range(4):
        angle = math.pi / 8 + family * math.pi / 2
        rotation = np.array([[math.cos(angle), -math.sin(angle)],
                             [math.sin(angle), math.cos(angle)]])
        origin = np.array([241. + 17 * (family % 2), 229. + 19 * (family // 2)])
        agent = origin + rotation @ np.array([0., -40.])
        target = origin + rotation @ np.array([0., 32. + 16 * family])
        for variant, sign in enumerate((-1., 1.)):
            offset = [16. * sign, 0.] if family % 2 == 0 else [0., 12. * sign]
            block = origin + rotation @ np.array(offset)
            cases.append(dict(
                family_id=f"{c['namespace']}-engineering-{family:02d}",
                case_id=f"{c['namespace']}-engineering-{family:02d}-v{variant}",
                role="engineering", variant=variant, seed=680100 + family,
                state=[*agent.tolist(), *block.tolist(), angle, 0., 0.],
                goal_state=[20., 20., *target.tolist(), angle, 0., 0.]))
    return cases


def checked_image(rgb, resolution=96):
    if not isinstance(rgb, np.ndarray) or rgb.shape != (3, resolution, resolution) or rgb.dtype != np.uint8:
        raise ValueError("expected CHW uint8 scene")
    return rgb.copy()


def goal_block_image(rgb):
    """Visible palette extraction only; no simulator labels or coordinates."""
    return filled_block_image(checked_image(rgb))


def observation_image(rgb, tick, mode, c):
    if type(tick) is not int or not 0 <= tick <= c["horizon"]:
        raise ValueError("invalid observation tick")
    if mode not in MODES:
        raise ValueError("unknown control")
    image = checked_image(rgb, c["resolution"])
    if mode in ("blackout_reactive", "blackout_memory") and c["blackout"][0] <= tick < c["blackout"][1]:
        image.fill(0)
    # First-image memory is updated inside the policy, not substituted by the
    # environment. Goal-only, hold and replay policies receive no scene pixels.
    if mode in ("goal_direction", "hold", "goal_replay"):
        image.fill(0)
    return image


def goal_direction_command(proprio, goal_rgb):
    """Untuned goal-only chase reference; no initial scene or evaluator state."""
    points = block_pixels(goal_rgb)
    if points is None:
        return np.zeros(2, np.float32), "missing_goal"
    delta = points.mean(0) - proprio[:2]
    distance = float(np.linalg.norm(delta))
    if distance <= 5:
        return np.zeros(2, np.float32), "goal_agent_reached"
    displacement = np.clip(delta, -40, 40)
    return ((np.clip(proprio[:2] + displacement, 0, 512) - proprio[:2]) / 100).astype(np.float32), "goal_chase"


class InformationPolicy:
    """One-episode state, with no family/state/success arguments.

    Replay is explicitly supplied from a previously executed donor episode.
    It is an evaluation-derived diagnostic, never a deployable trained policy.
    """
    def __init__(self, mode, c, replay=None):
        validate_information_contract(c)
        if mode not in MODES:
            raise ValueError("unknown control")
        self.mode, self.c, self.tick = mode, c, 0
        self.first = self.last = None
        self.replay = None
        if mode == "goal_replay":
            a = np.asarray(replay)
            if a.shape != (c["horizon"], 2) or not np.isfinite(a).all() or np.max(np.abs(a)) > .400001:
                raise ValueError("invalid donor action sequence")
            self.replay = a.astype(np.float32, copy=True)
        elif replay is not None:
            raise ValueError("replay supplied to non-replay policy")

    def command(self, scene_rgb, proprio, goal_rgb, tick):
        if type(tick) is not int or tick != self.tick or tick >= self.c["horizon"]:
            raise ValueError("policy requires a consecutive reset-origin history")
        scene = checked_image(scene_rgb)
        goal = checked_image(goal_rgb)
        prop = np.asarray(proprio, dtype=np.float64)
        if prop.shape != (4,) or not np.isfinite(prop).all():
            raise ValueError("invalid proprioception")
        if tick == 0:
            self.first = scene.copy()
        hidden = self.mode in ("blackout_reactive", "blackout_memory") and 1 <= tick < 4
        if not hidden:
            self.last = scene.copy()
        used = self.first if self.mode == "frozen_scene" else self.last if self.mode == "blackout_memory" else scene
        if tick == 0 or self.mode == "hold":
            command, status = np.zeros(2, np.float32), "scripted_hold" if tick == 0 else "hold"
        elif self.mode == "goal_replay":
            command, status = self.replay[tick].copy(), "donor_replay"
        elif self.mode == "goal_direction":
            command, status = goal_direction_command(prop, goal)
        else:
            command, diagnostic = visual_push_filled_command(used, prop, goal)
            status = diagnostic["status"]
        self.tick += 1
        return command, {"status": status, "controller_image": used.copy(),
                         "memory_used": self.mode in ("frozen_scene", "blackout_memory") and tick > 0}


def current_input_equal(a, b):
    """Compare the complete permitted current packet, excluding identity labels."""
    keys = ("scene_rgb", "goal_rgb", "proprio", "previous_applied_action", "elapsed_tick")
    if set(a) != set(keys) or set(b) != set(keys):
        raise ValueError("current packet differs from the declared allowlist")
    return all(np.array_equal(a[k], b[k]) for k in keys)
