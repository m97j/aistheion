"""Shape-specific staged control from a single visible scene and goal image.

Static waypoints are a form of historical memory, not learned belief. This
module has no simulator, numeric-state, episode-identity or reward interface.
"""
import numpy as np
from .contact_push import visible_tee_pose
from ..environments.task_information import checked_image

ARMS = ("initial_live", "initial_blackout", "shared_initial_blackout", "wait_reveal")


def actor_scene(rgb, tick, arm, donor=None):
    if arm not in ARMS or type(tick) is not int or not 0 <= tick < 24:
        raise ValueError("unregistered arm or tick")
    image = checked_image(rgb)
    if arm == "shared_initial_blackout":
        if donor is None: raise ValueError("fixed donor scene required")
        donor = checked_image(donor)
        if tick == 0: image = donor
    elif donor is not None:
        raise ValueError("donor supplied to ordinary actor arm")
    if (arm in ("initial_blackout", "shared_initial_blackout") and 1 <= tick < 4
            or arm == "wait_reveal" and tick < 4):
        image.fill(0)
    return image


def image_waypoints(scene_rgb, goal_rgb):
    current = visible_tee_pose(checked_image(scene_rgb))
    goal = visible_tee_pose(checked_image(goal_rgb))
    if current is None or goal is None:
        return None
    origin, rotation = current["origin"], current["rotation"]
    delta = rotation.T @ (goal["origin"] - origin)
    return dict(rear=(origin + rotation @ np.array([0., -25.])).tolist(),
                terminal=(origin + rotation @ np.array([0., delta[1] - 15.])).tolist(),
                scene_origin=origin.tolist(), goal_origin=goal["origin"].tolist(),
                scene_angle=float(current["angle"]), goal_angle=float(goal["angle"]),
                ignored_lateral_goal_offset=float(delta[0]))


class VisualStagingPolicy:
    """One capture per episode, no image refresh or pose feedback thereafter."""
    def __init__(self, capture_tick=0):
        if type(capture_tick) is not int or capture_tick not in (0, 4):
            raise ValueError("registered capture ticks are zero and four")
        self.capture_tick, self.tick = capture_tick, 0
        self.plan = None
        self.initialized = False

    def command(self, scene_rgb, proprio, goal_rgb, tick):
        if type(tick) is not int or tick != self.tick or not 0 <= tick < 24:
            raise ValueError("consecutive reset-origin ticks required")
        scene, goal = checked_image(scene_rgb), checked_image(goal_rgb)
        prop = np.asarray(proprio)
        if prop.shape != (4,) or prop.dtype.kind not in "fiu" or not np.isfinite(prop).all():
            raise ValueError("finite numeric proprioception required")
        if tick == self.capture_tick:
            self.plan = image_waypoints(scene, goal)
            self.initialized = True
        start = 1 if self.capture_tick == 0 else 4
        target = prop[:2].copy()
        if tick < start:
            status = "common_hold" if tick == 0 else "wait_for_reveal"
        elif self.plan is None:
            status = "missing_or_ambiguous_capture"
        else:
            status = "rear" if tick < start + 4 else "terminal"
            target = np.array(self.plan[status], dtype=np.float64)
        command = (np.clip(target-prop[:2], -40., 40.)/100.).astype(np.float32)
        self.tick += 1
        return command, dict(status=status, desired_target=target.tolist(),
                             capture_tick=self.capture_tick, initialized=self.initialized)


def validate_contract(c):
    expected = dict(unit="T72", horizon=24, resolution=96, blackout=[1,4],
                    arms=list(ARMS), approach_ticks=4, terminal_offset=0,
                    criteria=dict(success_distance=20., success_angle_degrees=20.,
                                  competent_min=6, active_block_motion_min=1.,
                                  active_cases_min=6, paired_alias_min=4,
                                  retain_original_successes=True),
                    budget=dict(native_attempts=1700, phase_seconds=300,
                                complete_runs=2, gpu_hours=0, training_updates=0),
                    scientific_admission=False, deployable_baseline=False)
    for key,value in expected.items():
        if c.get(key) != value: raise ValueError("registered contract changed: "+key)
    return c
