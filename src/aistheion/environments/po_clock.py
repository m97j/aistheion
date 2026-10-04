"""Train-only cue-template retrieval followed by elapsed-tick action replay.

This nonparametric shortcut control has no current-scene feedback, world model,
or privileged target input. It tests whether cue memory and a recorded action
clock can solve the small developer distribution.
"""
from __future__ import annotations

import numpy as np


ALGORITHM = "train_cue_pixel_mse_then_absolute_episode_tick_replay_v1"


def cue_template(rgb, *, prefix_steps=18, panel_height=64):
    """Select the latest nonblank observed cue before free control."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 4 or rgb.shape[1:] != (3, 288, 224) or rgb.dtype != np.uint8:
        raise ValueError("cue prototypes require original TCHW uint8 PO observations")
    if type(prefix_steps) is not int or not 0 < prefix_steps < len(rgb) or panel_height != 64:
        raise ValueError("prototype cue geometry/prefix differs from the registered task")
    visible = [index for index in range(prefix_steps) if rgb[index, :, :64, :64].any()]
    if not visible:
        raise ValueError("training episode has no visible cue before free control")
    return np.array(rgb[visible[-1], :, :64, :64], copy=True)


class CueClockPolicy:
    """Remember one observed cue and replay the closest train action sequence.

    Prototype order breaks ties deterministically. The observer accepts the
    same RGB/proprio/previous-action interface as learned policies, but uses
    only cue pixels and observation count. Missing cue, cleared memory and
    exhausted prototypes produce the bounded neutral command.
    """
    def __init__(self, prototypes, *, decision_tick=18):
        if type(decision_tick) is not int or decision_tick < 1 or not prototypes:
            raise ValueError("a positive decision tick and train prototypes are required")
        self.decision_tick = decision_tick
        self.prototypes = []
        for row in prototypes:
            cue = np.asarray(row["cue"])
            actions = np.array(row["actions"], dtype=np.float32, copy=True)
            if cue.shape != (3, 64, 64) or cue.dtype != np.uint8 or not cue.any():
                raise ValueError("prototype cue must be a nonblank native cue panel")
            if actions.ndim != 2 or actions.shape[1] != 2 or len(actions) <= decision_tick or not np.isfinite(actions).all() or np.any(abs(actions) > 1):
                raise ValueError("prototype actions must be complete finite bounded sequences")
            self.prototypes.append({"cue": cue.astype(np.float64) / 255.0, "actions": actions})
        self.reset()

    def reset(self):
        self.next_tick = 0
        self.latest_cue = None
        self.selected_index = None
        self.selected_distance = None
        self.memory_clears = 0
        self.clipped_commands = 0

    def clear_memory(self):
        self.latest_cue = None
        self.selected_index = None
        self.selected_distance = None
        self.memory_clears += 1

    def observe(self, rgb, proprio, previous_action, *, step_id):
        if type(step_id) is not int or step_id != self.next_tick:
            raise ValueError("clock policy requires consecutive observations from reset")
        rgb = np.asarray(rgb)
        if rgb.shape != (3, 288, 224) or rgb.dtype != np.uint8:
            raise ValueError("clock policy requires the original full PO image")
        prop, previous = np.asarray(proprio), np.asarray(previous_action)
        if prop.shape != (4,) or previous.shape != (2,) or not np.isfinite(prop).all() or not np.isfinite(previous).all() or np.any(abs(previous) > 1):
            raise ValueError("observation violates the permitted proprio/action interface")
        if step_id == 0 and np.any(previous != 0):
            raise ValueError("previous action must be zero at reset")
        panel = rgb[:, :64, :64]
        if step_id < self.decision_tick and panel.any():
            self.latest_cue = panel.astype(np.float64) / 255.0
        if step_id == self.decision_tick and self.latest_cue is not None:
            distances = [float(np.mean(np.square(self.latest_cue - row["cue"]))) for row in self.prototypes]
            self.selected_index = int(np.argmin(distances))
            self.selected_distance = distances[self.selected_index]
        self.next_tick += 1
        if self.selected_index is None:
            return np.zeros(2, dtype=np.float32)
        actions = self.prototypes[self.selected_index]["actions"]
        if step_id >= len(actions):
            return np.zeros(2, dtype=np.float32)
        return actions[step_id].copy()
