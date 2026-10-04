"""A fixed, sensor-only scene blackout for composed partial-observation RGB.

The immutable schedule is chosen before evaluation outcomes. It depends only
on observation ticks and declared camera geometry, never on objects, goals,
hidden state, policy identity, or policy predictions. Evaluator diagnostics are
returned separately from the actor's image. This contract is serializable for
another producer; it does not assert that any sibling project implements it.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType

import numpy as np


SCHEMA_VERSION = "sensorimotor.scene-blackout.v1"
_FIXED_FIELDS = MappingProxyType({
    "schema_version": SCHEMA_VERSION,
    "observation_layout": "CHW_RGB_uint8",
    "timing": "observation_tick_half_open",
    "fill_value": 0,
})
_VARIABLE_FIELDS = frozenset({
    "windows", "decision_tick", "horizon", "cue_strip_height", "scene_height", "width"
})


def _integer(value, name, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be a built-in integer >= {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class SceneBlackoutContract:
    """Black out the complete native scene below an unchanged cue strip.

    ``horizon`` counts transitions, so observations have ticks ``0..horizon``.
    Windows use ``[start, stop)`` observation ticks and may include the terminal
    observation using ``stop == horizon + 1``. They must be in increasing order,
    non-overlapping, and start at or after ``decision_tick``. Thus the scripted
    prefix observations strictly before the free-control boundary stay visible.
    Adjacent windows are legal and remain distinct parts of the recorded plan.

    Constructor windows are immutable tuples of integer pairs. Use
    ``from_dict`` for the corresponding JSON list representation. An empty
    schedule is an explicit full-visibility control, not a missing contract.
    """

    windows: tuple[tuple[int, int], ...] = ()
    decision_tick: int = 18
    horizon: int = 173
    cue_strip_height: int = 64
    scene_height: int = 224
    width: int = 224

    def __post_init__(self):
        for name in ("decision_tick", "horizon", "cue_strip_height", "scene_height", "width"):
            _integer(getattr(self, name), name, minimum=1)
        if self.decision_tick > self.horizon:
            raise ValueError("decision_tick must not exceed the transition horizon")
        if type(self.windows) is not tuple:
            raise ValueError("windows must be an immutable tuple of integer pairs")
        previous_stop = self.decision_tick
        for window in self.windows:
            if type(window) is not tuple or len(window) != 2:
                raise ValueError("each window must be an immutable (start, stop) pair")
            start = _integer(window[0], "window start")
            stop = _integer(window[1], "window stop")
            if not self.decision_tick <= start < stop <= self.horizon + 1:
                raise ValueError("windows must be nonempty and inside [decision_tick, horizon + 1)")
            if start < previous_stop:
                raise ValueError("windows must be ordered and non-overlapping")
            previous_stop = stop

    @property
    def image_shape(self):
        """The complete actor image, including the entire cue strip."""
        return (3, self.cue_strip_height + self.scene_height, self.width)

    @property
    def scene_rectangle(self):
        """Fixed half-open ``(y_start, y_stop, x_start, x_stop)`` geometry."""
        return (self.cue_strip_height, self.cue_strip_height + self.scene_height, 0, self.width)

    def _window_index(self, observation_tick):
        _integer(observation_tick, "observation_tick")
        if observation_tick > self.horizon:
            raise ValueError("observation_tick exceeds the transition horizon")
        for index, (start, stop) in enumerate(self.windows):
            if start <= observation_tick < stop:
                return index
        return None

    def to_dict(self):
        """Return a fresh JSON-safe identity; callers cannot mutate this plan."""
        return {
            **_FIXED_FIELDS,
            "windows": [list(window) for window in self.windows],
            "decision_tick": self.decision_tick,
            "horizon": self.horizon,
            "cue_strip_height": self.cue_strip_height,
            "scene_height": self.scene_height,
            "width": self.width,
        }

    def to_json(self):
        """Canonical UTF-8 hash input, without whitespace or a trailing newline."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @property
    def sha256(self):
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, value):
        """Reject unknown keys, unsupported semantics, and ambiguous JSON types."""
        if type(value) is not dict or set(value) != set(_FIXED_FIELDS) | _VARIABLE_FIELDS:
            raise ValueError("scene blackout identity has missing or unknown fields")
        for name, expected in _FIXED_FIELDS.items():
            if type(value[name]) is not type(expected) or value[name] != expected:
                raise ValueError(f"unsupported scene blackout field: {name}")
        windows = value["windows"]
        if type(windows) is not list or any(type(window) is not list or len(window) != 2 for window in windows):
            raise ValueError("serialized windows must be JSON lists of two integers")
        return cls(**{name: value[name] for name in _VARIABLE_FIELDS if name != "windows"},
                   windows=tuple(tuple(window) for window in windows))


def apply_scene_blackout(rgb, *, observation_tick, contract: SceneBlackoutContract):
    """Return an independent CHW uint8 image; do not return evaluator metadata.

    No input array is modified, including on the no-op path. Only the fixed
    full native-scene rectangle is zero-filled on scheduled observation ticks.
    All channels and columns of the separate cue strip are retained exactly.
    """
    if type(contract) is not SceneBlackoutContract:
        raise ValueError("an exact SceneBlackoutContract is required")
    blackout = contract._window_index(observation_tick) is not None
    if not isinstance(rgb, np.ndarray) or rgb.shape != contract.image_shape or rgb.dtype != np.uint8:
        raise ValueError("RGB must be the complete configured CHW uint8 numpy image")
    result = np.array(rgb, dtype=np.uint8, copy=True, order="C", subok=False)
    if blackout:
        y_start, y_stop, x_start, x_stop = contract.scene_rectangle
        result[:, y_start:y_stop, x_start:x_stop] = 0
    return result


def visibility_diagnostic(*, observation_tick, contract: SceneBlackoutContract):
    """Evaluator-only schedule metadata, independent of pixels or hidden state.

    ``scene_visible`` describes the sensor intervention, not whether objects
    are visible through scene geometry. This object must not be added to the
    actor packet, proprioception, or policy inputs.
    """
    if type(contract) is not SceneBlackoutContract:
        raise ValueError("an exact SceneBlackoutContract is required")
    window_index = contract._window_index(observation_tick)
    return {
        "contract_sha256": contract.sha256,
        "observation_tick": observation_tick,
        "scene_visible": window_index is None,
        "window_index": window_index,
        "scene_rectangle_y0_y1_x0_x1": list(contract.scene_rectangle),
        "blacked_spatial_pixels": 0 if window_index is None else contract.scene_height * contract.width,
        "cue_strip_unchanged": True,
        "evaluator_only": True,
    }
