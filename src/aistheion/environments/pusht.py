"""Pinned single-slot PushT evaluation with explicit actor/evaluator separation.

This adapter does not implement a memory task or amend a sibling repository's
contract. It uses live RGB after reset and stops at the first episode ending;
the upstream dataset evaluator has a different initialization/loop contract.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import ActorObservation


SWM_VERSION = "0.0.6"
SOURCE_HASHES = {
    "stable_worldmodel/envs/pusht/env.py": "d8d0de35aaab5b846db4e79b0fbfd6b17375178cce40a25df5301c8030ca6d68",
    "stable_worldmodel/spaces.py": "1c4346e3498c70ef0f4ea3f8320687e52fd601d973907703bdcc5f90bf09b220",
    "stable_worldmodel/envs/utils.py": "38314dcabc556c954d64b1c2a1b558e32b48a0db092657dd745dcb960c9cf6f0",
    "stable_worldmodel/policy.py": "37a55735dd169f5200c79b61b760664deb996e3704d416831a3dea12102b9e7a",
    "stable_worldmodel/solver/cem.py": "d88c86dcd1bd1e6d89221ac22079a3efe296cc7566532de0d36605e2f1536050",
}


def audit_installed_source() -> dict:
    """Verify package identity before importing the optional simulator package."""
    distribution = metadata.distribution("stable-worldmodel")
    if distribution.version != SWM_VERSION:
        raise ValueError(f"stable-worldmodel=={SWM_VERSION} is required")
    actual = {}
    for name, expected in SOURCE_HASHES.items():
        path = Path(distribution.locate_file(name))
        actual[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual[name] != expected:
            raise ValueError(f"installed upstream source mismatch: {name}")
    return {"package": "stable-worldmodel", "version": SWM_VERSION,
            "verified_source_sha256": actual, "complete_environment_lock": False}


def array_hash(value: np.ndarray) -> str:
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _copy(value, shape, name, *, dtype=None):
    value = np.array(value, dtype=dtype, copy=True)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    value.flags.writeable = False
    return value


def _rgb(value, resolution):
    value = np.asarray(value)
    if value.dtype != np.uint8:
        raise ValueError("native renderer must provide uint8 RGB")
    value = _copy(value, (resolution, resolution, 3), "native RGB")
    return np.ascontiguousarray(value.transpose(2, 0, 1))


@dataclass(frozen=True)
class PermittedGoal:
    """Actor-visible goal image; numeric goal state is deliberately absent."""
    rgb: np.ndarray
    goal_id: str
    provenance: str


@dataclass(frozen=True)
class PushTStep:
    actor: ActorObservation
    trace: dict
    evaluator: dict


class PushTAdapter:
    """Single environment, explicit reset, no auto-reset or snapshot claims.

    ``reject`` is the default action contract. ``upstream_unclipped`` preserves
    the original environment's finite out-of-Box commands and logs their rate;
    it is never silently substituted for the bounded research contract.
    """
    def __init__(self, env: Any, *, horizon=50, resolution=224,
                 action_mode="reject", source_evidence=None):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if type(resolution) is not int or resolution < 1:
            raise ValueError("resolution must be a positive integer")
        if action_mode not in {"reject", "upstream_unclipped"}:
            raise ValueError("unsupported action mode")
        if not env.relative or env.action_scale != 100 or env.dt != .01 or env.control_hz != 10:
            raise ValueError("native dynamics/action timing differs from pinned contract")
        if env.action_space.shape != (2,):
            raise ValueError("native action width must be two")
        self.env, self.horizon, self.resolution = env, horizon, resolution
        self.action_mode, self.source_evidence = action_mode, source_evidence
        self.actor = None
        self.goal = None
        self.ended = True
        self.used_episode_ids = set()

    @property
    def contract(self):
        return {
            "contract_id": "swm-pusht-live-v1", "source_kind": "native_simulation",
            "backend": "stable-worldmodel/PushT", "backend_version": SWM_VERSION,
            "actor_allowlist": ["rgb", "proprio", "timestamp", "episode_id", "step_id"],
            "goal_allowlist": ["rgb", "goal_id", "provenance"],
            "proprio_fields": ["agent_x", "agent_y", "agent_velocity_x", "agent_velocity_y"],
            "proprio_units": ["canvas_coordinate", "canvas_coordinate", "canvas_coordinate/s", "canvas_coordinate/s"],
            "action_space": "relative_agent_PD_target_offset", "action_mode": self.action_mode,
            "action_scale": 100, "declared_action_bounds": [-1, 1],
            "clipping": "none", "control_dt": .1, "physics_dt": .01,
            "physics_steps_per_action": 10, "action_duration_control_ticks": 1,
            "observation_clock": "elapsed_control_time_since_post_reset_observation",
            "reset_note": "upstream reset includes internal physics settling; clock starts afterward",
            "horizon": self.horizon, "resolution": self.resolution,
            "autoreset": False, "vector_slots": 1, "snapshot_restore": False,
            "partial_vector_reset_verified": False,
            "memory_requirement_validated": False, "sibling_contract_adopted": False,
            "upstream_dataset_evaluator_reproduction": False,
        }

    def _observation(self, raw, episode_id, step_id):
        proprio = _copy(raw["proprio"], (4,), "proprioception", dtype=np.float64)
        rgb = _rgb(self.env.render(), self.resolution)
        rgb.flags.writeable = False
        return ActorObservation.from_payload({"rgb": rgb, "proprio": proprio,
            "timestamp": step_id * .1, "episode_id": episode_id, "step_id": step_id})

    def reset(self, *, seed: int, episode_id: str, options=None,
              goal_rgb=None, goal_provenance="native_reset_render"):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0,2**32)")
        if not isinstance(episode_id, str) or not episode_id or episode_id in self.used_episode_ids:
            raise ValueError("reset requires a new nonempty episode identity")
        options = options or {}
        if set(options) - {"state", "goal_state"}:
            raise ValueError("only explicit evaluator state/goal_state reset options are supported")
        clean_options = {k: _copy(v, (7,), k, dtype=np.float64).copy() for k, v in options.items()}
        self.ended = True
        raw, info = self.env.reset(seed=seed, options=clean_options)
        actor = self._observation(raw, episode_id, 0)
        goal = _rgb(info["goal"] if goal_rgb is None else goal_rgb, self.resolution)
        goal.flags.writeable = False
        self.goal = PermittedGoal(goal, array_hash(goal), goal_provenance)
        self.actor, self.ended = actor, False
        self.used_episode_ids.add(episode_id)
        return actor, self.goal

    def step(self, command) -> PushTStep:
        if self.ended or self.actor is None:
            raise RuntimeError("an explicit reset is required before another action")
        original = np.asarray(command)
        if original.dtype.kind not in "fiu" or original.shape != (2,) or not np.isfinite(original).all():
            raise ValueError("command must contain two finite real values")
        outside = bool(np.any(np.abs(original) > 1))
        if outside and self.action_mode == "reject":
            raise ValueError("command violates the registered [-1,1] action bounds")
        applied = original.astype(np.float32, copy=True)
        if not np.isfinite(applied).all():
            raise ValueError("command is not representable in the native action dtype")
        before = self.actor
        target = before.proprio[:2] + applied * 100
        try:
            raw, reward, terminated, native_truncated, info = self.env.step(applied.copy())
            if {"final_observation", "final_obs"} & set(info):
                raise ValueError("auto-reset/final-observation wrappers are outside this contract")
            after = self._observation(raw, before.episode_id, before.step_id + 1)
            state = _copy(raw["state"], (7,), "evaluator state", dtype=np.float64)
            if not np.array_equal(after.proprio, state[[0, 1, 5, 6]]):
                raise ValueError("proprioception disagrees with the pinned state field mapping")
            goal_state = _copy(info["goal_state"], (7,), "evaluator goal state", dtype=np.float64)
            success, distance = self.env.eval_state(goal_state, state)
            if not np.isfinite(reward) or not np.isfinite(distance):
                raise ValueError("nonfinite evaluator reward/distance")
            if bool(terminated) != bool(success) or not np.isclose(reward, -distance, atol=1e-9, rtol=1e-9):
                raise ValueError("native reward/termination disagrees with pinned evaluator")
            if not np.array_equal(np.asarray(self.env.latest_action), applied):
                raise ValueError("backend did not retain the applied relative command")
        except Exception:
            self.ended = True
            raise
        time_limit = after.step_id >= self.horizon and not bool(terminated)
        truncated = bool(native_truncated) or time_limit
        self.actor = after
        self.ended = bool(terminated) or truncated
        observation_id = lambda observation: f"{observation.episode_id}:{observation.step_id}"
        trace = {
            "contract_id": "swm-pusht-live-v1", "source_kind": "native_simulation",
            "episode_id": before.episode_id, "vector_slot_id": 0,
            "control_tick": before.step_id, "time_before": before.timestamp,
            "time_after": after.timestamp, "observation_id": observation_id(before),
            "next_observation_id": observation_id(after),
            "rgb_before_sha256": array_hash(before.rgb), "rgb_after_sha256": array_hash(after.rgb),
            "proprio_before": before.proprio.tolist(), "proprio_after": after.proprio.tolist(),
            "command": original.tolist(), "applied_command": applied.tolist(),
            "PD_target_canvas_xy": target.tolist(), "outside_declared_action_bounds": outside,
            "terminated": bool(terminated), "truncated": truncated,
            "native_truncated": bool(native_truncated), "adapter_time_limit": time_limit,
            "final_observation_id": observation_id(after) if self.ended else None,
            "next_reset_observation_id": None,
            "ending_reason": "success" if terminated else "time_limit" if time_limit else "native_truncation" if truncated else None,
        }
        evaluator = {"episode_id": before.episode_id, "step_id": after.step_id,
                     "access": "evaluator_only", "state": state.tolist(),
                     "goal_state": goal_state.tolist(), "reward": float(reward),
                     "state_distance": float(distance), "success": bool(success),
                     "failure": False if success else None}
        return PushTStep(after, trace, evaluator)

    def close(self):
        self.ended = True
        self.env.close()


def make_pusht(**kwargs) -> PushTAdapter:
    evidence = audit_installed_source()
    from stable_worldmodel.envs.pusht.env import PushT
    import inspect
    imported_hash = hashlib.sha256(Path(inspect.getfile(PushT)).read_bytes()).hexdigest()
    if imported_hash != SOURCE_HASHES["stable_worldmodel/envs/pusht/env.py"]:
        raise ValueError("imported PushT does not match the audited installed source")
    resolution = kwargs.get("resolution", 224)
    env = PushT(resolution=resolution, relative=True, render_mode="rgb_array")
    return PushTAdapter(env, source_evidence=evidence, **kwargs)
