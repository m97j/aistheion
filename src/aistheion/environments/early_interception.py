"""Separate early-interception adapter and strict execution accounting.

The old PushT adapter is used only for audited construction/reset/rendering.
Its step/ending contract is never changed or continued after termination.
"""
from __future__ import annotations

import errno
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .dynamic_pusht import InitialMotion, make_dynamic_pusht
from .contact_materials import ContactObserver, apply_materials
from .pusht import array_hash


class InterceptionError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InterceptionError(message)


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def atomic_json_replace(path, value, *, attempts=6, sleep=time.sleep):
    """Retry only the same durable replacement on transient permission errors.

    No environment call, reservation increment, or model computation is repeated.
    Exhaustion preserves the temporary file for explicit reconciliation.
    """
    require(type(attempts) is int and 1 <= attempts <= 6, "bounded I/O attempts required")
    path = Path(path)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(attempts):
        try:
            os.replace(temp, path)
            return attempt
        except PermissionError as exc:
            transient = (getattr(exc, "winerror", None) in (5, 32, 33)
                         or exc.errno in (errno.EACCES, errno.EPERM))
            if not transient or attempt + 1 == attempts:
                raise
            sleep(.02 * 2**attempt)


class NativeBudget:
    """Reserve each complete native call before executing any of its steps.

    Incomplete calls retain their full reservation. A pending call on disk blocks
    further execution; no automatic crash retry or unaccounted reset is allowed.
    """
    def __init__(self, plan, path, clock=time.time):
        self.plan, self.path, self.clock = plan, Path(path), clock
        self.stage_caps = {s["name"]: s["native_resets_max"] for s in plan["stages"]}
        require(not self.path.with_suffix(".tmp").exists(), "unresolved persistence temporary; no automatic recovery")
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
            require(self.state["pending"] is None, "unresolved native call; no automatic retry")
        else:
            self.state = dict(started=None, resets=0, actions=0, reserved_steps=0,
                actual_steps=0, stage_resets={k: 0 for k in self.stage_caps}, pending=None)
            self._save()
        self.in_call = False
        self.call_steps = 0

    def _save(self):
        self.last_save_retries = atomic_json_replace(self.path, self.state)

    def check_time(self):
        start = self.state["started"]
        if start is not None:
            elapsed = self.clock() - start
            require(0 <= elapsed < self.plan["limits"]["wall_seconds_native"], "native wall cap")

    def begin(self, stage, kind):
        require(not self.in_call and self.state["pending"] is None, "overlapping native call")
        require(stage in self.stage_caps and kind in ("reset", "action"), "unregistered operation")
        self.check_time()
        limits, state = self.plan["limits"], self.state
        steps = 2 if kind == "reset" else 10
        require(state["reserved_steps"] + steps <= limits["space_steps"], "physics cap")
        if kind == "reset":
            require(state["resets"] < limits["native_resets"], "reset cap")
            require(state["stage_resets"][stage] < self.stage_caps[stage], "stage reset cap")
        else:
            require(state["actions"] < limits["control_actions"], "action cap")
        if state["started"] is None:
            state["started"] = self.clock()
        state["reserved_steps"] += steps
        if kind == "reset":
            state["resets"] += 1
            state["stage_resets"][stage] += 1
        else:
            state["actions"] += 1
        state["pending"] = dict(stage=stage, kind=kind, reserved_steps=steps)
        self._save()
        self.in_call, self.call_steps = True, 0

    def before_step(self, dt):
        require(self.in_call and dt == .01, "unaccounted physics call")
        self.check_time()
        require(self.call_steps < self.state["pending"]["reserved_steps"], "unexpected extra physics step")
        self.call_steps += 1
        self.state["actual_steps"] += 1

    def finish(self, valid=True):
        require(self.in_call, "no pending native call")
        expected = self.state["pending"]["reserved_steps"]
        self.in_call = False
        if not valid or self.call_steps != expected:
            self.state["pending"]["observed_steps"] = self.call_steps
            self.state["pending"]["failed"] = True
            self._save()
            raise InterceptionError("incomplete/failed native call; reservation retained")
        self.state["pending"] = None
        self._save()


def command32(command):
    a = np.asarray(command)
    require(a.shape == (2,) and a.dtype.kind in "fiu" and np.isfinite(a).all(),
            "two finite real command components required")
    # Native float32 +/-0.4 is the representable declared endpoint, not a
    # permission to send a larger float64 value and round it down.
    cap = float(np.float32(.4)) if a.dtype == np.float32 else .4
    require(bool((np.abs(a) <= cap).all()), "command outside declared bounds")
    return a.astype(np.float32, copy=True)


def overlay_goal(rgb, center, axis):
    image = np.asarray(rgb)
    require(image.shape == (3, 96, 96) and image.dtype == np.uint8, "goal RGB layout")
    rows, columns = np.indices((96, 96), dtype=np.float64)
    signed = (((columns+.5)*512/96-center[0])*axis[0]
              + ((rows+.5)*512/96-center[1])*axis[1])
    mask = np.minimum(abs(signed-30), abs(signed+30)) <= 512/96
    goal = image.copy()
    goal[:, mask] = np.array([255, 0, 255], dtype=np.uint8)[:, None]
    return goal


def actor_packet(raw_rgb, proprio, previous, goal, tick):
    require(type(tick) is int and 0 <= tick <= 20, "invalid observation tick")
    rgb = np.asarray(raw_rgb)
    require(rgb.shape == (3, 96, 96) and rgb.dtype == np.uint8, "actor RGB")
    p = np.asarray(proprio, dtype=np.float64)
    require(p.shape == (4,) and np.isfinite(p).all(), "actor proprio")
    visible = rgb.copy()
    if 3 <= tick < 10:
        visible.fill(0)
    return dict(masked_rgb=visible, proprio_xy_vxy=p.copy(),
                previous_applied_action=command32(previous), goal_rgb=goal.copy(),
                step_id=tick, timestamp=tick*.1)


class EventMonitor:
    """First-passage latch; records every physics sample without changing it."""
    def __init__(self, center, axis, theta):
        self.center = np.array(center, dtype=float)
        self.axis = np.array(axis, dtype=float)
        self.normal = np.array([-self.axis[1], self.axis[0]])
        self.theta = theta
        self.first_exit = None
        self.max_lateral = self.max_angle = 0.
        self.min_margin = 30.
        self.samples = []

    def observe(self, index, com, velocity, angle, omega):
        values = np.asarray([*com, *velocity, angle, omega], dtype=float)
        require(np.isfinite(values).all(), "nonfinite physics")
        delta = np.asarray(com) - self.center
        longitudinal = float(delta @ self.axis)
        lateral = float(abs(delta @ self.normal))
        angular = float(abs((angle-self.theta+math.pi) % (2*math.pi)-math.pi))
        if index >= 20:
            self.max_lateral = max(self.max_lateral, lateral)
            self.max_angle = max(self.max_angle, angular)
            self.min_margin = min(self.min_margin, 30-abs(longitudinal))
            if abs(longitudinal) >= 30 and self.first_exit is None:
                self.first_exit = dict(physics_index=index, time=index*.01,
                                      longitudinal=longitudinal)
        self.samples.append(dict(physics_index=index, time=index*.01,
            com=list(com), velocity=list(velocity), angle=float(angle), omega=float(omega),
            longitudinal=longitudinal, lateral=lateral, angle_error=angular))

    def metrics(self, tick):
        require(self.samples, "no observed physics")
        last = self.samples[-1]
        speed = float(np.linalg.norm(last["velocity"]))
        omega = abs(last["omega"])
        survived = self.first_exit is None and tick == 20
        success = (survived and speed <= 5 and omega <= .1
                   and self.max_lateral <= 40 and self.max_angle <= math.pi/6)
        rank = [int(success), int(survived),
                self.first_exit["time"] if self.first_exit else 2.,
                -max(speed/5, omega/.1, self.max_lateral/40, self.max_angle/(math.pi/6)),
                self.min_margin/30]
        return dict(success=bool(success), survived_to_20=survived, tick=tick,
            first_exit=self.first_exit, terminal_speed=speed, terminal_abs_omega=omega,
            max_lateral=self.max_lateral, max_angle=self.max_angle,
            min_margin=self.min_margin, rank=rank)


class EarlyInterception:
    """One fresh native episode; evaluator telemetry and actor packet are separate."""
    def __init__(self, case, budget, stage, episode_id):
        require(case["split"] == "development", "reserved family forbidden in T86")
        self.case, self.budget, self.stage = case, budget, stage
        self.episode_id = episode_id
        self.dynamic = make_dynamic_pusht(horizon=20, resolution=96)
        self.native = self.dynamic.base.env
        self.tick, self.ended, self.control_steps = 0, True, 0
        self.observer = None
        self.monitor = EventMonitor(case["goal_center"], case["boundary_axis"], case["state7"][4])
        self.actions, self.observations, self.raw_frames, self.controls = [], [], [], []
        original_setup = self.native._setup

        def setup():
            original_setup()
            native_step = self.native.space.step
            def counted_step(dt):
                self.budget.before_step(dt)
                native_step(dt)
                if self.budget.state["pending"]["kind"] == "action":
                    self.control_steps += 1
                    b = self.native.block
                    self.monitor.observe(self.control_steps, list(b.local_to_world(b.center_of_gravity)),
                                         list(b.velocity), b.angle, b.angular_velocity)
            self.native.space.step = counted_step
        self.native._setup = setup

    def reset(self):
        self.budget.begin(self.stage, "reset")
        valid = False
        try:
            raw, native_goal = self.dynamic.reset(seed=self.case["seed"], episode_id=self.episode_id,
                state=self.case["state7"], goal_state=self.case["native_goal_state7"],
                motion=InitialMotion(tuple(self.case["velocity"]), 0., 1.), access="evaluator_only")
            valid = True
        finally:
            self.budget.finish(valid)
        self.materials = apply_materials(self.dynamic, 0.)
        self.goal = overlay_goal(native_goal.rgb, self.case["goal_center"], self.case["boundary_axis"])
        self.observer = ContactObserver(self.native)
        self.ended = False
        self._record(raw.rgb, raw.proprio, [0., 0.])
        return self.observations[-1]

    def _record(self, rgb, proprio, previous):
        self.raw_frames.append(np.array(rgb, copy=True))
        self.observations.append(actor_packet(rgb, proprio, previous, self.goal, self.tick))

    def step(self, command):
        require(not self.ended, "no post-terminal action")
        applied = command32(command)
        require(self.tick >= 2 or bool((applied == 0).all()), "shared zero-action prefix")
        self.budget.begin(self.stage, "action")
        valid = False
        try:
            self.observer.begin(self.tick)
            raw, reward, terminated, truncated, info = self.native.step(applied)
            require(not truncated and not ({"final_observation","final_obs"} & set(info)),
                    "unexpected native truncation/autoreset")
            require(self.observer.substep == 10 and np.array_equal(self.native.latest_action, applied),
                    "native action/substep mismatch")
            require(np.isfinite(reward), "nonfinite native reward")
            state = np.asarray(raw["state"])
            require(state.shape == (7,) and np.isfinite(state).all()
                    and np.array_equal(np.asarray(raw["proprio"]), state[[0,1,5,6]]),
                    "raw state/proprio mismatch")
            require(np.allclose(state, self.native._get_obs(), atol=0, rtol=0), "native state changed")
            self.tick += 1
            actor = self.dynamic.base._observation(raw, self.episode_id, self.tick)
            self._record(actor.rgb, actor.proprio, applied)
            self.actions.append(applied.tolist())
            self.controls.append(dict(tick=self.tick-1, reward=float(reward),
                native_terminated=bool(terminated), native_truncated=bool(truncated),
                state=state.tolist()))
            self.ended = self.monitor.first_exit is not None or self.tick == 20
            valid = True
        finally:
            if not valid:
                self.ended = True
            self.budget.finish(valid)
        return self.observations[-1]

    def trace(self):
        return dict(contract_id="pusht-early-interception-v1", case=self.case,
            reset_receipt=self.dynamic.reset_receipt, materials=self.materials,
            actions=self.actions, controls=self.controls, metrics=self.monitor.metrics(self.tick),
            physics=self.monitor.samples, contacts=self.observer.events,
            observer_substeps=self.observer.substeps,
            goal_sha256=array_hash(self.goal),
            actor_fields=sorted(self.observations[0]),
            goal_source="native_pair_static_goal_with_registered_overlay")

    def arrays(self):
        return dict(raw_rgb=np.stack(self.raw_frames),
            actor_rgb=np.stack([p["masked_rgb"] for p in self.observations]),
            proprio=np.stack([p["proprio_xy_vxy"] for p in self.observations]),
            previous_action=np.stack([p["previous_applied_action"] for p in self.observations]),
            actions=np.asarray(self.actions, dtype=np.float32).reshape(-1,2), goal=self.goal)

    def close(self):
        if self.observer is not None:
            self.observer.close()
        self.ended = True
        self.dynamic.close()
