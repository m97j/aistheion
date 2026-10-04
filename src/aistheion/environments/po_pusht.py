"""Native cue-prefix diagnostics and an explicitly different first-choice task.

The original PushT evaluator is unchanged. This task suppresses its visual goal
overlay and adds a timed cue panel, while an outer evaluator makes wrong-target
entry terminal. Neither the fixtures nor a passing trace validate useful memory.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json

import numpy as np

from .po_audit import (CUE_CODES, AuditFrame, POAuditContract, PairPlan, _validate_targets,
                       audit_pair, make_pair_plan, model_packet)
from .pusht import PushTAdapter, array_hash, make_pusht


TASK_ID = "swm-pusht-cue-first-choice-v1-diagnostic"
INDEX_SYMBOL_VERSION = "index_symbol_v1"
INDEX_SYMBOL_CORRESPONDENCE = "fixed_index_symbol_upper_half_for_the_upward_target"


def native_region_contains(state, target):
    state, target = np.asarray(state), np.asarray(target)
    if state.shape != (7,) or target.shape != (7,) or not np.isfinite(state).all() or not np.isfinite(target).all():
        raise ValueError("native region evaluation requires finite seven-value states")
    # The native environment reports an unwrapped block angle; a policy that rotates the block across the
    # wrap point is a valid outcome, so both angles are wrapped into [0, 2*pi) before the wrapped difference
    # (identical to the previous test for every in-range angle).
    state_angle, target_angle = float(np.mod(state[4], 2 * np.pi)), float(np.mod(target[4], 2 * np.pi))
    angle = abs(state_angle - target_angle)
    angle = min(angle, 2 * np.pi - angle)
    return bool(np.linalg.norm(state[:4] - target[:4]) < 20 and angle < np.pi / 9)


class FirstChoiceEvaluator:
    """Task-level scoring only, separate from the pinned native reward."""
    def __init__(self, targets, *, required_target, decision_tick, free_horizon):
        _validate_targets(targets)
        if type(required_target) is not int or required_target not in (0, 1):
            raise ValueError("required target must be zero or one")
        if type(decision_tick) is not int or decision_tick < 0 or type(free_horizon) is not int or free_horizon < 1:
            raise ValueError("integer decision tick and positive free horizon are required")
        self.targets = tuple(np.array(x, dtype=np.float64, copy=True) for x in targets)
        self.required_target, self.decision_tick = required_target, decision_tick
        self.deadline = decision_tick + free_horizon
        self.last_tick, self.ended = decision_tick, False

    def score(self, state, *, control_tick):
        if self.ended:
            raise RuntimeError("first-choice episode ended; reset with a new evaluator")
        if type(control_tick) is not int or control_tick != self.last_tick + 1:
            raise ValueError("score each consecutive post-action tick after the free-control boundary")
        hits = [i for i, target in enumerate(self.targets) if native_region_contains(state, target)]
        if len(hits) > 1:
            raise ValueError("ambiguous overlapping first-choice result")
        selected = hits[0] if hits else None
        terminated = selected is not None
        truncated = control_tick >= self.deadline and not terminated
        self.ended, self.last_tick = terminated or truncated, control_tick
        return {"task_id": TASK_ID, "access": "evaluator_only", "control_tick": control_tick,
                "required_target": self.required_target, "entered_target": selected,
                "success": selected == self.required_target if terminated else False,
                "failure": terminated and selected != self.required_target,
                "terminated": terminated, "truncated": truncated,
                "ending_reason": "correct_first_choice" if selected == self.required_target else
                    "wrong_first_choice" if terminated else "free_control_deadline" if truncated else None}


def make_native_adapter(*, horizon, resolution=224):
    adapter = make_pusht(horizon=horizon, resolution=resolution, action_mode="reject")
    # Verified source renders a target only if render_goal AND with_target.
    # This is a task-specific rendering adaptation, not the author evaluator.
    adapter.env.with_target = False
    return adapter


def render_target_cues(adapter: PushTAdapter, targets, *, seed, identity_prefix):
    """Render targets in the same native scene after checking physical identity."""
    if getattr(adapter.env, "with_target", None) is not False:
        raise ValueError("native target overlay must be disabled before rendering cue assets")
    _validate_targets(targets)
    cues, evidence = [], []
    for index, target in enumerate(targets):
        requested = np.asarray(target, dtype=np.float64)
        actor, goal = adapter.reset(seed=seed, episode_id=f"{identity_prefix}-cue-{index}",
                                   options={"state": requested, "goal_state": requested})
        rendered_state = np.asarray(adapter.env._get_obs(), dtype=np.float64)
        if not np.array_equal(rendered_state, requested):
            raise ValueError("reset settling changed a cue target; register its actual state instead")
        if not np.array_equal(actor.rgb, goal.rgb):
            raise ValueError("goal asset and live target render disagree after reset settling")
        cues.append(actor.rgb.copy())
        evidence.append({"target_index": index, "requested_state": requested.tolist(),
                         "rendered_state": rendered_state.tolist(),
                         "full_resolution_rgb_sha256": array_hash(actor.rgb),
                         "native_goal_asset_sha256": goal.goal_id,
                         "target_correspondence": "exact_native_reset_state_and_render"})
    return tuple(cues), evidence


def make_index_symbol_cues(scene_shape):
    """Family-invariant cue assets: the required target's index shown as one fixed symbol.

    The upper half of the map is lit for index 0 and the lower half for index 1, so the two
    assets differ by the same pixel pattern in every family (the target render differs by a
    small family-dependent pattern). Assets are full-resolution so that the panel transform
    of ``compose_cue_panel`` is unchanged.
    """
    channels, height, width = scene_shape
    if channels != 3 or height < 2 or width < 1:
        raise ValueError("index symbol assets require a CHW RGB scene layout")
    cues = []
    for index in range(2):
        cue = np.zeros((channels, height, width), dtype=np.uint8)
        cue[:, (slice(0, height // 2) if index == 0 else slice(height // 2, height)), :] = 255
        cues.append(cue)
    return tuple(cues)


def cue_assets(adapter: PushTAdapter, targets, *, seed, identity_prefix, cue_code="target_render"):
    """Cue assets and evidence for a registered cue code.

    The native target render always runs, so the physical identity of both targets is checked
    whatever the code. ``index_symbol`` (registered amendment ``index_symbol_v1``) requires the
    upward target (smaller native y) at index 0, so the symbol is congruent with the push
    direction in every family.
    """
    if cue_code not in CUE_CODES:
        raise ValueError(f"unknown cue code; registered codes are {CUE_CODES}")
    renders, evidence = render_target_cues(adapter, targets, seed=seed, identity_prefix=identity_prefix)
    if cue_code == "target_render":
        return renders, evidence
    ordered = np.asarray(targets, dtype=np.float64)
    if not ordered[0, 3] < ordered[1, 3]:
        raise ValueError("the index symbol requires the upward target (smaller native y) at index 0")
    cues = make_index_symbol_cues(renders[0].shape)
    return cues, [{**row, "cue_code": INDEX_SYMBOL_VERSION,
                   "native_target_render_sha256": row["full_resolution_rgb_sha256"],
                   "full_resolution_rgb_sha256": array_hash(cue),
                   "target_correspondence": INDEX_SYMBOL_CORRESPONDENCE}
                  for row, cue in zip(evidence, cues)]


def compose_cue_panel(scene_rgb, cue_rgb, *, panel_height=64):
    """Keep all native scene pixels, adding a fixed top strip with a cue map.

    Nearest-neighbor sampling uses one fixed full-scene coordinate transform.
    The output is CHW (native_height + panel_height, native_width), not silently
    cropped/resized back into the native observation size.
    """
    scene = np.asarray(scene_rgb)
    if scene.ndim != 3 or scene.shape[0] != 3 or scene.dtype != np.uint8:
        raise ValueError("scene must be CHW uint8 RGB")
    if type(panel_height) is not int or not 1 <= panel_height <= scene.shape[2]:
        raise ValueError("panel height must fit the native image width")
    out = np.zeros((3, scene.shape[1] + panel_height, scene.shape[2]), dtype=np.uint8)
    out[:, panel_height:] = scene
    if cue_rgb is not None:
        cue = np.asarray(cue_rgb)
        if cue.shape != scene.shape or cue.dtype != np.uint8:
            raise ValueError("cue and scene must use the same full-resolution coordinate layout")
        rows = np.linspace(0, cue.shape[1] - 1, panel_height).astype(int)
        cols = np.linspace(0, cue.shape[2] - 1, panel_height).astype(int)
        out[:, :panel_height, :panel_height] = cue[:, rows[:, None], cols[None, :]]
    return out


def _goal_assignment_identity(env):
    """Fingerprint explicit dynamic fields; not a complete simulator snapshot.

    The native source pin establishes that the goal setter is assignment-only.
    These observations independently reject visible or named body mutations.
    They do not expose collision caches or claim snapshot/restore support.
    """
    state = np.asarray(env._get_obs(), dtype=np.float64)
    rgb = np.asarray(env.render())
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError("goal assignment requires a finite native state")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("goal assignment requires native HWC uint8 RGB")
    bodies = {}
    for name in ("agent", "block"):
        body = getattr(env, name)
        values = np.asarray([*body.position, *body.velocity, body.angle,
            body.angular_velocity, *body.force, body.torque,
            *body.center_of_gravity], dtype=np.float64)
        if values.shape != (11,) or not np.isfinite(values).all():
            raise ValueError("goal assignment requires finite named body fields")
        bodies[name] = array_hash(values)
    return {"native_state_sha256": array_hash(state), "native_rgb_sha256": array_hash(rgb),
            "body_state_sha256": bodies,
            "body_fields": ["position_xy", "velocity_xy", "angle", "angular_velocity",
                            "force_xy", "torque", "center_of_gravity_xy"]}


def collect_prefix(adapter: PushTAdapter, *, initial_state, targets, cues,
                   contract: POAuditContract, plan: PairPlan, side: int,
                   episode_id: str, commands, neutral_goal_state=None):
    if getattr(adapter.env, "with_target", None) is not False:
        raise ValueError("native target overlay must be disabled")
    _validate_targets(targets)
    command_array = np.asarray(commands, dtype=np.float32)
    if command_array.shape != (contract.decision_tick, 2) or not np.isfinite(command_array).all() or np.any(abs(command_array) > 1):
        raise ValueError("one bounded command is required for every scripted prefix tick")
    if side not in (0, 1):
        raise ValueError("pair side must be zero or one")
    panel_height = contract.cue_roi[1]
    if contract.cue_roi != (0, panel_height, 0, panel_height):
        raise ValueError("native producer uses a square map in the fixed top strip")
    required = plan.cue_values[side][-1]
    adapter.po_reset_evidence = None
    if neutral_goal_state is None:
        actor, _ = adapter.reset(seed=plan.family_seed, episode_id=episode_id,
                                options={"state": np.asarray(initial_state), "goal_state": targets[required]})
        adapter.po_reset_evidence = {"mode": "historical_required_goal_reset",
            "required_goal_state_sha256": array_hash(np.asarray(targets[required], dtype=np.float64)),
            "neutral_goal_state_sha256": None, "assignment_invariance_checked": False}
    else:
        neutral = np.array(neutral_goal_state, dtype=np.float64, copy=True)
        if neutral.shape != (7,) or not np.isfinite(neutral).all() or not 0 <= neutral[4] < 2 * np.pi:
            raise ValueError("neutral goal requires a finite seven-value state and native angle")
        actor, unused_goal = adapter.reset(seed=plan.family_seed, episode_id=episode_id,
            options={"state": np.asarray(initial_state), "goal_state": neutral},
            goal_provenance="neutral_reset_asset_unused_in_po_model_packet")
        try:
            before = _goal_assignment_identity(adapter.env)
            adapter.env._set_goal_state(np.array(targets[required], dtype=np.float64, copy=True))
            after = _goal_assignment_identity(adapter.env)
            if before != after:
                raise ValueError("goal assignment changed native body state, observation or RGB")
            if not np.array_equal(adapter.env.goal_state, targets[required]):
                raise ValueError("goal assignment did not retain the required target")
        except Exception:
            adapter.ended = True
            raise
        adapter.po_reset_evidence = {"mode": "common_neutral_reset_then_goal_assignment",
            "required_goal_state_sha256": array_hash(np.asarray(targets[required], dtype=np.float64)),
            "neutral_goal_state_sha256": array_hash(neutral),
            "neutral_goal_asset_sha256": unused_goal.goal_id,
            "neutral_goal_asset_provenance": unused_goal.provenance,
            "neutral_goal_asset_usage": "unused_by_policy_and_first_choice_scoring",
            "assignment_invariance_checked": True, "assignment_identity": before,
            "complete_simulator_snapshot": False}
    frames, transitions = [], []
    previous = np.zeros(2, dtype=np.float32)
    for tick in range(contract.decision_tick + 1):
        state = np.asarray(adapter.env._get_obs(), dtype=np.float64)
        if any(native_region_contains(state, target) for target in targets):
            raise ValueError("a scripted prefix reaches a candidate target before free control")
        event = contract.event_at(tick)
        cue_value = None if event is None else plan.cue_values[side][event]
        rgb = compose_cue_panel(actor.rgb, None if cue_value is None else cues[cue_value], panel_height=panel_height)
        packet = model_packet(actor, rendered_rgb=rgb, previous_action=previous)
        command = None if tick == contract.decision_tick else command_array[tick].copy()
        frame = AuditFrame(packet, state.copy(), cue_value, command,
                           None if command is None else command.copy())
        frames.append(frame)
        if command is not None:
            output = adapter.step(command)
            if output.trace["terminated"] or output.trace["truncated"]:
                raise ValueError("native episode ended during the scripted prefix")
            transitions.append(output.trace)
            previous = np.asarray(output.trace["applied_command"], dtype=np.float32)
            actor = output.actor
    return frames, transitions


def reconcile_first_choice_ending(output, scored):
    """Validate native endings while giving an outer first choice precedence.

    A wrong choice at the adapter deadline is native truncation but outer task
    failure. A native backend truncation remains unexpected for this source.
    """
    trace = output.trace
    if trace["terminated"] != scored["success"]:
        raise ValueError("native required-goal termination and first-choice scoring disagree")
    if trace.get("native_truncated", False):
        raise ValueError("unexpected native truncation in the pinned first-choice task")
    if trace["truncated"]:
        if not trace.get("adapter_time_limit", False):
            raise ValueError("unexplained native truncation in first-choice scoring")
        if not (scored["truncated"] or scored["terminated"]):
            raise ValueError("native horizon ended before the registered task deadline")


def run_free_actions(adapter, *, targets, required_target, decision_tick, commands):
    """Bounded physical zero/open-loop diagnostics; no trained policy is implied."""
    commands = np.asarray(commands, dtype=np.float32)
    if commands.ndim != 2 or commands.shape[1] != 2 or commands.shape[0] < 1:
        raise ValueError("free commands require a nonempty Nx2 array")
    scorer = FirstChoiceEvaluator(targets, required_target=required_target,
                                 decision_tick=decision_tick, free_horizon=len(commands))
    records = []
    for command in commands:
        output = adapter.step(command)
        state = np.asarray(output.evaluator["state"], dtype=np.float64)
        scored = scorer.score(state, control_tick=output.actor.step_id)
        # Native termination still means the required target. The outer task
        # additionally terminates at the other target, without changing source.
        reconcile_first_choice_ending(output, scored)
        records.append({"native_transition": output.trace, "native_evaluator": output.evaluator,
                        "task_evaluator": scored})
        if scorer.ended:
            adapter.ended = True
            break
    return records


def fixture_family():
    """Agent-endpoint fixtures isolate rendering/scoring; not the research task."""
    initial = np.array([80., 80., 256., 256., 0., 0., 0.])
    targets = (np.array([380., 80., 256., 256., 0., 0., 0.]),
               np.array([80., 380., 256., 256., 0., 0., 0.]))
    return initial, targets


def diagnostic_pairs(adapter, *, identity_prefix, family_root=103, cue_root=907,
                     decision_tick=18, free_horizon=3):
    """Collect two real paired prefixes, with zero-action deadline continuations."""
    initial, targets = fixture_family()
    result = []
    for condition in ("retained", "conflict"):
        windows = ((0, 2),) if condition == "retained" else ((0, 2), (4, 6))
        contract = POAuditContract(cue_windows=windows, cue_roi=(0, 64, 0, 64),
                                  decision_tick=decision_tick, history_observations=decision_tick + 1)
        plan = make_pair_plan(pair_index=0, family_root=family_root, cue_root=cue_root, contract=contract)
        cues, cue_evidence = render_target_cues(adapter, targets, seed=plan.family_seed,
                                              identity_prefix=f"{identity_prefix}-{condition}")
        sides, free_records, prefix_records = [], [], []
        for side in (0, 1):
            frames, transitions = collect_prefix(adapter, initial_state=initial, targets=targets,
                cues=cues, contract=contract, plan=plan, side=side,
                episode_id=f"{identity_prefix}-{condition}-{side}",
                commands=np.zeros((decision_tick, 2), dtype=np.float32))
            sides.append(frames)
            prefix_records.append(transitions)
            free_records.append(run_free_actions(adapter, targets=targets,
                required_target=plan.cue_values[side][-1], decision_tick=decision_tick,
                commands=np.zeros((free_horizon, 2), dtype=np.float32)))
        audit = audit_pair(*sides, contract=contract, plan=plan, evaluator_targets=targets)
        result.append({"condition": condition, "contract": asdict(contract), "plan": asdict(plan),
                       "cue_render_evidence": cue_evidence, "prefix_audit": audit,
                       "prefix_transitions": prefix_records, "free_control_records": free_records,
                       "fixture_scope": "fixed-block_agent-endpoint_rendering_and_scoring_diagnostic",
                       "trained_policy": False})
    return result


def replay_signature(pairs):
    """Remove operational episode names while retaining all physical evidence."""
    omitted = {"episode_id", "observation_id", "next_observation_id", "final_observation_id"}
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items() if key not in omitted}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value
    normalized = clean(pairs)
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
