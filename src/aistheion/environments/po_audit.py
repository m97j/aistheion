"""Fail-closed paired transcript checks for a proposed PushT memory task.

This module checks information supplied to a model, not physical task validity
or learned memory. A native cue renderer and empirical controls remain required.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping

import numpy as np

from ..contracts import ActorObservation
from .pusht import array_hash


MODEL_FIELDS = frozenset({"rgb", "proprio", "previous_action", "goal_rgb", "timestamp", "step_id"})
# Registered cue codes: the native render of the required target (the original corpus) and the
# family-invariant index symbol (task amendment index_symbol_v1). A corpus carries one code.
CUE_CODES = ("target_render", "index_symbol")


@dataclass(frozen=True)
class POAuditContract:
    """Ticks are inclusive observations; cue window ends are exclusive."""
    cue_windows: tuple[tuple[int, int], ...] = ((0, 2),)
    cue_roi: tuple[int, int, int, int] = (0, 32, 0, 32)
    decision_tick: int = 18
    history_observations: int = 19
    control_dt: float = 0.1
    # The learned reveal control: the last cue window is the decision observation itself (ends at decision_tick + 1),
    # so the required target is visible at the decision and no hidden gap precedes it. Off for the memory task.
    reveal_at_decision: bool = False

    def __post_init__(self):
        if len(self.cue_windows) not in (1, 2):
            raise ValueError("register one cue or a cue followed by one authoritative update")
        previous_end = -1
        for start, end in self.cue_windows:
            if type(start) is not int or type(end) is not int or start < 0 or end <= start or start <= previous_end:
                raise ValueError("cue windows require separated increasing nonnegative integer ticks")
            previous_end = end
        if type(self.reveal_at_decision) is not bool:
            raise ValueError("reveal_at_decision must be a boolean")
        if self.reveal_at_decision:
            if type(self.decision_tick) is not int or self.cue_windows[-1] != (self.decision_tick, self.decision_tick + 1):
                raise ValueError("the reveal contract shows the authoritative cue exactly at the decision observation")
        elif type(self.decision_tick) is not int or self.decision_tick <= previous_end:
            raise ValueError("a positive hidden gap is required before the decision")
        if type(self.history_observations) is not int or self.history_observations <= self.decision_tick - self.cue_windows[-1][0]:
            raise ValueError("the complete authoritative cue must fit inside every arm's history")
        y0, y1, x0, x1 = self.cue_roi
        if any(type(x) is not int for x in self.cue_roi) or not (0 <= y0 < y1 and 0 <= x0 < x1):
            raise ValueError("cue ROI must be a positive integer rectangle")
        if not np.isfinite(self.control_dt) or self.control_dt != 0.1:
            raise ValueError("the selected native PushT contract uses control_dt=0.1")

    def event_at(self, tick: int) -> int | None:
        return next((i for i, (start, end) in enumerate(self.cue_windows) if start <= tick < end), None)


@dataclass(frozen=True)
class PairPlan:
    pair_index: int
    family_seed: int
    cue_seed: int
    cue_values: tuple[tuple[int, ...], tuple[int, ...]]


def make_pair_plan(*, pair_index: int, family_root: int, cue_root: int,
                   contract: POAuditContract) -> PairPlan:
    """Separate seed domains; both cue variants share one physical family.

    Deterministic seed derivation does not prove statistical independence. The
    roots, family split and emitted assignments must be frozen and audited.
    """
    if any(type(x) is not int or not 0 <= x < 2**32 for x in (pair_index, family_root, cue_root)):
        raise ValueError("pair index and roots must be uint32 integers")
    if family_root == cue_root:
        raise ValueError("use separately registered family and cue roots")
    def seed(domain, root):
        value = f"po-pusht-pair-v1/{domain}/{root}/{pair_index}".encode()
        return int.from_bytes(hashlib.sha256(value).digest()[:4], "little")
    family_seed, cue_seed = seed("family", family_root), seed("cue", cue_root)
    first = int(np.random.default_rng(cue_seed).integers(0, 2))
    left = tuple(first ^ (i % 2) for i in range(len(contract.cue_windows)))
    return PairPlan(pair_index, family_seed, cue_seed, (left, tuple(1 - x for x in left)))


def model_packet(actor: ActorObservation, *, rendered_rgb: np.ndarray,
                 previous_action: np.ndarray) -> dict:
    """Prepare an explicit candidate model packet; audit the actual consumed copy.

    ``rendered_rgb`` must come from the registered overlay-free cue renderer.
    This function cannot remove a native target overlay or verify its provenance.
    A persistent target image, episode identity and metadata are excluded.
    """
    return {"rgb": np.array(rendered_rgb, copy=True),
            "proprio": np.array(actor.proprio, copy=True),
            "previous_action": np.array(previous_action, dtype=np.float32, copy=True),
            "goal_rgb": np.zeros_like(rendered_rgb),
            "timestamp": actor.timestamp, "step_id": actor.step_id}


@dataclass(frozen=True)
class AuditFrame:
    actor: Mapping[str, object]
    physical_state: np.ndarray
    cue_value: int | None
    command_after: np.ndarray | None
    applied_after: np.ndarray | None
    terminated: bool = False
    truncated: bool = False


def _array(value, shape, name, dtype=None):
    result = np.asarray(value)
    if result.shape != shape or result.dtype.kind not in "fiu" or not np.isfinite(result).all():
        raise ValueError(f"{name}: finite numeric array of shape {shape} required")
    if dtype is not None and result.dtype != dtype:
        raise ValueError(f"{name}: dtype must be {dtype}")
    return result


def _same(left, right, name):
    if np.asarray(left).dtype != np.asarray(right).dtype or not np.array_equal(left, right):
        raise ValueError(f"paired {name} differ; an observable shortcut or unmatched prefix exists")


def _validate_targets(targets):
    a, b = (_array(x, (7,), "evaluator target") for x in targets)
    if any(not 0 <= target[4] < 2 * np.pi for target in (a, b)):
        raise ValueError("target angles must use the native [0,2*pi) convention")
    # Native success intersects an L2 radius-20 region in agent/block XY and
    # a wrapped-angle radius pi/9. Strictly separated support is conservative.
    xy = np.linalg.norm(a[:4] - b[:4])
    angle = abs((a[4] - b[4] + np.pi) % (2 * np.pi) - np.pi)
    if xy <= 40 and angle <= 2 * np.pi / 9:
        raise ValueError("target success regions overlap or touch; the task outcomes are not exclusive")


def audit_pair(left: list[AuditFrame], right: list[AuditFrame], *,
               contract: POAuditContract, plan: PairPlan,
               evaluator_targets: tuple[np.ndarray, np.ndarray]) -> dict:
    """Check a matched scripted prefix through the first free action decision.

    No free action occurs during this prefix. The two evaluator targets must
    have disjoint native terminal success regions. This supplies a necessary
    information diagnostic, not success probabilities or a trained-policy gate.
    Sequentially visiting both targets can still defeat native success scoring;
    first-choice or deadline scoring requires a separately validated task.
    """
    _validate_targets(evaluator_targets)
    if len(plan.cue_values) != 2 or any(len(x) != len(contract.cue_windows) for x in plan.cue_values):
        raise ValueError("cue assignments do not match the contract")
    if any(x not in (0, 1) for side in plan.cue_values for x in side):
        raise ValueError("cue assignments must be binary")
    if any(a == b for a, b in zip(*plan.cue_values)):
        raise ValueError("paired cue assignments must be complementary")
    if len(contract.cue_windows) == 2 and any(side[0] == side[1] for side in plan.cue_values):
        raise ValueError("conflict condition requires an authoritative changed cue")
    if len(left) != contract.decision_tick + 1 or len(right) != len(left):
        raise ValueError("complete paired prefix through decision_tick is required")
    transcript = []
    expected_shape = None
    for tick, frames in enumerate(zip(left, right)):
        snapshots = []
        for side, frame in enumerate(frames):
            if type(frame.terminated) is not bool or type(frame.truncated) is not bool or frame.terminated or frame.truncated:
                raise ValueError("the paired prefix cannot contain an ended or implicitly reset episode")
            payload = frame.actor
            if set(payload) != MODEL_FIELDS:
                raise ValueError("actual model packet violates the actor allowlist")
            if type(payload["step_id"]) is not int or payload["step_id"] != tick:
                raise ValueError("model tick differs from the aligned prefix")
            if not np.isfinite(payload["timestamp"]) or not np.isclose(payload["timestamp"], tick * contract.control_dt, atol=1e-12, rtol=0):
                raise ValueError("model clock differs from the registered control timing")
            rgb = np.asarray(payload["rgb"])
            if rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.dtype != np.uint8:
                raise ValueError("model RGB must be CHW uint8")
            if expected_shape is None:
                expected_shape = rgb.shape
            if rgb.shape != expected_shape:
                raise ValueError("RGB shape changes across pairs or ticks")
            y0, y1, x0, x1 = contract.cue_roi
            if y1 > rgb.shape[1] or x1 > rgb.shape[2]:
                raise ValueError("cue ROI exceeds the rendered image")
            goal = _array(payload["goal_rgb"], rgb.shape, "goal RGB", np.dtype("uint8"))
            if goal.any():
                raise ValueError("persistent goal channel must be blank; show the goal only as a timed cue")
            state = _array(frame.physical_state, (7,), "evaluator physical state")
            proprio = _array(payload["proprio"], (4,), "proprioception")
            if not np.array_equal(proprio, state[[0, 1, 5, 6]]):
                raise ValueError("actor proprioception differs from the native physical state")
            previous = _array(payload["previous_action"], (2,), "previous action", np.dtype("float32"))
            previous_expected = np.zeros(2, dtype=np.float32) if tick == 0 else (left, right)[side][tick - 1].applied_after
            _same(previous, previous_expected, "previous/applied action alignment")
            event = contract.event_at(tick)
            expected_cue = None if event is None else plan.cue_values[side][event]
            if frame.cue_value != expected_cue:
                raise ValueError("renderer cue label violates the registered event schedule")
            if tick == contract.decision_tick:
                if frame.command_after is not None or frame.applied_after is not None:
                    raise ValueError("audit prefix ends before the first free action")
            else:
                command = _array(frame.command_after, (2,), "scripted command")
                applied = _array(frame.applied_after, (2,), "applied command", np.dtype("float32"))
                if np.any(abs(command) > 1):
                    raise ValueError("scripted prefix violates bounded-action contract")
                _same(command.astype(np.float32), applied, "command/application")
            snapshots.append({"actor": {k: array_hash(np.asarray(v)) for k, v in payload.items()},
                              "state": array_hash(state), "cue": frame.cue_value,
                              "terminated": frame.terminated, "truncated": frame.truncated,
                              "command_after": None if frame.command_after is None else array_hash(np.asarray(frame.command_after)),
                              "applied_after": None if frame.applied_after is None else array_hash(np.asarray(frame.applied_after))})
        a, b = frames
        _same(a.physical_state, b.physical_state, "physical states")
        for key in MODEL_FIELDS - {"rgb"}:
            _same(a.actor[key], b.actor[key], key)
        if tick != contract.decision_tick:
            _same(a.command_after, b.command_after, "scripted commands (action externalization)")
            _same(a.applied_after, b.applied_after, "applied actions (action externalization)")
        ar, br = np.asarray(a.actor["rgb"]), np.asarray(b.actor["rgb"])
        if contract.event_at(tick) is None:
            _same(ar, br, "hidden-gap RGB (including any native goal overlay)")
        else:
            outside = np.ones(ar.shape, dtype=bool)
            outside[:, y0:y1, x0:x1] = False
            _same(ar[outside], br[outside], "non-cue RGB")
            if np.array_equal(ar[:, y0:y1, x0:x1], br[:, y0:y1, x0:x1]):
                raise ValueError("the registered cue is not visibly different across the pair")
        transcript.append(snapshots)
    digest = hashlib.sha256(json.dumps(transcript, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    identity = {"contract": asdict(contract), "plan": asdict(plan),
                "evaluator_target_sha256": [array_hash(np.asarray(x)) for x in evaluator_targets],
                "transcript_sha256": digest}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    gap_ticks = contract.decision_tick - contract.cue_windows[-1][1]
    return {"contract_id": "pusht-po-shortcut-audit-v1-draft", "pair_index": plan.pair_index,
            "status": "paired_prefix_checks_passed", "transcript_sha256": digest,
            "audit_identity_sha256": identity_hash, "identity": identity,
            "family_seed": plan.family_seed, "cue_seed": plan.cue_seed,
            "last_cue_values": [x[-1] for x in plan.cue_values],
            "observations_per_side": len(left), "hidden_gap_ticks": gap_ticks,
            "hidden_gap_seconds": gap_ticks * contract.control_dt,
            "last_visible_cue_to_decision_seconds": (gap_ticks + 1) * contract.control_dt,
            "native_renderer_validated": False, "memory_requirement_validated": False,
            "learned_reactive_equal_history_reveal_gate_passed": False,
            "action_externalization_after_first_free_action_audited": False}
