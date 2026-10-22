"""Learned-policy developer rollouts with an explicit actor/evaluator boundary.

Only RGB, proprioception and previously applied commands enter ``observe``.
Cue identities, target states and native success remain outside the policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from .po_pusht import (FirstChoiceEvaluator, collect_prefix, compose_cue_panel,
                       reconcile_first_choice_ending)
from .po_reachability import NEUTRAL_GOAL


# visible_latest_cue: the required cue composed into every free-tick observation (the original reveal form).
# visible_cue_at_decision: the required cue re-shown from the decision tick for the length of one registered cue
# window (the training-time panel timing), then blank as in training (the amended reveal form).
INTERVENTIONS = ("full", "reset_at_decision", "current_only", "visible_latest_cue", "visible_cue_at_decision")


class Policy(Protocol):
    def reset(self): ...
    def clear_memory(self): ...
    def observe(self, rgb, proprio, previous_action, *, step_id): ...


class StreamingPOPolicy:
    """One causal observation per call; no evaluator metadata accepted.

    The initial previous action is zero in the model's coordinates, matching
    the training shift. A diagnostic memory clear never changes that convention
    or silently starts a new episode. Normalized actions are unscaled before
    the explicit bounded-command clipping step; clipping is counted.
    """
    def __init__(self, model, *, normalization, normalize_proprio=False,
                 normalize_actions=False, device="cpu", execution="first"):
        if type(normalize_proprio) is not bool or type(normalize_actions) is not bool:
            raise ValueError("normalization flags must be explicit booleans")
        # Amendment A6: a chunked head executes its first action (``first``) or the weighted average of every stored
        # chunk's prediction for the current tick (``ensemble``, weights exp(-decay * age), the oldest prediction first).
        if execution not in ("first", "ensemble"):
            raise ValueError("execution must be first or ensemble")
        if execution == "ensemble" and getattr(model.config, "policy_chunk", 1) < 2:
            raise ValueError("ensemble execution requires a chunked head")
        self.execution = execution
        self.chunk = int(getattr(model.config, "policy_chunk", 1))
        self.ensemble_decay = float(getattr(model.config, "policy_ensemble_decay", 0.01))
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.normalize_proprio, self.normalize_actions = normalize_proprio, normalize_actions
        self.statistics = {}
        for name, width in (("proprio", model.config.proprio_dim),
                            ("actions", model.config.action_dim)):
            stats = normalization[name]
            mean, std = np.asarray(stats["mean"], dtype=np.float32), np.asarray(stats["std"], dtype=np.float32)
            if mean.shape != (width,) or std.shape != (width,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
                raise ValueError("invalid train-only normalization dimensions or values")
            self.statistics[name] = (mean, std)
        self.reset()

    def reset(self):
        self.caches = None
        self.next_tick = 0
        self.memory_clears = 0
        self.clipped_commands = 0
        self.chunks = []  # (tick predicted at, decoded chunk [chunk, action_dim]) of the current episode

    def clear_memory(self):
        self.caches = None
        self.memory_clears += 1
        self.chunks = []

    def _ensembled(self, tick, chunk):
        """The ACT temporal ensemble: every stored chunk whose span covers ``tick`` contributes its prediction for it."""
        self.chunks.append((tick, chunk))
        self.chunks = [(t, c) for t, c in self.chunks if t > tick - self.chunk]
        rows = [c[tick - t] for t, c in self.chunks]  # oldest first
        weights = np.exp(-self.ensemble_decay * np.arange(len(rows), dtype=np.float64))
        weights = weights / weights.sum()
        return (np.stack(rows).astype(np.float64) * weights[:, None]).sum(axis=0).astype(np.float32)

    @torch.inference_mode()
    def observe(self, rgb, proprio, previous_action, *, step_id):
        if type(step_id) is not int or step_id != self.next_tick:
            raise ValueError("policy must consume every consecutive observation from reset")
        rgb = np.asarray(rgb)
        c = self.model.config
        expected_height = getattr(c, "image_height", None) or c.image_size
        if rgb.shape != (3, expected_height, c.image_size) or rgb.dtype != np.uint8:
            raise ValueError("policy requires the complete configured CHW uint8 image")
        prop = np.array(proprio, dtype=np.float32, copy=True)
        previous = np.array(previous_action, dtype=np.float32, copy=True)
        if prop.shape != (c.proprio_dim,) or previous.shape != (c.action_dim,) or not np.isfinite(prop).all() or not np.isfinite(previous).all():
            raise ValueError("policy observation has invalid proprioception or previous command")
        if np.any(abs(previous) > 1) or (step_id == 0 and np.any(previous != 0)):
            raise ValueError("previous command must be bounded and zero at episode reset")
        if self.normalize_proprio:
            mean, std = self.statistics["proprio"]
            prop = (prop - mean) / std
        if self.normalize_actions and step_id:
            mean, std = self.statistics["actions"]
            previous = (previous - mean) / std
        def tensor(value):
            return torch.from_numpy(np.ascontiguousarray(value)).to(self.device).unsqueeze(0).unsqueeze(0)
        if self.chunk > 1:
            _, chunk_actions, caches = self.model.observe(tensor(rgb.astype(np.float32) / 255),
                tensor(prop), tensor(previous), self.caches, return_chunk=True)
            if chunk_actions.shape != (1, 1, self.chunk, c.action_dim) or not torch.isfinite(chunk_actions).all():
                raise FloatingPointError("policy produced an invalid action chunk")
            chunk = chunk_actions[0, 0].float().cpu().numpy().copy()
            action = self._ensembled(step_id, chunk) if self.execution == "ensemble" else chunk[0].copy()
        else:
            _, actions, caches = self.model.observe(tensor(rgb.astype(np.float32) / 255),
                tensor(prop), tensor(previous), self.caches)
            if actions.shape != (1, 1, c.action_dim) or not torch.isfinite(actions).all():
                raise FloatingPointError("policy produced an invalid command")
            action = actions[0, 0].float().cpu().numpy().copy()
        if self.normalize_actions:
            mean, std = self.statistics["actions"]
            action = action * std + mean
        if not np.isfinite(action).all():
            raise FloatingPointError("inverse action normalization produced a nonfinite command")
        clipped = np.clip(action, -1, 1).astype(np.float32)
        self.clipped_commands += int(not np.array_equal(clipped, action))
        self.caches, self.next_tick = caches, self.next_tick + 1
        return clipped


@dataclass(frozen=True)
class DescriptorPlan:
    """Cue assignment comes from a validated manifest, without a new RNG draw."""
    family_seed: int
    cue_values: tuple[tuple[int, ...], tuple[int, ...]]


def descriptor_plan(manifest, descriptor):
    rows = sorted((row for row in manifest["episodes"] if row["pair_id"] == descriptor["pair_id"]),
                  key=lambda row: row["side"])
    if len(rows) != 2 or [row["side"] for row in rows] != [0, 1]:
        raise ValueError("developer evaluation requires complete registered pairs")
    family = next(row for row in manifest["families"] if row["family_id"] == descriptor["family_id"])
    return DescriptorPlan(family["family_seed"], tuple(tuple(row["cue_values"]) for row in rows))


def run_policy_episode(adapter, policy: Policy, *, family, descriptor, contract,
                       plan, cues, free_horizon, intervention="full", episode_id=None):
    """Return evaluator-only records from one closed-loop first-choice episode.

    Prefix commands are externally scripted and observed by the policy, but its
    outputs are discarded until the declared free-control boundary. The normal
    ``full`` mode does not reset or truncate any backbone's history. Diagnostics
    are separate information interventions, never equally informed main arms.
    """
    if intervention not in INTERVENTIONS:
        raise ValueError("unknown history/cue intervention")
    if type(free_horizon) is not int or free_horizon < 1:
        raise ValueError("free horizon must be a positive integer")
    required = descriptor["required_target"]
    scorer = FirstChoiceEvaluator(family["targets"], required_target=required,
        decision_tick=contract.decision_tick, free_horizon=free_horizon)
    if adapter.horizon != scorer.deadline:
        raise ValueError("native adapter and outer task must share an exact deadline")
    policy.reset()
    frames, prefix = collect_prefix(adapter, initial_state=family["initial_state"],
        targets=family["targets"], cues=cues, contract=contract, plan=plan,
        side=descriptor["side"], episode_id=episode_id or descriptor["episode_id"],
        commands=family["prefix_commands"], neutral_goal_state=NEUTRAL_GOAL)
    reset = adapter.po_reset_evidence
    if reset.get("mode") != "common_neutral_reset_then_goal_assignment" or reset.get("assignment_invariance_checked") is not True:
        raise ValueError("learned evaluation requires a verified common neutral reset")
    policy_calls = 0
    for frame in frames[:-1]:
        packet = frame.actor
        if intervention == "current_only":
            policy.clear_memory()
        policy.observe(packet["rgb"], packet["proprio"], packet["previous_action"], step_id=packet["step_id"])
        policy_calls += 1
    packet = frames[-1].actor
    previous = np.array(packet["previous_action"], dtype=np.float32, copy=True)
    rgb, proprio, tick = packet["rgb"], packet["proprio"], packet["step_id"]
    if intervention == "reset_at_decision":
        policy.clear_memory()
    records = []
    reveal_window = contract.cue_windows[-1][1] - contract.cue_windows[-1][0]
    for free_index in range(free_horizon):
        if intervention == "current_only":
            policy.clear_memory()
        if intervention == "visible_latest_cue" or (intervention == "visible_cue_at_decision" and free_index < reveal_window):
            # This is an explicit evaluator-authorized visual intervention.
            # Required-target numbers are never passed to the policy object.
            rgb = compose_cue_panel(rgb[:, contract.cue_roi[1]:], cues[required],
                                    panel_height=contract.cue_roi[1])
        command = policy.observe(rgb, proprio, previous, step_id=tick)
        policy_calls += 1
        output = adapter.step(command)
        scored = scorer.score(np.asarray(output.evaluator["state"], dtype=np.float64),
                              control_tick=output.actor.step_id)
        reconcile_first_choice_ending(output, scored)
        records.append({"native_transition": output.trace, "native_evaluator": output.evaluator,
                        "task_evaluator": scored})
        if scorer.ended:
            adapter.ended = True
            break
        previous = np.array(output.trace["applied_command"], dtype=np.float32)
        rgb = compose_cue_panel(output.actor.rgb, None, panel_height=contract.cue_roi[1])
        proprio, tick = output.actor.proprio, output.actor.step_id
    return {"episode_id": descriptor["episode_id"], "descriptor_sha256": descriptor["record_sha256"],
            "family_id": descriptor["family_id"], "pair_id": descriptor["pair_id"],
            "split": descriptor["split"], "treatment": descriptor["treatment"],
            "side": descriptor["side"], "intervention": intervention,
            "policy_observations": policy_calls, "free_actions": len(records),
            "scripted_prefix_actions": len(prefix), "reset_evidence": reset,
            "final": records[-1]["task_evaluator"], "records": records,
            "memory_clears": getattr(policy, "memory_clears", None),
            "clipped_commands_including_discarded_prefix": getattr(policy, "clipped_commands", None)}
