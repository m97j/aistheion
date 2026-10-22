"""Developer-only manipulation witnesses for the native first-choice task.

These waypoint controllers construct and replay physical reachability witnesses.
They are not trained policies or evidence of general manipulation competence.
Goal construction and all simulator-state probes are evaluator-only operations.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json

import numpy as np

from .po_audit import POAuditContract, audit_pair, make_pair_plan
from .po_pusht import (FirstChoiceEvaluator, collect_prefix, cue_assets, native_region_contains,
                       reconcile_first_choice_ending)
from .pusht import array_hash

FAMILY_RECIPE = "swm-pusht-translated-vertical-push-witness-v1"
NEUTRAL_GOAL = np.array([80., 80., 256., 256., 0., 0., 0.])


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def hidden_physics_probe(adapter):
    """Audit selected hidden body dynamics; this is not a full simulator snapshot."""
    result = {}
    for name in ("agent", "block"):
        body = getattr(adapter.env, name)
        values = [*body.position, body.angle, *body.velocity, body.angular_velocity,
                  *body.force, body.torque, *body.center_of_gravity]
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite hidden body dynamics")
        inertia = []
        for value in (body.mass, body.moment):
            if np.isfinite(value) and value > 0:
                inertia.append(float(value))
            elif value == float("inf") and body.body_type in (body.KINEMATIC, body.STATIC):
                inertia.append("positive_infinity")
            else:
                raise ValueError("invalid body inertia for the registered body type")
        result[name] = {"dynamic_values": values.tolist(), "body_type": int(body.body_type),
                        "mass_moment": inertia}
    result["scope"] = "body_position_angle_velocity_force_torque_cog_mass_moment; contact_cache_not_serialized"
    return result


def waypoint_command(proprio, waypoint, *, action_limit=.5):
    """Use only agent proprioception and an evaluator-selected waypoint."""
    proprio, waypoint = np.asarray(proprio), np.asarray(waypoint)
    if proprio.shape != (4,) or waypoint.shape != (2,) or not np.isfinite(proprio).all() or not np.isfinite(waypoint).all():
        raise ValueError("finite proprioception and a two-coordinate waypoint are required")
    if not 0 < action_limit <= 1:
        raise ValueError("action limit must lie in (0,1]")
    return np.clip((waypoint - proprio[:2]) / 100, -action_limit, action_limit).astype(np.float32)


ENVELOPES = {
    # The four inspected developer centers of the first collection lie inside this box.
    "inspected": ((230., 280.), (180., 215.)),
    # Every route waypoint (x - 140 .. x + 145, y - 60 .. y + 175) stays inside the
    # 20-unit canvas margin; physical reachability is still established per family
    # by construction and validation, never by this box.
    "extended": ((165., 345.), (85., 315.)),
}


def candidate_recipe(*, block_x=256., block_y=200., ticks_per_waypoint=24, envelope="inspected", advance_tolerance=None,
                     execution_noise=None):
    """A small translated upright-T family, explicitly not final task coverage.

    ``advance_tolerance`` (native units) makes the route advance to its next waypoint as soon as the agent is within
    that distance of the current one (the dwell of ``ticks_per_waypoint`` becomes a cap): a dense route without the
    idle tail that the fixed dwell leaves at every waypoint (task amendment A4). None keeps the fixed-dwell routes.

    ``execution_noise`` (a standard deviation in command units) makes the teacher execute its waypoint command plus
    Gaussian noise per tick (clipped to the action limit) while the clean waypoint command stays the recorded label
    (task amendment A5, the DART form): the corpus then covers the states a slightly-off policy reaches, with the
    teacher's correction from each of them. None keeps the exact execution.

    ``envelope`` names the registered candidate box; the inspected box keeps the
    original recipe identity, the extended box adds its name to the recipe so that
    witnesses constructed under it cannot be mistaken for inspected-box witnesses.
    """
    if envelope not in ENVELOPES:
        raise ValueError("unknown candidate envelope")
    (x_low, x_high), (y_low, y_high) = ENVELOPES[envelope]
    if not x_low <= block_x <= x_high or not y_low <= block_y <= y_high:
        raise ValueError("developer candidate lies outside the registered route envelope")
    if type(ticks_per_waypoint) is not int or not 16 <= ticks_per_waypoint <= 40:
        raise ValueError("waypoint duration must be an integer in 16..40")
    if advance_tolerance is not None and (type(advance_tolerance) is not float or not 0 < advance_tolerance <= 50):
        raise ValueError("advance tolerance must be a float in (0, 50] native units")
    if execution_noise is not None and (type(execution_noise) is not float or not 0 < execution_noise <= .5):
        raise ValueError("execution noise must be a float standard deviation in (0, 0.5] command units")
    x, y = float(block_x), float(block_y)
    initial = np.array([x, y + 170, x, y, 0., 0., 0.])
    park = [x - 140, y + 170]
    routes = [
        [[x, y + 65], [x, y + 175], park],
        [[x + 145, y + 170], [x + 145, y - 60], [x, y - 60],
         [x, y + 75], [x, y - 60], [x - 140, y - 60], park],
    ]
    recipe = {"recipe_id": FAMILY_RECIPE, "initial_state": initial.tolist(),
              "routes": routes, "ticks_per_waypoint": ticks_per_waypoint,
              "action_limit": .5, "minimum_block_displacement": 40.,
              "coverage": "translated_upright_T_vertical_pushes_only", "trained_policy": False}
    if envelope != "inspected":
        recipe["envelope"] = envelope
    if advance_tolerance is not None:
        recipe["advance_tolerance"] = float(advance_tolerance)
        recipe["waypoint_advance"] = "on_arrival_within_tolerance_with_the_block_at_rest_or_at_the_dwell_cap; the last waypoint keeps the full dwell"
    if execution_noise is not None:
        recipe["execution_noise"] = float(execution_noise)
        recipe["execution_noise_form"] = "gaussian_per_tick_added_to_the_executed_command_then_clipped_to_the_action_limit; the clean waypoint command is the recorded label"
    return recipe


def _source_transition(output, adapter):
    return {"native_transition": output.trace, "native_evaluator": output.evaluator,
            "hidden_physics": hidden_physics_probe(adapter)}


def _block_at_rest(adapter, *, speed=1e-3, angular_speed=1e-3):
    """A dense route leaves a waypoint only once the block has stopped (construction-side hidden physics; the recorded
    commands are what the demonstrations carry)."""
    block = getattr(adapter.env, "block", None)
    if block is None:
        return True
    return float(np.hypot(*block.velocity)) < speed and abs(float(block.angular_velocity)) < angular_speed


def discover_targets(adapter, recipe, *, seed, identity_prefix, progress=None):
    """Measure candidate endpoint poses before registering any paired task score."""
    initial = np.asarray(recipe["initial_state"], dtype=np.float64)
    # This neutral goal keeps the original evaluator active during construction.
    # Its position is remote from both routes and contact-free; any early ending
    # fails construction rather than silently restarting the episode.
    neutral = NEUTRAL_GOAL.copy()
    targets, routes, records = [], [], []
    result = {"recipe": recipe, "seed": seed, "targets": targets, "commands": routes,
              "discovery": records, "construction_only": True, "trained_policy": False}
    noise = recipe.get("execution_noise")
    if noise is not None:
        result["labels"] = []
    if progress is not None:
        progress.update(result)
    for route_index, waypoints in enumerate(recipe["routes"]):
        actor, _ = adapter.reset(seed=seed, episode_id=f"{identity_prefix}-discovery-{route_index}",
                                options={"state": initial, "goal_state": neutral})
        if not np.array_equal(adapter.env._get_obs(), initial):
            raise ValueError("candidate initial state changed during native reset")
        commands, route_records = [], []
        routes.append(commands)
        labels = None
        if noise is not None:
            # One registered stream per family seed and route: the executed command and its clean label are both recorded.
            labels = []
            result["labels"].append(labels)
            stream = np.random.default_rng([int(seed), route_index, 0xA5])
        route_record = {"route_index": route_index, "records": route_records, "status": "running"}
        records.append(route_record)
        tolerance = recipe.get("advance_tolerance")
        waypoint_ticks = []
        for position, waypoint in enumerate(waypoints):
            # The last waypoint keeps the full dwell so the discovered target pose is a settled state (the
            # recorded demonstrations end at the success tick, before that dwell).
            advance = tolerance if position < len(waypoints) - 1 else None
            spent = 0
            for _ in range(recipe["ticks_per_waypoint"]):
                command = waypoint_command(actor.proprio, waypoint, action_limit=recipe["action_limit"])
                if labels is not None:
                    labels.append(command.tolist())
                    command = np.clip(command + stream.normal(0., noise, size=2), -recipe["action_limit"], recipe["action_limit"]).astype(np.float32)
                output = adapter.step(command)
                commands.append(command.tolist())
                route_records.append(_source_transition(output, adapter))
                actor = output.actor
                spent += 1
                if output.trace["terminated"] or output.trace["truncated"]:
                    raise ValueError("discovery ended before the complete registered waypoint route")
                if advance is not None and float(np.linalg.norm(np.asarray(actor.proprio[:2]) - np.asarray(waypoint))) <= advance and _block_at_rest(adapter):
                    break
            waypoint_ticks.append(spent)
        target = np.asarray(adapter.env._get_obs(), dtype=np.float64).copy()
        displacement = float(np.linalg.norm(target[2:4] - initial[2:4]))
        if displacement < recipe["minimum_block_displacement"]:
            raise ValueError("candidate moved the agent without sufficient block displacement")
        # Native success ignores agent velocity; the cue represents a stationary
        # target configuration. Record this transformation and verify its exact
        # native reset/render correspondence before using the target.
        target[5:] = 0
        targets.append(target.tolist())
        route_record.update({"status": "passed", "block_displacement": displacement, "waypoint_ticks": waypoint_ticks,
                             "final_observed_state": adapter.env._get_obs().tolist(),
                             "registered_target": target.tolist(),
                             "target_transformation": "agent_velocity_set_to_zero; position_and_angle_unchanged",
                             "commands_sha256": canonical_hash(commands)})
        if labels is not None:
            route_record["labels_sha256"] = canonical_hash(labels)
    result["target_sha256"] = canonical_hash(targets)
    if progress is not None:
        progress.update(result)
    return result


def _audit_same_free_trajectory(left, right):
    """Paired required-goal assignments must not change a fixed route's physics."""
    if len(left) != len(right):
        raise ValueError("paired first-choice routes ended at different ticks")
    for lhs, rhs in zip(left, right):
        for key in ("state",):
            if lhs["native_evaluator"][key] != rhs["native_evaluator"][key]:
                raise ValueError("goal-dependent physical trajectory")
        for key in ("command", "applied_command", "proprio_before", "proprio_after",
                    "rgb_before_sha256", "rgb_after_sha256", "time_before", "time_after"):
            if lhs["native_transition"][key] != rhs["native_transition"][key]:
                raise ValueError(f"paired free trajectory differs: {key}")
        if lhs["hidden_physics"] != rhs["hidden_physics"]:
            raise ValueError("goal-dependent hidden body dynamics")
    endings = [side[-1]["task_evaluator"] for side in (left, right)]
    if sum(x["success"] for x in endings) != 1 or sum(x["failure"] for x in endings) != 1:
        raise ValueError("fixed cue-blind route must yield one correct and one wrong first choice")
    if endings[0]["entered_target"] != endings[1]["entered_target"]:
        raise ValueError("identical physical routes chose different target regions")
    return {"same_observed_trajectory": True, "same_probed_hidden_dynamics": True,
            "paired_successes": 1, "paired_trials": 2,
            "scope": "fixed_scripted_route_only; not_a_trained_reactive_policy_bound"}


def validate_constructed_family(family, *, expected_recipe, expected_seed):
    """Reject incomplete or inconsistent construction artifacts before replay."""
    if family.get("recipe") != expected_recipe or family.get("seed") != expected_seed:
        raise ValueError("construction recipe or family seed mismatch")
    targets = np.asarray(family.get("targets"))
    if targets.shape != (2, 7) or not np.isfinite(targets).all() or np.any(targets[:, 5:] != 0):
        raise ValueError("exactly two finite stationary targets are required")
    if family.get("target_sha256") != canonical_hash(family["targets"]):
        raise ValueError("constructed target identity changed")
    routes, discoveries = family.get("commands", []), family.get("discovery", [])
    if len(routes) != 2 or len(discoveries) != 2:
        raise ValueError("exactly two complete physical routes are required")
    noisy = expected_recipe.get("execution_noise") is not None
    label_routes = family.get("labels")
    if noisy and (not isinstance(label_routes, list) or len(label_routes) != 2):
        raise ValueError("execution-noise construction requires one clean label route per physical route")
    if not noisy and label_routes is not None:
        raise ValueError("labels are only recorded under an execution-noise recipe")
    for index, (commands, discovery) in enumerate(zip(routes, discoveries)):
        waypoints = len(expected_recipe["routes"][index])
        if expected_recipe.get("advance_tolerance") is None:
            expected_length = waypoints * expected_recipe["ticks_per_waypoint"]
        else:
            ticks = discovery.get("waypoint_ticks")
            if (not isinstance(ticks, list) or len(ticks) != waypoints
                    or any(type(t) is not int or not 1 <= t <= expected_recipe["ticks_per_waypoint"] for t in ticks)
                    or ticks[-1] != expected_recipe["ticks_per_waypoint"]):
                raise ValueError("dense route requires one recorded tick count per waypoint within the dwell cap, the last at the cap")
            expected_length = sum(ticks)
        array = np.asarray(commands)
        if array.shape != (expected_length, 2) or not np.isfinite(array).all() or np.any(abs(array) > 1):
            raise ValueError("constructed commands violate the registered route")
        if discovery.get("status") != "passed" or discovery.get("route_index") != index:
            raise ValueError("construction route is incomplete")
        if discovery.get("commands_sha256") != canonical_hash(commands):
            raise ValueError("constructed command hash changed")
        if noisy:
            label_array = np.asarray(label_routes[index])
            if label_array.shape != array.shape or not np.isfinite(label_array).all() or np.any(abs(label_array) > expected_recipe["action_limit"]):
                raise ValueError("clean labels must match the executed route in length and respect the action limit")
            if discovery.get("labels_sha256") != canonical_hash(label_routes[index]):
                raise ValueError("constructed label hash changed")
        rows = discovery.get("records", [])
        if len(rows) != expected_length:
            raise ValueError("construction transition record is incomplete")
        for command, row in zip(commands, rows):
            if row["native_transition"]["applied_command"] != command:
                raise ValueError("construction applied commands differ from replay commands")
        final = discovery["final_observed_state"]
        if final != rows[-1]["native_evaluator"]["state"] or final[:5] != targets[index, :5].tolist():
            raise ValueError("constructed target differs from the recorded physical endpoint")
        displacement = float(np.linalg.norm(targets[index, 2:4] - np.asarray(expected_recipe["initial_state"])[2:4]))
        if displacement < expected_recipe["minimum_block_displacement"] or not np.isclose(displacement, discovery["block_displacement"], rtol=0, atol=1e-9):
            raise ValueError("constructed block displacement is insufficient or inconsistent")
    return family


# Registered cue conditions: the retained cue, the conflict (an authoritative changed cue after a gap) and the learned
# reveal control (the authoritative cue shown at the decision observation; no hidden gap).
CONDITION_WINDOWS = {"retained": ((0, 2),), "conflict": ((0, 2), (4, 6)), "reveal": ((0, 2), (18, 19))}


def condition_contract(condition, *, decision_tick=18):
    windows = CONDITION_WINDOWS[condition]
    if condition == "reveal":
        windows = ((0, 2), (decision_tick, decision_tick + 1))
    return POAuditContract(cue_windows=windows, cue_roi=(0, 64, 0, 64), decision_tick=decision_tick,
                           history_observations=decision_tick + 1, reveal_at_decision=condition == "reveal")


def validate_family(adapter, family, *, pair_index, family_root, cue_root,
                    condition="retained", decision_tick=18, identity_prefix="validate", progress=None,
                    cue_code="target_render"):
    """Run both routes under both cues, with exact paired physics and ending checks."""
    if condition not in CONDITION_WINDOWS:
        raise ValueError("unsupported cue condition")
    contract = condition_contract(condition, decision_tick=decision_tick)
    plan = make_pair_plan(pair_index=pair_index, family_root=family_root,
                          cue_root=cue_root, contract=contract)
    targets = np.asarray(family["targets"], dtype=np.float64)
    trials, route_audits = [], []
    result = {"condition": condition, "contract": asdict(contract), "plan": asdict(plan),
              "trials": trials, "route_audits": route_audits,
              "native_correct_and_wrong_endings_validated": False,
              "physical_script_reachability_validated": False, "memory_requirement_validated": False,
              "trained_policy": False, "family_target_sha256": family["target_sha256"]}
    if progress is not None:
        progress.update(result)
    cues, cue_evidence = cue_assets(adapter, targets, seed=plan.family_seed,
                                    identity_prefix=f"{identity_prefix}-assets", cue_code=cue_code)
    result["cue_evidence"] = cue_evidence
    if progress is not None:
        progress["cue_evidence"] = cue_evidence
    initial = np.asarray(family["recipe"]["initial_state"], dtype=np.float64)
    for route_index, commands in enumerate(family["commands"]):
        prefixes, prefix_dynamics, sides = [], [], []
        for side in (0, 1):
            trial = {"route_index": route_index, "side": side,
                     "required_target": plan.cue_values[side][-1], "status": "running",
                     "prefix_records": [], "free_records": [], "trained_policy": False}
            trials.append(trial)
            frames, prefix_records = collect_prefix(adapter, initial_state=initial,
                targets=targets, cues=cues, contract=contract, plan=plan, side=side,
                episode_id=f"{identity_prefix}-route{route_index}-side{side}",
                commands=np.zeros((decision_tick, 2), dtype=np.float32),
                neutral_goal_state=NEUTRAL_GOAL)
            prefixes.append(frames)
            prefix_dynamics.append(hidden_physics_probe(adapter))
            trial.update(prefix_records=prefix_records, reset_evidence=adapter.po_reset_evidence)
            scorer = FirstChoiceEvaluator(targets, required_target=plan.cue_values[side][-1],
                                          decision_tick=decision_tick, free_horizon=len(commands))
            records = trial["free_records"]
            for command in commands:
                output = adapter.step(command)
                row = _source_transition(output, adapter)
                records.append(row)
                scored = scorer.score(output.evaluator["state"], control_tick=output.actor.step_id)
                row["task_evaluator"] = scored
                reconcile_first_choice_ending(output, scored)
                if scorer.ended:
                    adapter.ended = True
                    break
            ending = records[-1]["task_evaluator"]
            if ending["entered_target"] != route_index or not ending["terminated"]:
                raise ValueError("registered route failed to reach its intended target first")
            if np.linalg.norm(np.asarray(records[-1]["native_evaluator"]["state"])[2:4] - initial[2:4]) < family["recipe"]["minimum_block_displacement"]:
                raise ValueError("choice endpoint did not require substantial block movement")
            try:
                adapter.step(np.zeros(2))
            except RuntimeError:
                pass
            else:
                raise ValueError("adapter accepted another action after first-choice ending")
            sides.append(records)
            trial.update(status="passed", post_ending_action_rejected=True)
        pair_audit = audit_pair(*prefixes, contract=contract, plan=plan, evaluator_targets=targets)
        if prefix_dynamics[0] != prefix_dynamics[1]:
            raise ValueError("hidden dynamics differ at the free-control boundary")
        free_audit = _audit_same_free_trajectory(*sides)
        route_audits.append({"route_index": route_index, "prefix_audit": pair_audit,
                             "decision_hidden_physics": prefix_dynamics[0], "free_audit": free_audit})
    result.update(native_correct_and_wrong_endings_validated=True,
                  physical_script_reachability_validated=True)
    if progress is not None:
        progress.update(result)
    return result
