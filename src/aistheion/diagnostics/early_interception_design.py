"""Compile planned interception cases without importing or running a simulator.

This is a design checker, not a native task adapter, controller, or admission
test. Free-flight arithmetic assumes no contact and is not physics evidence.
"""
from __future__ import annotations

import math


class DesignError(ValueError):
    """An inconsistent or unsupported prospective contract."""


def _require(ok, message):
    if not ok:
        raise DesignError(message)


def _finite(value):
    if isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, list):
        for item in value:
            _finite(item)
    elif isinstance(value, float):
        _require(math.isfinite(value), "nonfinite number in design")


def _rotate(theta, xy):
    c, s = math.cos(theta), math.sin(theta)
    return [c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]]


def _add(a, b):
    return [a[0] + b[0], a[1] + b[1]]


def compile_design(contract, plan):
    """Validate v1 invariants and return planned evaluator-only case records."""
    _finite(contract)
    _finite(plan)
    _require(contract["contract_id"] == "pusht-early-interception-v1", "unsupported contract")
    _require(contract["status"] == "DESIGN_ONLY_NOT_NATIVE_IMPLEMENTED", "design status required")
    _require(contract["scientific_admission"] is False, "design cannot admit a study")
    _require(contract["main_protocol_changed"] is False, "main protocol remains unfrozen")
    _require(all(type(v) in (int, float) and v == 0
                 for v in contract["t85_budget"].values()), "T85 must have zero native budget")
    t, ini, event = contract["timing"], contract["initialization"], contract["event"]
    _require(t == dict(control_dt=.1, physics_dt=.01, substeps=10, horizon=20,
                      fork_tick=2, shared_zero_action_ticks=[0, 2],
                      blackout_observation_ticks=[3, 10], reveal_tick=10),
             "timing differs from the declared v1 profile")
    _require(contract["actions"]["bounds"] == [-.4, .4]
             and contract["actions"]["clip"] is False
             and contract["actions"]["dtype"] == "float32", "action contract")
    _require(ini["signs"] == [-1, 1], "complete balanced pair required")
    _require(ini["block_speed"] == 40 and ini["damping"] == 1
             and ini["shape_friction"] == 0 and ini["shape_elasticity"] == 0
             and ini["block_angular_velocity"] == 0, "registered physical condition")
    _require(ini["agent_local"] == [0, 145] and ini["block_cog_local"] == [0, 45]
             and ini["origin"] == [256, 220], "registered spatial profile")
    _require(ini["full_reset"] is True and ini["snapshot_restore"] is False,
             "fresh native reset required")
    _require(event["starts_at_tick"] == 2 and event["longitudinal_half_width"] == 30,
             "registered boundary profile")
    _require(contract["success"] == dict(
        survive_to_tick=20, terminal_linear_speed_max=5.0,
        terminal_abs_angular_speed_max=.1, max_abs_lateral_displacement=40.0,
        max_abs_wrapped_angle_error=math.pi / 6, inclusive_terminal_limits=True,
        rule=contract["success"]["rule"]), "registered success limits")
    _require(contract["evidence"]["old_loader_support"] is False,
             "old archive loader does not support the new task")
    allowed = set(contract["observation"]["learning_actor_allowlist"])
    _require(allowed == {"masked_rgb", "proprio_xy_vxy", "previous_applied_action",
                         "goal_rgb", "step_id", "timestamp"},
             "actor access exceeds the designed boundary")

    families = contract["families"]
    _require(len(families) == 8, "eight reserved design families required")
    for field in ("id", "seed", "theta"):
        _require(len({f[field] for f in families}) == len(families),
                 "family overlap in " + field)
    splits = ("development", "train_reserved", "validation_reserved", "confirmatory_reserved")
    _require(all(sum(f["split"] == s for f in families) == 2 for s in splits),
             "two whole families per split required")
    _require(all(f["id"].startswith("ei1-") and type(f["seed"]) is int
                 and 0 <= f["seed"] < 2**32 and 0 <= f["theta"] < math.pi / 2
                 for f in families), "invalid family identity/seed/angle")
    # Pair membership is generated, never accepted from caller-selected successes.
    vertices = [(-60, 0), (60, 0), (60, 30), (15, 30),
                (15, 120), (-15, 120), (-15, 30), (-60, 30)]
    cases = []
    fork_time = t["fork_tick"] * t["control_dt"]
    for family in families:
        theta = family["theta"]
        e = _rotate(theta, [1, 0])
        p = ini["origin"]
        agent = _add(p, _rotate(theta, ini["agent_local"]))
        center = _add(p, _rotate(theta, ini["block_cog_local"]))
        _require(all(7 + 15 < v < 504 - 15 for v in agent), "agent crosses wall clearance")
        for sign in ini["signs"]:
            origin = [p[i] - sign * ini["block_speed"] * fork_time * e[i] for i in range(2)]
            world_vertices = [_add(origin, _rotate(theta, v)) for v in vertices]
            _require(all(7 < x < 504 for v in world_vertices for x in v),
                     "initial T shape crosses wall clearance")
            velocity = [sign * ini["block_speed"] * x for x in e]
            predicted_fork = [origin[i] + fork_time * velocity[i] for i in range(2)]
            _require(max(abs(predicted_fork[i] - p[i]) for i in range(2)) < 1e-10,
                     "analytic fork mismatch")
            cases.append(dict(case_id=family["id"] + ("/minus" if sign < 0 else "/plus"),
                family_id=family["id"], split=family["split"], seed=family["seed"], sign=sign,
                state7=[*agent, *origin, theta, 0.0, 0.0],
                native_goal_state7=[20.0, 20.0, *p, theta, 0.0, 0.0],
                velocity=velocity, goal_center=center, boundary_axis=e,
                analytic_fork_block_origin=predicted_fork,
                status="PLANNED_EVALUATOR_METADATA_NOT_A_NATIVE_OBSERVATION"))
    exit_time = fork_time + event["longitudinal_half_width"] / ini["block_speed"]
    _require(fork_time < exit_time < t["reveal_tick"] * t["control_dt"],
             "no designed pre-reveal opportunity")
    _require(plan["unit"] == "T86" and plan["status"] == "PROSPECTIVE_NOT_EXECUTED",
             "prospective plan required")
    search = plan["search"]
    _require((search["population"], search["generations"], search["elites"]) == (32, 3, 8),
             "fixed finite search budget required")
    _require(search["segments"] == [[2, 4], [4, 6], [6, 10], [10, 15], [15, 20]],
             "action segments must partition the post-fork horizon")
    _require(search["no_restarts"] is True and search["no_budget_extension"] is True,
             "no search expansion")
    stages = {s["name"]: s["native_resets_max"] for s in plan["stages"]}
    expected_stages = dict(implementation_and_static_tests=0, native_conformance=32,
        hold_and_delayed_prefix=8, privileged_per_case_search=4 * 32 * 3,
        joint_common_search=2 * 2 * 32 * 3, winner_and_donor_replay=32)
    _require(stages == expected_stages and len(stages) == len(plan["stages"]), "stage budget mismatch")
    limit = plan["limits"]
    resets = sum(stages.values())
    actions = resets * t["horizon"]
    steps = actions * t["substeps"] + resets * ini["reset_settling_steps_expected"]
    _require(ini["reset_settling_steps_expected"] == 2, "upstream reset accounting changed")
    _require((limit["native_resets"], limit["control_actions"], limit["space_steps"])
             == (resets, actions, steps), "hard budget does not include settling")
    _require(limit["wall_seconds_native"] == 2700
             and all(limit[k] == 0 for k in ("gpu_hours", "training_updates", "reserved_family_resets")),
             "native phase time/resource/split cap")
    return dict(status="STATIC_DESIGN_CHECK_PASS", native_execution=False,
        scientific_admission=False, family_count=len(families), planned_case_count=len(cases),
        t86_allowed_case_ids=[c["case_id"] for c in cases if c["split"] == "development"],
        reserved_case_count=sum(c["split"] != "development" for c in cases),
        analytic_no_contact_exit_seconds=exit_time,
        reveal_seconds=t["reveal_tick"] * t["control_dt"],
        analytic_initial_circle_to_stem_gap=145 - 120 - 15,
        caveat="Algebra only: no verified fork RGB match, collision-free native prefix, competence, or memory benefit.",
        t86_maximum=dict(resets=resets, control_actions=actions, space_steps=steps),
        cases=cases)
