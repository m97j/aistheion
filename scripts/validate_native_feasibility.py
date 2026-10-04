"""Execute a registered finite native shooting bank and full-reset replay."""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))
from validate_task_admission import read, sha, save
from validate_task_information import Budget
from aistheion.diagnostics.native_feasibility import (
    validate_contract, program_bank, waypoints, tracking_command, endpoint, select_candidate)
from aistheion.environments.pusht import make_pusht, array_hash
from aistheion.environments.task_information import goal_block_image
from aistheion.control.cost_diagnostics import AgentBlockContacts


def run(reg, out, budget):
    c = validate_contract(read(ROOT/reg["config"]), read(ROOT/reg["parent_config"]))
    parent = read(ROOT/reg["parent_result"])
    bank = program_bank()
    env = make_pusht(horizon=24, resolution=96, action_mode="reject")
    arrays, records, selected, signatures = {}, [], [], {}

    def rollout(case, program, replay=None):
        budget.check()
        suffix = program["id"] if replay is None else "selected_replay"
        key = case["case_id"]+"_"+suffix
        actor, goal = env.reset(
            seed=case["seed"], episode_id=key,
            options={"state": np.array(case["state"]), "goal_state": np.array(case["goal_state"])})
        current = np.array(env.env._get_obs())
        numeric_goal = np.array(env.env.goal_state, copy=True)
        np.testing.assert_array_equal(numeric_goal, case["goal_state"])
        signature = dict(state=current.tolist(), rgb=array_hash(actor.rgb),
                         raw_goal=array_hash(goal.rgb), goal=array_hash(goal_block_image(goal.rgb)))
        if signature != parent["reset_signatures"][case["case_id"]]:
            raise ValueError("parent reset/goal mismatch")
        signatures[case["case_id"]] = signature
        targets = waypoints(current, numeric_goal, program, access=c["access"])
        counter = AgentBlockContacts(env.env)
        states, props, commands, desired, trace = [current.copy()], [actor.proprio.copy()], [], [], []
        images = [actor.rgb.copy()] if replay is not None else None
        hashes = [array_hash(actor.rgb)]
        while not env.ended:
            tick = actor.step_id
            if replay is None:
                command, target = tracking_command(program, targets, actor.proprio, tick)
            else:
                # Replay the complete recorded prefix. No controller call or replanning.
                command = np.array(replay[tick], dtype=np.float32, copy=True)
                target = actor.proprio[:2] + command*100
            if not np.isfinite(command).all() or np.max(abs(command)) > .400001:
                raise ValueError("action bound violation")
            step = budget.step(env, command)
            np.testing.assert_array_equal(command, step.trace["applied_command"])
            np.testing.assert_allclose(step.trace["PD_target_canvas_xy"],
                                       actor.proprio[:2]+command*100, atol=1e-9)
            if step.trace["control_tick"] != tick or not np.isclose(
                    step.trace["time_after"]-step.trace["time_before"], .1):
                raise ValueError("action/observation timing mismatch")
            trace.append(dict(tick=tick, applied_target=step.trace["PD_target_canvas_xy"],
                              terminated=step.trace["terminated"], truncated=step.trace["truncated"],
                              ending_reason=step.trace["ending_reason"], contacts=counter.count))
            commands.append(command.copy()); desired.append(np.array(target, copy=True))
            actor = step.actor
            current = np.array(step.evaluator["state"], copy=True)
            states.append(current.copy()); props.append(actor.proprio.copy())
            hashes.append(array_hash(actor.rgb))
            if images is not None: images.append(actor.rgb.copy())
        if len(commands) != 24:
            raise ValueError("early ending; no resampling")
        values = dict(states=np.asarray(states), proprio=np.asarray(props),
                      command=np.asarray(commands), desired=np.asarray(desired))
        for name, value in values.items(): arrays[key+"_"+name] = value
        if images is not None:
            arrays[key+"_rgb"] = np.asarray(images)
            arrays[key+"_goal_rgb"] = goal.rgb.copy()
        record = dict(case_id=case["case_id"], family_id=case["family_id"],
                      program=program["id"], role="proposal" if replay is None else "selected_replay",
                      array_prefix=key, rgb_hashes=hashes, trace=trace,
                      waypoints={k: v.tolist() if isinstance(v, np.ndarray) else v for k,v in targets.items()},
                      **endpoint(current, numeric_goal))
        records.append(record)
        # Preserve each completed attempt before further native execution.
        save(out/(key+".json"), record)
        np.savez_compressed(out/(key+".npz"), **values)
        return record, values

    try:
        for case in reg["cases"]:
            candidates, candidate_values = [], []
            for program in bank:
                record, values = rollout(case, program)
                candidates.append(record); candidate_values.append(values)
            index = select_candidate(candidates)
            original = candidates[index]; values = candidate_values[index]
            repeated, replay_values = rollout(case, bank[index], values["command"])
            for name in ("states", "proprio", "command"):
                np.testing.assert_array_equal(values[name], replay_values[name])
            for name in ("rgb_hashes", "trace", "success", "distance", "angle_error"):
                if original[name] != repeated[name]:
                    raise ValueError("full-prefix replay diverged: "+name)
            item = dict(case_id=case["case_id"], bank_index=index, program=bank[index]["id"],
                        successful_candidates=sum(r["success"] for r in candidates),
                        replay_exact=True, **{k: repeated[k] for k in ("success","distance","angle_error")})
            selected.append(item)
            print(json.dumps(item), flush=True)
        summary = dict(witnessed_cases=sum(r["success"] for r in selected),
                       hold_successes=sum(r["success"] for r in records
                                          if r["role"]=="proposal" and r["program"]=="hold"),
                       total_cases=len(reg["cases"]),
                       mean_distance=float(np.mean([r["distance"] for r in selected])),
                       mean_angle_degrees=float(np.rad2deg(np.mean([r["angle_error"] for r in selected]))),
                       native_transitions=sum(len(r["trace"]) for r in records))
        result = dict(schema="aistheion.native-feasibility-result.v1", unit="T71",
                      registration_sha256=reg["_hash"], backend=env.contract, source=env.source_evidence,
                      records=records, selected=selected, summary=summary, reset_signatures=signatures,
                      scientific_admission=False, deployable_baseline=False, training_updates=0,
                      study_family_payloads_opened=0, information_access=c["access"])
        np.savez_compressed(out/"arrays.npz", **arrays)
        save(out/"result.json", result)
        print(json.dumps(summary), flush=True)
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--ledger", type=Path, required=True)
    args = ap.parse_args()
    reg = read(args.registration)
    if reg["unit"] != "T71" or reg["registered_unix"] >= time.time():
        raise ValueError("prior T71 registration required")
    for path, digest in reg["pins"].items():
        if sha(ROOT/path) != digest: raise ValueError("pinned source/evidence changed: "+path)
    parent_registration = read(ROOT/reg["parent_registration"])
    if reg["cases"] != parent_registration["cases"] or len(reg["cases"]) != 8:
        raise ValueError("fixed cases changed")
    reg["_hash"] = sha(args.registration)
    args.output.mkdir(parents=True, exist_ok=False)
    budget = Budget(args.ledger, reg["_hash"], read(ROOT/reg["config"])["budget"])
    budget.data["runs"].append(dict(output=args.output.name, status="started")); budget.flush()
    try:
        run(reg, args.output, budget); budget.check()
        budget.data["runs"][-1]["status"] = "complete"
    except Exception as exc:
        budget.data["runs"][-1]["status"] = "failed"
        save(args.output/"failure.json", dict(type=type(exc).__name__, message=str(exc)))
        raise
    finally: budget.flush()


if __name__ == "__main__":
    main()
