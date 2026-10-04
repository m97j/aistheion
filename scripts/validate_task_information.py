"""Execute the registered T68 engineering information audit, never training."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from validate_task_admission import read, sha, save, write_budget
from aistheion.environments.task_information import (
    validate_information_contract, information_cases, goal_block_image,
    observation_image, InformationPolicy, current_input_equal,
)
from aistheion.environments.pusht import make_pusht, array_hash
from aistheion.environments.task_admission import validate_lineage
from aistheion.diagnostics.paired_native import protected_identities, state_key


class Budget:
    def __init__(self, path, identity, contract):
        self.path, self.contract = path, contract
        self.data = read(path) if path.exists() else dict(identity=identity, attempts=0, seconds=0., runs=[])
        if self.data["identity"] != identity:
            raise ValueError("budget registration changed")
        if sum(x["status"] == "complete" for x in self.data["runs"]) >= contract["complete_runs"]:
            raise ValueError("full execution allowance already complete")
        self.prior = self.data["seconds"]
        self.start = time.monotonic()

    def flush(self):
        self.data["seconds"] = self.prior + time.monotonic() - self.start
        write_budget(self.path, self.data)

    def check(self):
        if self.prior + time.monotonic() - self.start >= self.contract["phase_seconds"]:
            raise RuntimeError("registered native phase time exhausted")

    def step(self, env, command):
        self.check()
        if self.data["attempts"] >= self.contract["native_attempts"]:
            raise RuntimeError("registered action allowance exhausted")
        self.data["attempts"] += 1
        self.flush()  # Charge before physics; file retries never re-execute an action.
        return env.step(command)


def run(reg, out, budget):
    c = validate_information_contract(read(ROOT / reg["config"]))
    cases = information_cases(c)
    if cases != reg["cases"]:
        raise ValueError("registered engineering cases changed")
    protected_states, protected_images, protected_seeds = set(), set(), set()
    for path in reg["protected_evidence"]:
        a, b, d = protected_identities(read(ROOT / path))
        protected_states |= a
        protected_images |= b
        protected_seeds |= d
    for signature in read(ROOT / reg["t67_primary"])["reset_signatures"].values():
        protected_images.update([signature["rgb"], signature["goal"]])
        protected_states.add(state_key(signature["state"]))
    env = make_pusht(horizon=c["horizon"], resolution=c["resolution"], action_mode="reject")
    arrays, records, signatures, lineages, nuisance, donor = {}, [], {}, [], [], {}
    summaries, packets = {}, {}

    def reset(case, suffix, goal_override=None):
        budget.check()
        goal_state = case["goal_state"] if goal_override is None else goal_override
        if case["seed"] in protected_seeds or any(state_key(x) in protected_states for x in (case["state"], goal_state)):
            raise ValueError("protected seed/pose reuse")
        actor, goal = env.reset(seed=case["seed"], episode_id=case["case_id"] + "-" + suffix,
                               options={"state": np.array(case["state"]), "goal_state": np.array(goal_state)})
        state = np.array(env.env._get_obs())
        if np.max(np.abs(state[:5]-np.array(case["state"])[:5])) > c["criteria"]["reset_tolerance"]:
            raise ValueError("excessive native reset drift")
        if state_key(state) in protected_states or any(array_hash(x) in protected_images for x in (actor.rgb, goal.rgb)):
            raise ValueError("protected actual reset identity")
        signature = dict(state=state.tolist(), rgb=array_hash(actor.rgb),
                         raw_goal=array_hash(goal.rgb), goal=array_hash(goal_block_image(goal.rgb)))
        if goal_override is None:
            if case["case_id"] in signatures and signature != signatures[case["case_id"]]:
                raise ValueError("reset replay mismatch")
            signatures[case["case_id"]] = signature
            lineages.append(dict(ancestor_family_id=case["family_id"], role="engineering",
                                 episode_id=actor.episode_id, reset_pose_key=str(state_key(state)),
                                 reset_rgb_sha256=array_hash(actor.rgb)))
        return actor, goal, state

    try:
        for case in cases:
            for mode in c["modes"]:
                actor, goal, state = reset(case, mode)
                goal_image = goal_block_image(goal.rgb)
                key = case["case_id"] + "_" + mode
                arrays[key+"_goal_rgb"] = goal_image.copy()
                arrays[key+"_raw_goal_rgb"] = goal.rgb.copy()
                policy = InformationPolicy(mode, c, donor[case["family_id"]] if mode == "goal_replay" else None)
                raw, props, states = [actor.rgb.copy()], [actor.proprio.copy()], [state.copy()]
                commands, seen_images, used_images, trace = [], [], [], []
                while not env.ended:
                    tick = actor.step_id
                    seen = observation_image(actor.rgb, tick, mode, c)
                    before = [array_hash(x) for x in (actor.rgb, seen, actor.proprio, goal_image)]
                    command, info = policy.command(seen, actor.proprio, goal_image, tick)
                    if before != [array_hash(x) for x in (actor.rgb, seen, actor.proprio, goal_image)]:
                        raise ValueError("policy mutated input")
                    if command.shape != (2,) or not np.isfinite(command).all() or np.max(np.abs(command)) > .400001:
                        raise ValueError("invalid policy command")
                    if tick == 1:
                        packets[key] = dict(scene_rgb=seen.copy(), goal_rgb=goal_image.copy(),
                                            proprio=actor.proprio.copy(),
                                            previous_applied_action=np.array(commands[-1]),
                                            elapsed_tick=tick)
                    step = budget.step(env, command)
                    if step.trace["control_tick"] != tick or not np.isclose(step.trace["time_after"]-step.trace["time_before"], .1):
                        raise ValueError("causal clock mismatch")
                    np.testing.assert_array_equal(command, step.trace["applied_command"])
                    np.testing.assert_allclose(step.trace["PD_target_canvas_xy"],
                                               actor.proprio[:2]+command*100, atol=1e-9)
                    trace.append(dict(tick=tick, status=info["status"],
                                      sensor_hash=array_hash(seen), controller_image_hash=array_hash(info["controller_image"]),
                                      previous_action=np.zeros(2).tolist() if tick==0 else commands[-1].tolist(),
                                      applied_target=step.trace["PD_target_canvas_xy"],
                                      applied_command=step.trace["applied_command"],
                                      terminated=step.trace["terminated"], truncated=step.trace["truncated"],
                                      ending_reason=step.trace["ending_reason"]))
                    seen_images.append(seen); used_images.append(info["controller_image"])
                    commands.append(command.copy())
                    actor = step.actor
                    raw.append(actor.rgb.copy()); props.append(actor.proprio.copy())
                    states.append(np.array(step.evaluator["state"]))
                if len(commands) != c["horizon"]:
                    raise ValueError("episode ended before fixed audit horizon; retain failure, do not resample")
                for name, value in dict(rgb=raw, proprio=props, states=states,
                                        command=commands, sensor_rgb=seen_images, controller_rgb=used_images).items():
                    arrays[key+"_"+name] = np.array(value)
                target = np.array(case["goal_state"])
                distance = float(np.linalg.norm(states[-1][2:4]-target[2:4]))
                angle = float(abs((states[-1][4]-target[4]+np.pi)%(2*np.pi)-np.pi))
                motion = float(np.sum(np.linalg.norm(np.diff(np.array(states)[1:5,2:4],axis=0),axis=1)))
                active = int(np.count_nonzero(np.linalg.norm(np.array(commands)[1:4],axis=1)>1e-8))
                success = distance < c["criteria"]["success_distance"] and angle < np.deg2rad(c["criteria"]["success_angle_degrees"])
                row = dict(case_id=case["case_id"], family_id=case["family_id"], variant=case["variant"],
                           mode=mode, steps=len(commands), distance=distance, angle_error=angle,
                           success=bool(success), active_commands_in_gap=active,
                           block_path_length_in_gap=motion, trace=trace)
                records.append(row)
                summaries.setdefault(mode, []).append(row)
                if mode == "live" and case["variant"] == 0:
                    donor[case["family_id"]] = np.array(commands, dtype=np.float32)
                print(json.dumps(dict(case=case["case_id"],mode=mode,success=bool(success),distance=distance)),flush=True)

            # Change only the nuisance agent in the goal render; same current
            # state and physical target. Never a policy or rollout treatment.
            changed = list(case["goal_state"]); changed[:2] = [480.,480.]
            actor, goal, state = reset(case, "nuisance", changed)
            base = signatures[case["case_id"]]
            raw_equal = array_hash(goal.rgb) == base["raw_goal"]
            sanitized_equal = array_hash(goal_block_image(goal.rgb)) == base["goal"]
            arrays[case["case_id"]+"_nuisance_raw_goal"] = goal.rgb.copy()
            arrays[case["case_id"]+"_nuisance_goal"] = goal_block_image(goal.rgb)
            nuisance.append(dict(case_id=case["case_id"], raw_goal_equal=raw_equal,
                                 sanitized_goal_equal=sanitized_equal,
                                 reset_state_equal=state.tolist()==base["state"],
                                 current_scene_equal=array_hash(actor.rgb)==base["rgb"]))
        plan = [dict(family_id=x,role="engineering") for x in sorted({x["family_id"] for x in cases})]
        validate_lineage(lineages, plan, purpose="engineering")
        pair_reports=[]
        for a,b in zip(cases[::2], cases[1::2]):
            ka,kb = a["case_id"], b["case_id"]
            pa,pb = packets[ka+"_blackout_reactive"],packets[kb+"_blackout_reactive"]
            for label,packet in (("a",pa),("b",pb)):
                for field,val in packet.items():arrays[a["family_id"]+"_packet_"+label+"_"+field]=np.asarray(val)
            pair_reports.append(dict(
                family_id=a["family_id"],
                hidden_current_equal=current_input_equal(pa,pb),
                first_scene_different=not np.array_equal(arrays[ka+"_live_rgb"][0],arrays[kb+"_live_rgb"][0]),
                revealed_current_different=not current_input_equal(packets[ka+"_live"],packets[kb+"_live"]),
                first_live_action_separation=float(np.linalg.norm(arrays[ka+"_live_command"][1]-arrays[kb+"_live_command"][1])),
                paired_prefix_equal=all(np.array_equal(arrays[k+"_live_states"][:2],arrays[k+"_blackout_reactive_states"][:2]) for k in (ka,kb)),
                shared_goal_equal=np.array_equal(arrays[ka+"_live_goal_rgb"],arrays[kb+"_live_goal_rgb"])))
        aggregate={mode:dict(successes=sum(x["success"] for x in rows),count=len(rows),
                             mean_distance=float(np.mean([x["distance"] for x in rows])),
                             active_gap_cases=sum(x["block_path_length_in_gap"]>=1.0 for x in rows))
                   for mode,rows in summaries.items()}
        checks=dict(live_competent=aggregate["live"]["successes"]>=c["criteria"]["competent_live_min"],
                    mask_overlaps_active_manipulation=aggregate["live"]["active_gap_cases"]>=c["criteria"]["active_blackout_min"],
                    current_alias=sum(x["hidden_current_equal"] for x in pair_reports)>=c["criteria"]["paired_current_alias_min"],
                    nuisance_invariance=all(x["sanitized_goal_equal"] and x["reset_state_equal"] and x["current_scene_equal"] for x in nuisance))
        result=dict(schema="aistheion.contact-information-result.v1",unit="T68",registration_sha256=reg["_hash"],
                    source=env.source_evidence,backend=env.contract,records=records,summary=aggregate,
                    reset_signatures=signatures,lineages=lineages,pairs=pair_reports,nuisance=nuisance,checks=checks,
                    scientific_admission=False,study_family_payloads_opened=0,training_updates=0,
                    replay_status="evaluation-derived same-goal donor, not a trained deployable baseline")
        np.savez_compressed(out/"arrays.npz",**arrays)
        save(out/"result.json",result)
        print(json.dumps(dict(summary=aggregate,checks=checks,scientific_admission=False)),flush=True)
    finally:
        env.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--ledger",type=Path,required=True)
    args=ap.parse_args()
    reg=read(args.registration)
    if reg["unit"]!="T68" or reg["registered_unix"]>=time.time():
        raise ValueError("prior T68 registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:
            raise ValueError("pinned input changed: "+p)
    reg["_hash"]=sha(args.registration)
    c=validate_information_contract(read(ROOT/reg["config"]))
    args.output.mkdir(parents=True,exist_ok=False)
    budget=Budget(args.ledger,reg["_hash"],c["budget"])
    budget.data["runs"].append(dict(output=args.output.name,status="started"))
    budget.flush()
    try:
        run(reg,args.output,budget)
        budget.check()
        budget.data["runs"][-1]["status"]="complete"
    except Exception as exc:
        budget.data["runs"][-1]["status"]="failed"
        save(args.output/"failure.json",dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        budget.flush()


if __name__=="__main__":
    main()
