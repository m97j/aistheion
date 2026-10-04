"""Registered actor-input staging and partial-observation shortcut audit."""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"scripts"))
from validate_task_admission import read,sha,save
from validate_task_information import Budget
from aistheion.control.visual_staging import VisualStagingPolicy,actor_scene,validate_contract
from aistheion.control.cost_diagnostics import AgentBlockContacts
from aistheion.environments.task_information import goal_block_image,current_input_equal
from aistheion.environments.pusht import make_pusht,array_hash
from aistheion.diagnostics.native_feasibility import endpoint


def run(reg,out,budget):
    c=validate_contract(read(ROOT/reg["config"]))
    parent=read(ROOT/reg["parent_result"])
    original=read(ROOT/reg["original_reference"])
    old=np.load(ROOT/reg["parent_arrays"],allow_pickle=False)
    donor_cases={case["family_id"]:case["case_id"] for case in reg["cases"] if case["variant"]==0}
    arrays,records,signatures={ },[],{}
    env=make_pusht(horizon=24,resolution=96,action_mode="reject")
    try:
        for case in reg["cases"]:
            donor_id=donor_cases[case["family_id"]]
            donor=old[donor_id+"_selected_replay_rgb"][0].copy()
            for arm in c["arms"]:
                budget.check()
                key=case["case_id"]+"_"+arm
                actor,goal=env.reset(seed=case["seed"],episode_id=key,
                    options={"state":np.array(case["state"]),"goal_state":np.array(case["goal_state"])})
                current=np.array(env.env._get_obs())
                goal_numeric=np.array(env.env.goal_state,copy=True)
                np.testing.assert_array_equal(goal_numeric,case["goal_state"])
                target=goal_block_image(goal.rgb)
                np.testing.assert_array_equal(target,goal_block_image(old[donor_id+"_selected_replay_goal_rgb"]))
                signature=dict(state=current.tolist(),rgb=array_hash(actor.rgb),
                               raw_goal=array_hash(goal.rgb),goal=array_hash(target))
                if signature!=parent["reset_signatures"][case["case_id"]]:
                    raise ValueError("parent reset/goal changed")
                signatures[case["case_id"]]=signature
                policy=VisualStagingPolicy(capture_tick=4 if arm=="wait_reveal" else 0)
                counter=AgentBlockContacts(env.env)
                images=[actor.rgb.copy()];props=[actor.proprio.copy()];states=[current.copy()]
                inputs=[];commands=[];desired=[];trace=[]
                while not env.ended:
                    tick=actor.step_id
                    scene=actor_scene(actor.rgb,tick,arm,donor if arm=="shared_initial_blackout" else None)
                    before=[array_hash(x) for x in (scene,actor.proprio,target)]
                    command,diagnostic=policy.command(scene,actor.proprio,target,tick)
                    if before!=[array_hash(x) for x in (scene,actor.proprio,target)]:
                        raise ValueError("actor input mutation")
                    if command.dtype!=np.float32 or not np.isfinite(command).all() or abs(command).max()>.400001:
                        raise ValueError("invalid action")
                    step=budget.step(env,command)
                    np.testing.assert_array_equal(command,step.trace["applied_command"])
                    np.testing.assert_allclose(step.trace["PD_target_canvas_xy"],actor.proprio[:2]+100*command,atol=1e-9)
                    if step.trace["control_tick"]!=tick or not np.isclose(step.trace["time_after"]-step.trace["time_before"],.1):
                        raise ValueError("timing mismatch")
                    trace.append(dict(tick=tick,controller=diagnostic,scene_hash=before[0],
                                      goal_hash=before[2],applied_target=step.trace["PD_target_canvas_xy"],
                                      terminated=step.trace["terminated"],truncated=step.trace["truncated"],
                                      ending_reason=step.trace["ending_reason"],contacts=counter.count))
                    inputs.append(scene.copy());commands.append(command.copy());desired.append(diagnostic["desired_target"])
                    actor=step.actor;current=np.array(step.evaluator["state"],copy=True)
                    images.append(actor.rgb.copy());props.append(actor.proprio.copy());states.append(current.copy())
                if len(commands)!=24:raise ValueError("early ending; no resampling")
                for name,value in dict(rgb=images,inputs=inputs,proprio=props,states=states,
                                       command=commands,desired=desired,goal_rgb=target,goal_state=goal_numeric).items():
                    arrays[key+"_"+name]=np.asarray(value)
                motion=float(np.linalg.norm(np.array(states[4])[2:4]-np.array(states[1])[2:4]))
                record=dict(case_id=case["case_id"],family_id=case["family_id"],arm=arm,
                            donor_case=donor_id if arm=="shared_initial_blackout" else None,
                            plan=policy.plan,trace=trace,block_motion_during_gap=motion,
                            active_during_gap=motion>=1.,contacts_during_gap=trace[3]["contacts"]-trace[0]["contacts"],
                            **endpoint(current,goal_numeric))
                records.append(record);save(out/(key+".json"),record)
                np.savez_compressed(out/(key+".npz"),**{n:arrays[key+"_"+n] for n in
                    ("rgb","inputs","proprio","states","command","desired","goal_rgb","goal_state")})
                print(json.dumps({k:record[k] for k in ("case_id","arm","success","distance","block_motion_during_gap")}),flush=True)
        by={(r["case_id"],r["arm"]):r for r in records}
        for case in reg["cases"]:
            cid=case["case_id"]
            for name in ("rgb","proprio","states","command","desired","goal_rgb","goal_state"):
                np.testing.assert_array_equal(arrays[cid+"_initial_live_"+name],arrays[cid+"_initial_blackout_"+name])
        summary={arm:dict(successes=sum(r["success"] for r in records if r["arm"]==arm),
                          mean_distance=float(np.mean([r["distance"] for r in records if r["arm"]==arm])),
                          active_cases=sum(r["active_during_gap"] for r in records if r["arm"]==arm))
                 for arm in c["arms"]}
        pairs=[]
        for family in donor_cases:
            pair=[case for case in reg["cases"] if case["family_id"]==family]
            prefixes=[case["case_id"]+"_initial_blackout" for case in pair]
            packets=[dict(scene_rgb=arrays[p+"_inputs"][1],goal_rgb=arrays[p+"_goal_rgb"],
                          proprio=arrays[p+"_proprio"][1],previous_applied_action=arrays[p+"_command"][0],
                          elapsed_tick=1) for p in prefixes]
            aliases=current_input_equal(*packets)
            divergence={}
            for name in ("proprio","command"):
                xs,ys=[arrays[p+"_"+name] for p in prefixes]
                divergence[name]=next((i for i in range(len(xs)) if not np.array_equal(xs[i],ys[i])),None)
            pairs.append(dict(family_id=family,current_tick1_equal=aliases,
                              initial_scenes_differ=not np.array_equal(*[arrays[p+"_rgb"][0] for p in prefixes]),
                              revealed_tick1_differs=not np.array_equal(*[arrays[p+"_rgb"][1] for p in prefixes]),
                              first_divergence=divergence))
        original_successes={r["case_id"] for r in original["records"] if r["arm"]=="original_live" and r["success"]}
        retained=all(by[(cid,"initial_live")]["success"] for cid in original_successes)
        baseline_successes={r["case_id"] for r in records if r["arm"]=="initial_blackout" and r["success"]}
        shortcut={}
        for arm in ("shared_initial_blackout","wait_reveal"):
            covers=all(by[(cid,arm)]["success"] for cid in baseline_successes)
            shortcut[arm]=dict(covers_initial_successes=covers,
                               meets_six_and_covers=summary[arm]["successes"]>=6 and covers)
        checks=dict(revealed_competence=summary["initial_live"]["successes"]>=6 and retained,
                    retains_original_t68_successes=retained,
                    blackout_competence=summary["initial_blackout"]["successes"]>=6,
                    active_blackout=summary["initial_blackout"]["active_cases"]>=6,
                    paired_current_aliases=sum(p["current_tick1_equal"] for p in pairs)==4,
                    no_tested_shortcut=not any(x["meets_six_and_covers"] for x in shortcut.values()))
        result=dict(unit="T72",schema="aistheion.visual-staging-result.v1",
                    registration_sha256=reg["_hash"],backend=env.contract,source=env.source_evidence,
                    reset_signatures=signatures,records=records,summary=summary,pairs=pairs,
                    shortcut_checks=shortcut,necessary_checks=checks,
                    necessary_checks_passed=all(checks.values()),scientific_admission=False,
                    deployable_baseline=False,training_updates=0,study_family_payloads_opened=0)
        np.savez_compressed(out/"arrays.npz",**arrays);save(out/"result.json",result)
        print(json.dumps(dict(summary=summary,checks=checks,shortcuts=shortcut)),flush=True)
    finally:
        env.close();old.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--ledger",type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration)
    if reg["unit"]!="T72" or reg["registered_unix"]>=time.time():raise ValueError("prior T72 registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned source/evidence changed: "+p)
    if reg["cases"]!=read(ROOT/reg["parent_registration"])["cases"]:raise ValueError("fixed cases changed")
    reg["_hash"]=sha(args.registration);args.output.mkdir(parents=True,exist_ok=False)
    budget=Budget(args.ledger,reg["_hash"],validate_contract(read(ROOT/reg["config"]))["budget"])
    budget.data["runs"].append(dict(output=args.output.name,status="started"));budget.flush()
    try:
        run(reg,args.output,budget);budget.check();budget.data["runs"][-1]["status"]="complete"
    except Exception as exc:
        budget.data["runs"][-1]["status"]="failed"
        save(args.output/"failure.json",dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:budget.flush()


if __name__=="__main__":main()
