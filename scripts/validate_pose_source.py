"""Registered image-versus-evaluator pose-source diagnostic on fixed cases."""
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
from aistheion.control.contact_push import contact_push_command
from aistheion.diagnostics.pose_source import evaluator_contact_command, validate_pose_source_contract
from aistheion.control.cost_diagnostics import AgentBlockContacts
from aistheion.environments.task_information import goal_block_image
from aistheion.environments.pusht import make_pusht,array_hash


def run(reg,out,budget):
    config=read(ROOT/reg["config"])
    validate_pose_source_contract(config,read(ROOT/config["parent_config"]))
    parent=read(ROOT/reg["parent_result"])
    if config["unit"]!="T70" or config["scientific_admission"] is not False:
        raise ValueError("unregistered unit/admission")
    env=make_pusht(horizon=24,resolution=96,action_mode="reject")
    arrays,records,signatures={ },[],{}
    try:
        for case in reg["cases"]:
            for arm in config["arms"]:
                actor,goal=env.reset(seed=case["seed"],episode_id=case["case_id"]+"-"+arm,
                                    options={"state":np.array(case["state"]),"goal_state":np.array(case["goal_state"])})
                current=np.array(env.env._get_obs());target=goal_block_image(goal.rgb)
                goal_numeric=np.array(env.env.goal_state,copy=True)
                np.testing.assert_array_equal(goal_numeric,case["goal_state"])
                signature=dict(state=current.tolist(),rgb=array_hash(actor.rgb),raw_goal=array_hash(goal.rgb),goal=array_hash(target))
                if signature!=parent["reset_signatures"][case["case_id"]]:
                    raise ValueError("T68 reset/goal identity mismatch")
                signatures[case["case_id"]]=signature
                counter=AgentBlockContacts(env.env)
                images=[actor.rgb.copy()];props=[actor.proprio.copy()];states=[current.copy()]
                commands=[];trace=[]
                while not env.ended:
                    tick=actor.step_id
                    before=[array_hash(x) for x in (actor.rgb,actor.proprio,target,current,goal_numeric)]
                    if tick==0:
                        command,diagnostic=np.zeros(2,np.float32),{"status":"scripted_hold"}
                    elif arm=="image_pose":
                        command,diagnostic=contact_push_command(actor.rgb,actor.proprio,target,config["settings"])
                    elif arm=="evaluator_pose":
                        command,diagnostic=evaluator_contact_command(current,goal_numeric,actor.proprio,config["settings"],
                                                                     access=config["evaluator_arm_access"])
                    else:
                        raise ValueError("unregistered arm")
                    if before!=[array_hash(x) for x in (actor.rgb,actor.proprio,target,current,goal_numeric)]:
                        raise ValueError("controller mutated input")
                    if not np.isfinite(command).all() or np.max(abs(command))>.400001:
                        raise ValueError("invalid control command")
                    step=budget.step(env,command)
                    np.testing.assert_array_equal(command,step.trace["applied_command"])
                    np.testing.assert_allclose(step.trace["PD_target_canvas_xy"],actor.proprio[:2]+command*100,atol=1e-9)
                    if step.trace["control_tick"]!=tick or not np.isclose(step.trace["time_after"]-step.trace["time_before"],.1):
                        raise ValueError("action/observation timing mismatch")
                    trace.append(dict(tick=tick,controller=diagnostic,rgb_hash=before[0],goal_hash=before[2],
                                      pose_access="actor_rgb" if arm=="image_pose" else "evaluator_only",
                                      pose_state_hash=None if arm=="image_pose" else before[3],
                                      pose_goal_hash=None if arm=="image_pose" else before[4],
                                      applied_target=step.trace["PD_target_canvas_xy"],applied_command=step.trace["applied_command"],
                                      terminated=step.trace["terminated"],truncated=step.trace["truncated"],
                                      ending_reason=step.trace["ending_reason"],contact_count=counter.count))
                    commands.append(command.copy());actor=step.actor
                    current=np.array(step.evaluator["state"],copy=True)
                    images.append(actor.rgb.copy());props.append(actor.proprio.copy());states.append(current.copy())
                if len(commands)!=24:
                    raise ValueError("unexpected early ending; no resampling")
                key=case["case_id"]+"_"+arm
                for name,value in dict(rgb=images,proprio=props,states=states,command=commands,goal_rgb=target,goal_state=goal_numeric).items():
                    arrays[key+"_"+name]=np.asarray(value)
                goal_state=np.array(case["goal_state"])
                distance=float(np.linalg.norm(states[-1][2:4]-goal_state[2:4]))
                angle=float(abs((states[-1][4]-goal_state[4]+np.pi)%(2*np.pi)-np.pi))
                success=distance<20 and angle<np.deg2rad(20)
                records.append(dict(case_id=case["case_id"],family_id=case["family_id"],arm=arm,
                                    success=bool(success),distance=distance,angle_error=angle,
                                    contacts=counter.count,trace=trace))
                print(json.dumps(dict(case=case["case_id"],arm=arm,success=bool(success),distance=distance,
                                      angle_degrees=float(np.rad2deg(angle)))),flush=True)
        aggregate={arm:dict(successes=sum(r["success"] for r in records if r["arm"]==arm),
                            mean_distance=float(np.mean([r["distance"] for r in records if r["arm"]==arm])),
                            mean_angle_degrees=float(np.rad2deg(np.mean([r["angle_error"] for r in records if r["arm"]==arm]))))
                   for arm in config["arms"]}
        by={(r["case_id"],r["arm"]):r for r in records}
        original_successes={r["case_id"] for r in parent["records"] if r["arm"]=="original_live" and r["success"]}
        retained=all(by[(case,"evaluator_pose")]["success"] for case in original_successes)
        exact_condition=aggregate["evaluator_pose"]["successes"]>=6 and retained
        changes=dict(
            recovered=sum(not by[(case["case_id"],"image_pose")]["success"] and by[(case["case_id"],"evaluator_pose")]["success"] for case in reg["cases"]),
            lost=sum(by[(case["case_id"],"image_pose")]["success"] and not by[(case["case_id"],"evaluator_pose")]["success"] for case in reg["cases"]))
        result=dict(unit="T70",schema="aistheion.pose-source-result.v1",registration_sha256=reg["_hash"],
                    backend=env.contract,source=env.source_evidence,records=records,summary=aggregate,
                    reset_signatures=signatures,retains_original_t68_successes=retained,
                    privileged_condition_passed=exact_condition,paired_success_changes=changes,
                    scientific_admission=False,deployable_baseline=False,
                    information_contract={"image_pose":"actor RGB/proprio/goal RGB only","evaluator_pose":"privileged current and goal pose substitution"},
                    training_updates=0,study_family_payloads_opened=0)
        np.savez_compressed(out/"arrays.npz",**arrays);save(out/"result.json",result)
        print(json.dumps(dict(summary=aggregate,retained=retained,privileged_condition_passed=exact_condition)),flush=True)
    finally:env.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--ledger",type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration)
    if reg["unit"]!="T70" or reg["registered_unix"]>=time.time():
        raise ValueError("prior T70 registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned source/evidence changed: "+p)
    reg["_hash"]=sha(args.registration)
    args.output.mkdir(parents=True,exist_ok=False)
    config=read(ROOT/reg["config"])
    budget=Budget(args.ledger,reg["_hash"],config["budget"])
    budget.data["runs"].append(dict(output=args.output.name,status="started"));budget.flush()
    try:
        run(reg,args.output,budget);budget.check()
        budget.data["runs"][-1]["status"]="complete"
    except Exception as exc:
        budget.data["runs"][-1]["status"]="failed"
        save(args.output/"failure.json",dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:budget.flush()


if __name__=="__main__":main()
