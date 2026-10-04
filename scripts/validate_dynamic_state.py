"""Execute fixed dynamic-state capability probes, not controller evaluation."""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"scripts"))
from validate_task_admission import read,sha,save
from validate_task_information import Budget
from aistheion.environments.dynamic_pusht import (
    InitialMotion,make_dynamic_pusht,probe_cases,probe_command,probe_scene,validate_contract)
from aistheion.environments.pusht import array_hash
from aistheion.control.cost_diagnostics import AgentBlockContacts


def run(reg,out,budget):
    c=validate_contract(read(ROOT/reg["config"]))
    env=make_dynamic_pusht(horizon=12,resolution=96,action_mode="reject")
    arrays,records={ },[]
    def rollout(case,role,replay=None):
        budget.check()
        if budget.data.get("full_resets",0)>=c["budget"]["full_resets"]:
            raise RuntimeError("full reset allowance exhausted")
        budget.data["full_resets"]=budget.data.get("full_resets",0)+1
        budget.flush()  # Charge a reset before its internal settling physics.
        key=case["case_id"]+"_"+role
        actor,goal=env.reset(seed=case["seed"],episode_id=key,state=np.array(case["state"]),
                            goal_state=np.array(case["goal_state"]),
                            motion=InitialMotion(tuple(case["block_velocity"]),case["block_angular_velocity"],case["damping"]),
                            access="evaluator_only")
        reset=env.reset_receipt
        counter=AgentBlockContacts(env.base.env)
        telemetry=[env.evaluator_state(access="evaluator_only")]
        images=[actor.rgb.copy()];inputs=[probe_scene(actor.rgb,0)];props=[actor.proprio.copy()]
        commands=[];trace=[]
        while not env.ended:
            tick=actor.step_id
            command=probe_command(tick) if replay is None else np.array(replay[tick],dtype=np.float32,copy=True)
            step=budget.step(env,command)
            np.testing.assert_array_equal(command,step.trace["applied_command"])
            np.testing.assert_allclose(step.trace["PD_target_canvas_xy"],actor.proprio[:2]+command*100,atol=1e-9)
            if step.trace["control_tick"]!=tick or not np.isclose(step.trace["time_after"]-step.trace["time_before"],.1):
                raise ValueError("action timing mismatch")
            trace.append(dict(tick=tick,time_before=step.trace["time_before"],time_after=step.trace["time_after"],
                              applied_target=step.trace["PD_target_canvas_xy"],contacts=counter.count,
                              terminated=step.trace["terminated"],truncated=step.trace["truncated"],
                              ending_reason=step.trace["ending_reason"]))
            commands.append(command.copy());actor=step.actor
            telemetry.append(env.evaluator_state(access="evaluator_only"))
            images.append(actor.rgb.copy());inputs.append(probe_scene(actor.rgb,actor.step_id));props.append(actor.proprio.copy())
        if len(commands)!=12:raise ValueError("early termination; no resampling")
        values=dict(rgb=np.asarray(images),inputs=np.asarray(inputs),proprio=np.asarray(props),
                    command=np.asarray(commands),state7=np.array([t["state7"] for t in telemetry]),
                    block_velocity=np.array([t["block_velocity"] for t in telemetry]),
                    block_angular_velocity=np.array([t["block_angular_velocity"] for t in telemetry]),
                    block_angle=np.array([t["block_angle_unwrapped"] for t in telemetry]),
                    block_com=np.array([t["block_com_world"] for t in telemetry]),goal_rgb=goal.rgb.copy())
        t=np.arange(13)*.1
        com_expected=values["block_com"][0]+t[:,None]*np.array(case["block_velocity"])
        angle_expected=values["block_angle"][0]+t*case["block_angular_velocity"]
        metrics=dict(
            com_displacement=float(np.linalg.norm(values["block_com"][-1]-values["block_com"][0])),
            gap_com_displacement=float(np.linalg.norm(values["block_com"][7]-values["block_com"][3])),
            gap_angle_change=float(abs(values["block_angle"][7]-values["block_angle"][3])),
            constant_velocity_com_max_error=float(np.max(abs(values["block_com"]-com_expected))),
            constant_omega_angle_max_error=float(np.max(abs(values["block_angle"]-angle_expected))),
            velocity_after_first_control=values["block_velocity"][1].tolist(),
            omega_after_first_control=float(values["block_angular_velocity"][1]),
            gap_rgb_changes=sum(not np.array_equal(images[i],images[i+1]) for i in range(3,7)),
            visible_motion=not np.array_equal(images[1],images[2]),
            actor_action_displacement=float(np.linalg.norm(props[10][:2]-props[8][:2])),
            contacts=counter.count)
        record=dict(case_id=case["case_id"],role=role,name=case["name"],damping=case["damping"],
                    reset=reset,telemetry=telemetry,trace=trace,metrics=metrics)
        records.append(record)
        for name,value in values.items():arrays[key+"_"+name]=value
        save(out/(key+".json"),record);np.savez_compressed(out/(key+".npz"),**values)
        return record,values
    try:
        for case in reg["cases"]:
            first,values=rollout(case,"primary")
            replay,replayed=rollout(case,"replay",values["command"])
            for key,value in values.items():np.testing.assert_array_equal(value,replayed[key])
            for key in ("reset","telemetry","trace","metrics"):
                if first[key]!=replay[key]:raise ValueError("full reset replay diverged: "+key)
            print(json.dumps(dict(case_id=case["case_id"],metrics=first["metrics"],replay_exact=True)),flush=True)
        pairs=[]
        for d in (0,1):
            for positive,negative in (("right","left"),("ccw","cw")):
                p=f"dynamic-state-73-engineering-d{d}-{positive}_primary"
                n=f"dynamic-state-73-engineering-d{d}-{negative}_primary"
                equal_initial=all(np.array_equal(arrays[p+"_"+key][0],arrays[n+"_"+key][0])
                                  for key in ("rgb","proprio","state7"))
                alias=all(np.array_equal(arrays[p+"_"+key][tick],arrays[n+"_"+key][tick])
                          for key,tick in (("inputs",3),("proprio",3),("command",2)))
                alias=alias and np.array_equal(arrays[p+"_goal_rgb"],arrays[n+"_goal_rgb"])
                history_differs=not np.array_equal(arrays[p+"_inputs"][1:3],arrays[n+"_inputs"][1:3])
                pairs.append(dict(damping=d,motion=positive+"/"+negative,
                                  initial_rgb_proprio_state7_equal=equal_initial,
                                  visible_history_differs=history_differs,
                                  current_tick3_packet_equal=alias))
        primary=[r for r in records if r["role"]=="primary"]
        retained=[r for r in primary if r["damping"]==1 and r["name"]!="stationary"]
        checks=dict(
            initial_hidden_state_pairs=all(p["initial_rgb_proprio_state7_equal"] for p in pairs),
            paired_masked_inputs=all(p["current_tick3_packet_equal"] for p in pairs),
            visible_retained_histories=all(p["visible_history_differs"] for p in pairs if p["damping"]==1),
            retained_motion_in_gap=all(r["metrics"]["gap_com_displacement"]>1 or r["metrics"]["gap_angle_change"]>.01 for r in retained),
            retained_free_motion_matches=all(r["metrics"]["constant_velocity_com_max_error"]<1e-8
                                            and r["metrics"]["constant_omega_angle_max_error"]<1e-8 for r in primary if r["damping"]==1),
            no_contacts=all(r["metrics"]["contacts"]==0 for r in primary),
            remote_action_response=all(r["metrics"]["actor_action_displacement"]>1 for r in primary))
        result=dict(schema="aistheion.dynamic-state-result.v1",unit="T73",registration_sha256=reg["_hash"],
                    contract=env.contract,source=env.base.source_evidence,records=records,pairs=pairs,
                    capability_checks=checks,capability_checks_passed=all(checks.values()),
                    full_reset_prefix_replays=10,scientific_admission=False,controller_evaluation=False,
                    training_updates=0,study_family_payloads_opened=0)
        np.savez_compressed(out/"arrays.npz",**arrays);save(out/"result.json",result)
        print(json.dumps(dict(capability_checks=checks)),flush=True)
    finally:env.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--ledger",type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration)
    if reg["unit"]!="T73" or reg["registered_unix"]>=time.time():raise ValueError("prior T73 registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned source/evidence changed: "+p)
    if reg["cases"]!=probe_cases():raise ValueError("registered probe bank changed")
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
