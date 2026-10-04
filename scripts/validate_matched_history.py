"""Execute matched-history native probes and fixed image-only forecasts."""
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
    InitialMotion,make_dynamic_pusht,probe_command,probe_scene)
from aistheion.diagnostics.matched_history import matched_cases,validate_contract
from aistheion.control.visual_motion import static_forecast,motion_forecast,MissingVisualPose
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
        actor,goal=env.reset(seed=case["seed"],episode_id=f"trace-{budget.data['full_resets']:03d}",state=np.array(case["state"]),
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
        grouped={}
        for case in reg["cases"]:grouped.setdefault(case["family_id"],[]).append(case)
        for family,cs in grouped.items():
            ps=[case["case_id"]+"_primary" for case in cs]
            equality=all(np.array_equal(arrays[ps[0]+"_"+name][tick],arrays[ps[1]+"_"+name][tick])
                         for name,tick in (("rgb",2),("proprio",2),("command",1)))
            equality=equality and np.array_equal(arrays[ps[0]+"_goal_rgb"],arrays[ps[1]+"_goal_rgb"])
            pose_delta=float(np.max(abs(arrays[ps[0]+"_state7"][2,2:4]-arrays[ps[1]+"_state7"][2,2:4])))
            angle_delta=float(abs((arrays[ps[0]+"_block_angle"][2]-arrays[ps[1]+"_block_angle"][2]+np.pi)%(2*np.pi)-np.pi))
            first_differs=not np.array_equal(arrays[ps[0]+"_rgb"][0],arrays[ps[1]+"_rgb"][0])
            comdiff=arrays[ps[0]+"_block_com"][3:7]-arrays[ps[1]+"_block_com"][3:7]
            adiff=(arrays[ps[0]+"_block_angle"][3:7]-arrays[ps[1]+"_block_angle"][3:7]+np.pi)%(2*np.pi)-np.pi
            future_differs=bool(np.max(abs(comdiff))>1e-6 or np.max(abs(adiff))>1e-6)
            lower=dict(com_rms=float(np.sqrt(np.mean(np.sum(comdiff**2,axis=-1)/4))),
                       angle_rms=float(np.sqrt(np.mean(adiff**2/4)))) if equality else None
            masked_equal=all(np.array_equal(arrays[ps[0]+"_"+name][tick],arrays[ps[1]+"_"+name][tick])
                         for name,tick in (("inputs",3),("proprio",3),("command",2)))
            masked_equal=masked_equal and np.array_equal(arrays[ps[0]+"_goal_rgb"],arrays[ps[1]+"_goal_rgb"])
            pairs.append(dict(family_id=family,kind=cs[0]["kind"],last_packet_exact=equality,
                              last_rgb_exact=np.array_equal(arrays[ps[0]+"_rgb"][2],arrays[ps[1]+"_rgb"][2]),
                              max_last_origin_delta=pose_delta,last_angle_delta=angle_delta,
                              earlier_rgb_differs=first_differs,masked_current_exact=masked_equal,
                              future_targets_differ=future_differs,last_input_oracle_lower_bound=lower))
        forecasts=[]
        for case in reg["cases"]:
            key=case["case_id"]+"_primary"
            other=next(x for x in grouped[case["family_id"]] if x["sign"]!=case["sign"])
            offsets=np.array([.1,.2,.3,.4])
            target=np.column_stack((arrays[key+"_block_com"][3:7],arrays[key+"_block_angle"][3:7],
                                    arrays[key+"_state7"][3:7,2:4]))
            for estimator in c["estimators"]:
                prior=arrays[(other["case_id"] if estimator=="swapped_history" else case["case_id"])+"_primary_rgb"][0]
                last=arrays[key+"_rgb"][2]
                try:
                    if estimator=="first_static":pred=static_forecast(prior,offsets)
                    elif estimator=="last_static":pred=static_forecast(last,offsets)
                    else:pred=motion_forecast(prior,last,.2,offsets)
                    if pred.shape!=(4,5) or not np.isfinite(pred).all():raise ValueError("invalid prediction")
                    angle_error=(pred[:,2]-target[:,2]+np.pi)%(2*np.pi)-np.pi
                    metrics=dict(com_rms=float(np.sqrt(np.mean(np.sum((pred[:,:2]-target[:,:2])**2,axis=-1)))),
                                 angle_rms=float(np.sqrt(np.mean(angle_error**2))),
                                 origin_rms=float(np.sqrt(np.mean(np.sum((pred[:,3:]-target[:,3:])**2,axis=-1)))))
                    status="available"
                except MissingVisualPose:
                    pred=np.full((4,5),np.nan);metrics=None;status="missing_visual_pose"
                arrays[case["case_id"]+"_"+estimator+"_forecast"]=pred
                forecasts.append(dict(case_id=case["case_id"],kind=case["kind"],estimator=estimator,status=status,
                    prior_rgb_hash=array_hash(prior) if estimator!="last_static" else None,
                    last_rgb_hash=array_hash(last) if estimator!="first_static" else None,
                    donor_case=other["case_id"] if estimator=="swapped_history" else None,metrics=metrics))
        summary={}
        for kind in ("translation","rotation","all"):
            summary[kind]={}
            for estimator in c["estimators"]:
                rows=[f for f in forecasts if f["estimator"]==estimator and (kind=="all" or f["kind"]==kind)]
                available=all(f["metrics"] is not None for f in rows)
                summary[kind][estimator]=dict(available=available,count=len(rows),
                    **({metric:float(np.sqrt(np.mean([f["metrics"][metric]**2 for f in rows])))
                         for metric in ("com_rms","angle_rms","origin_rms")} if available else {}))
        matched=all(p["last_packet_exact"] and p["max_last_origin_delta"]<1e-9 and p["last_angle_delta"]<1e-9
                    and p["earlier_rgb_differs"] and p["future_targets_differ"] and p["masked_current_exact"] for p in pairs)
        history_better={}
        for kind,metric in (("translation","com_rms"),("rotation","angle_rms")):
            x,y=summary[kind]["two_frame"],summary[kind]["last_static"]
            history_better[kind]=x["available"] and y["available"] and x[metric]<y[metric]
        result=dict(schema="aistheion.matched-history-result.v1",unit="T74",registration_sha256=reg["_hash"],
                    contract=env.contract,source=env.base.source_evidence,records=records,pairs=pairs,
                    forecasts=forecasts,summary=summary,matched_last_view_qualified=matched,
                    history_better_by_kind=history_better,history_comparison_passed=matched and all(history_better.values()),
                    full_reset_prefix_replays=8,scientific_admission=False,controller_evaluation=False,
                    training_updates=0,study_family_payloads_opened=0)
        np.savez_compressed(out/"arrays.npz",**arrays);save(out/"result.json",result)
        print(json.dumps(dict(pairs=pairs,summary=summary,matched=matched,history_better=history_better)),flush=True)
    finally:env.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--ledger",type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration)
    if reg["unit"]!="T74" or reg["registered_unix"]>=time.time():raise ValueError("prior T74 registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned source/evidence changed: "+p)
    if reg["cases"]!=matched_cases():raise ValueError("registered probe bank changed")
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
