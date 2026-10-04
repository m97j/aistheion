"""Run the registered finite native contact bank; no learned policy or training."""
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
from aistheion.environments.dynamic_pusht import InitialMotion,make_dynamic_pusht
from aistheion.diagnostics.contact_action_bank import (
    contact_cases,validate_contract,command,endpoint_metrics,summarize_pair)
from aistheion.control.cost_diagnostics import AgentBlockContacts


def run(reg,out,budget):
    c=validate_contract(read(ROOT/reg["config"]))
    env=make_dynamic_pusht(horizon=c["horizon"],resolution=c["resolution"],action_mode="reject")
    arrays,records,by_case={},[],{}
    def rollout(case,program,role,replay=None):
        budget.check()
        if budget.data.get("full_resets",0)>=c["budget"]["full_resets"]:
            raise RuntimeError("full reset allowance exhausted")
        budget.data["full_resets"]=budget.data.get("full_resets",0)+1
        budget.flush()
        key=case["case_id"]+"_"+program["name"]+"_"+role
        actor,goal=env.reset(seed=case["seed"],episode_id=f"trace-{budget.data['full_resets']:03d}",
            state=np.array(case["state"]),goal_state=np.array(case["goal_state"]),
            motion=InitialMotion(tuple(case["block_velocity"]),case["block_angular_velocity"],case["damping"]),
            access="evaluator_only")
        reset=env.reset_receipt
        counter=AgentBlockContacts(env.base.env)
        telemetry=[env.evaluator_state(access="evaluator_only")]
        images=[actor.rgb.copy()];props=[actor.proprio.copy()]
        commands=[];trace=[]
        while not env.ended:
            tick=actor.step_id
            cmd=command(case,program,actor.proprio,tick) if replay is None else replay[tick].copy()
            step=budget.step(env,cmd)
            np.testing.assert_array_equal(cmd,step.trace["applied_command"])
            np.testing.assert_allclose(step.trace["PD_target_canvas_xy"],actor.proprio[:2]+cmd*100,rtol=0,atol=1e-9)
            if step.trace["control_tick"]!=tick or not np.isclose(step.trace["time_after"]-step.trace["time_before"],.1):
                raise ValueError("command timing mismatch")
            trace.append(dict(tick=tick,time_before=step.trace["time_before"],time_after=step.trace["time_after"],
                applied_target=step.trace["PD_target_canvas_xy"],contacts=counter.count,
                terminated=step.trace["terminated"],truncated=step.trace["truncated"],
                ending_reason=step.trace["ending_reason"]))
            commands.append(cmd.copy());actor=step.actor
            telemetry.append(env.evaluator_state(access="evaluator_only"))
            images.append(actor.rgb.copy());props.append(actor.proprio.copy())
        values=dict(rgb=np.array(images),proprio=np.array(props),command=np.array(commands),
                    state7=np.array([t["state7"] for t in telemetry]),
                    block_angle=np.array([t["block_angle_unwrapped"] for t in telemetry]),
                    block_velocity=np.array([t["block_velocity"] for t in telemetry]),
                    block_com=np.array([t["block_com_world"] for t in telemetry]),goal_rgb=goal.rgb.copy())
        inputs=values["rgb"].copy();inputs[3:7]=0;values["inputs"]=inputs
        metrics=endpoint_metrics(values["state7"][-1],case)
        first=next((t["tick"] for t in trace if t["contacts"]>0),None)
        record=dict(key=key,case_id=case["case_id"],program=program,role=role,
                    reset=reset,telemetry=telemetry,trace=trace,metrics=metrics,
                    actions=len(commands),full_horizon=len(commands)==24,
                    first_contact_action=first,prefix_contact_free=all(t["contacts"]==0 for t in trace[:2]),
                    contacts=counter.count)
        save(out/(key+".json"),record);np.savez_compressed(out/(key+".npz"),**values)
        records.append(record)
        for name,value in values.items():arrays[key+"_"+name]=value
        return record,values
    try:
        prefix_checks=[]
        for case in reg["cases"]:
            rows=[];prefix=None
            for program in c["programs"]:
                record,values=rollout(case,program,"bank")
                rows.append(record)
                current={k:v[:3] for k,v in values.items() if k in ("rgb","proprio","state7","block_com","block_angle","block_velocity")}
                current["command"]=values["command"][:2]
                if prefix is None:prefix=current
                else:
                    for k in current:np.testing.assert_array_equal(prefix[k],current[k])
            by_case[case["case_id"]]=rows
            best=int(np.argmin([r["metrics"]["cost"] for r in rows]))
            selected=rows[best]
            original={k:arrays[selected["key"]+"_"+k] for k in values}
            replay,replayed=rollout(case,c["programs"][best],"replay",original["command"])
            for k in original:np.testing.assert_array_equal(original[k],replayed[k])
            for k in ("reset","telemetry","trace","metrics","actions","full_horizon","contacts","first_contact_action"):
                if replay[k]!=selected[k]:raise ValueError("full reset recorded-action replay diverged: "+k)
            prefix_checks.append(dict(case_id=case["case_id"],bank_prefix_exact=True,
                                      selected_program=c["programs"][best]["name"],replay_exact=True))
            print(json.dumps(dict(case_id=case["case_id"],costs=[r["metrics"]["cost"] for r in rows],
                                  success=[r["metrics"]["success"] for r in rows],best=best)),flush=True)
        pairs=[]
        for minus,plus in zip(reg["cases"][::2],reg["cases"][1::2]):
            rows=[by_case[cs["case_id"]] for cs in (minus,plus)]
            keys=[rs[0]["key"] for rs in rows]
            packet=all(np.array_equal(arrays[keys[0]+"_"+name][tick],arrays[keys[1]+"_"+name][tick])
                       for name,tick in (("rgb",2),("proprio",2),("command",1)))
            packet=packet and np.array_equal(arrays[keys[0]+"_goal_rgb"],arrays[keys[1]+"_goal_rgb"])
            delta=float(np.max(abs(arrays[keys[0]+"_state7"][2,2:5]-arrays[keys[1]+"_state7"][2,2:5])))
            histories=not np.array_equal(arrays[keys[0]+"_rgb"][:2],arrays[keys[1]+"_rgb"][:2])
            contact_free=all(r["prefix_contact_free"] for rs in rows for r in rs)
            full=all(r["full_horizon"] for rs in rows for r in rs)
            matched=bool(packet and histories and contact_free and full and delta<1e-9)
            costs=[[r["metrics"]["cost"] for r in rs] for rs in rows]
            successes=[[r["metrics"]["success"] for r in rs] for rs in rows]
            pairs.append(dict(family_id=minus["family_id"],kind=minus["kind"],last_packet_exact=packet,
                max_last_pose_delta=delta,earlier_history_differs=histories,prefix_contact_free=contact_free,
                full_horizon=full,matched=matched,costs=costs,successes=successes,
                **summarize_pair(costs,successes,matched)))
        result=dict(schema="aistheion.contact-action-bank-result.v1",unit="T75",
                    registration_sha256=reg["_hash"],contract=env.contract,source=env.base.source_evidence,
                    records=records,prefix_checks=prefix_checks,pairs=pairs,
                    matched_pairs=sum(p["matched"] for p in pairs),
                    competent_best_cases=sum(sum(p["best_competent"]) for p in pairs),
                    bounded_conflict_pairs=sum(p["bounded_action_conflict"] for p in pairs),
                    narrow_screen_pairs=sum(p["narrow_screen_passed"] for p in pairs),
                    full_reset_selected_replays=8,bank_trials=56,bank_actions=sum(r["actions"] for r in records if r["role"]=="bank"),
                    all_actions=sum(r["actions"] for r in records),scientific_admission=False,
                    deployable_policy_evaluated=False,training_updates=0,study_family_payloads_opened=0)
        np.savez_compressed(out/"arrays.npz",**arrays);save(out/"result.json",result)
        print(json.dumps({k:result[k] for k in ("matched_pairs","competent_best_cases","bounded_conflict_pairs","narrow_screen_pairs","all_actions")}),flush=True)
    finally:env.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--ledger",type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration)
    if reg["unit"]!="T75" or reg["registered_unix"]>=time.time():raise ValueError("prior T75 registration required")
    for path,h in reg["pins"].items():
        if sha(ROOT/path)!=h:raise ValueError("pinned source/evidence changed: "+path)
    if reg["cases"]!=contact_cases():raise ValueError("registered cases changed")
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
