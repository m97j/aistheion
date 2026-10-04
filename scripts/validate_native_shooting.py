"""Execute registered native shooting with complete reset for every proposal."""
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
from aistheion.environments.pusht import array_hash
from aistheion.control.cost_diagnostics import AgentBlockContacts
from aistheion.diagnostics.contact_action_bank import programs,command,endpoint_metrics
from aistheion.diagnostics.native_shooting import contract,validate_contract,expand,candidates,update,seed


def run(reg,out,budget):
    c=validate_contract(read(ROOT/reg["config"]))
    env=make_dynamic_pusht(horizon=24,resolution=96,action_mode="reject")
    parent=np.load(ROOT/reg["parent_arrays"],allow_pickle=False)
    arrays,records,searches,selections={ },[],[],[]
    ref_prefixes={}
    def rollout(case,name,kind,plan=None,reference=None):
        budget.check()
        if budget.data.get("full_resets",0)>=c["budget"]["full_resets"]:
            raise RuntimeError("full reset cap exhausted")
        budget.data["full_resets"]=budget.data.get("full_resets",0)+1
        budget.flush()
        key=case["case_id"]+"_"+name
        actor,goal=env.reset(seed=case["seed"],episode_id=f"trace-{budget.data['full_resets']:04d}",
            state=np.array(case["state"]),goal_state=np.array(case["goal_state"]),
            motion=InitialMotion(tuple(case["block_velocity"]),case["block_angular_velocity"],1.),
            access="evaluator_only")
        receipt=env.reset_receipt
        counter=AgentBlockContacts(env.base.env)
        telemetry=[env.evaluator_state(access="evaluator_only")]
        prefix=[actor.rgb.copy()];hashes=[array_hash(actor.rgb)];props=[actor.proprio.copy()]
        commands=[];trace=[]
        while not env.ended:
            tick=actor.step_id
            cmd=command(case,reference,actor.proprio,tick) if reference is not None else plan[tick].copy()
            step=budget.step(env,cmd)
            np.testing.assert_array_equal(cmd,step.trace["applied_command"])
            np.testing.assert_allclose(step.trace["PD_target_canvas_xy"],actor.proprio[:2]+cmd*100,rtol=0,atol=1e-9)
            trace.append(dict(tick=tick,time_before=step.trace["time_before"],time_after=step.trace["time_after"],
                applied_target=step.trace["PD_target_canvas_xy"],contacts=counter.count,
                terminated=step.trace["terminated"],truncated=step.trace["truncated"],
                ending_reason=step.trace["ending_reason"]))
            commands.append(cmd.copy());actor=step.actor;props.append(actor.proprio.copy())
            telemetry.append(env.evaluator_state(access="evaluator_only"));hashes.append(array_hash(actor.rgb))
            if actor.step_id<=2:prefix.append(actor.rgb.copy())
        if len(commands)!=24:raise ValueError("unexpected early termination; retain failure, no resample")
        values=dict(prefix_rgb=np.array(prefix),goal_rgb=goal.rgb.copy(),proprio=np.array(props),
            command=np.array(commands),state7=np.array([t["state7"] for t in telemetry]),
            block_velocity=np.array([t["block_velocity"] for t in telemetry]),
            block_angular_velocity=np.array([t["block_angular_velocity"] for t in telemetry]),
            block_angle=np.array([t["block_angle_unwrapped"] for t in telemetry]),
            block_com=np.array([t["block_com_world"] for t in telemetry]))
        score=endpoint_metrics(values["state7"][-1],case)
        first=next((t["tick"] for t in trace if t["contacts"]),None)
        record=dict(key=key,case_id=case["case_id"],name=name,kind=kind,metrics=score,
                    reset=receipt,trace=trace,rgb_hashes=hashes,first_contact_action=first,
                    prefix_contact_free=all(t["contacts"]==0 for t in trace[:2]),
                    endpoint_speed=float(np.linalg.norm(values["block_velocity"][-1])))
        save(out/(key+".json"),record);np.savez_compressed(out/(key+".npz"),**values)
        records.append(record)
        for n,v in values.items():arrays[key+"_"+n]=v
        return record,values
    try:
        for case in reg["cases"]:
            case_rows=[]
            for ref in programs():
                row,val=rollout(case,ref["name"],"reference",reference=ref)
                old=case["case_id"]+"_"+ref["name"]+"_bank"
                for n in ("proprio","command","state7","block_velocity","block_angle","block_com","goal_rgb"):
                    np.testing.assert_array_equal(val[n],parent[old+"_"+n])
                np.testing.assert_array_equal(val["prefix_rgb"],parent[old+"_rgb"][:3])
                if row["rgb_hashes"]!=[array_hash(im) for im in parent[old+"_rgb"]]:
                    raise ValueError("T75 reference frame changed")
                case_rows.append(row)
            baseline=case_rows[0]
            ref_prefixes[case["case_id"]]=baseline["key"]
            rng=np.random.Generator(np.random.PCG64(seed(case)))
            mean=np.array(c["initial_mean"]);std=np.full((4,2),c["initial_std"])
            incumbent=None;incumbent_cost=float("inf")
            for iteration in range(c["iterations"]):
                pop=candidates(rng,mean,std,incumbent)
                costs=[];before_mean=mean.copy();before_std=std.copy()
                for j,p in enumerate(pop):
                    row,val=rollout(case,f"i{iteration:02d}_p{j:02d}","proposal",plan=expand(p,case["matched_angle"]))
                    case_rows.append(row);costs.append(row["metrics"]["cost"])
                    for n in ("state7","proprio","block_velocity","block_angular_velocity","block_angle","block_com"):
                        np.testing.assert_array_equal(val[n][:3],arrays[baseline["key"]+"_"+n][:3])
                    np.testing.assert_array_equal(val["prefix_rgb"],arrays[baseline["key"]+"_prefix_rgb"])
                mean,std,index=update(pop,costs)
                if costs[index]<incumbent_cost:
                    incumbent=pop[index].copy();incumbent_cost=costs[index]
                searches.append(dict(case_id=case["case_id"],iteration=iteration,seed=seed(case),
                    mean_before=before_mean.tolist(),std_before=before_std.tolist(),
                    parameters=pop.tolist(),costs=costs,mean_after=mean.tolist(),std_after=std.tolist(),
                    incumbent=incumbent.tolist(),incumbent_cost=incumbent_cost))
                print(json.dumps(dict(case_id=case["case_id"],iteration=iteration,
                    search_best_cost=incumbent_cost,
                    successful_so_far=sum(x["metrics"]["success"] for x in case_rows))),flush=True)
            best=min(case_rows,key=lambda x:x["metrics"]["cost"])
            replay,val=rollout(case,"selected_replay","replay",plan=arrays[best["key"]+"_command"])
            for n in val:np.testing.assert_array_equal(val[n],arrays[best["key"]+"_"+n])
            for n in ("metrics","reset","trace","rgb_hashes","first_contact_action","endpoint_speed"):
                if replay[n]!=best[n]:raise ValueError("selected full reset replay diverged: "+n)
            hold=baseline["metrics"]["cost"]
            competent=bool(best["metrics"]["success"] and hold>0 and best["metrics"]["cost"]<=.8*hold)
            selected=dict(case_id=case["case_id"],selected_key=best["key"],kind=best["kind"],
                metrics=best["metrics"],hold_cost=hold,competent=competent,
                successful_proposals=sum(x["metrics"]["success"] for x in case_rows if x["kind"]=="proposal"),
                endpoint_speed=best["endpoint_speed"],replay_exact=True)
            selections.append(selected);print(json.dumps(selected),flush=True)
        pairs=[]
        for ca,cb in zip(reg["cases"][::2],reg["cases"][1::2]):
            ka,kb=ref_prefixes[ca["case_id"]],ref_prefixes[cb["case_id"]]
            packet=all(np.array_equal(arrays[ka+"_"+n][t],arrays[kb+"_"+n][t])
                for n,t in (("prefix_rgb",2),("proprio",2),("command",1)))
            packet=packet and np.array_equal(arrays[ka+"_goal_rgb"],arrays[kb+"_goal_rgb"])
            delta=float(np.max(abs(arrays[ka+"_state7"][2,2:5]-arrays[kb+"_state7"][2,2:5])))
            contacts=all(row["prefix_contact_free"] for row in records if row["case_id"] in (ca["case_id"],cb["case_id"]))
            pairs.append(dict(family_id=ca["family_id"],last_packet_exact=packet,
                max_last_pose_delta=delta,prefix_contact_free=contacts,qualified=packet and contacts and delta<1e-9))
        result=dict(schema="aistheion.native-shooting-result.v1",unit="T76",registration_sha256=reg["_hash"],
            source=env.base.source_evidence,contract=env.contract,records=records,searches=searches,
            selected=selections,pairs=pairs,competent_cases=sum(x["competent"] for x in selections),
            successful_cases=sum(x["metrics"]["success"] for x in selections),
            native_reference_qualified=all(x["competent"] for x in selections) and all(p["qualified"] for p in pairs),
            scientific_admission=False,deployable_policy_evaluated=False,training_updates=0,
            study_family_payloads_opened=0,t75_reference_trials_exact=56,full_reset_selected_replays=8,
            native_actions=24*len(records))
        np.savez_compressed(out/"arrays.npz",**arrays);save(out/"result.json",result)
        print(json.dumps({k:result[k] for k in ("competent_cases","successful_cases","native_reference_qualified","native_actions")}),flush=True)
    finally:env.close();parent.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("registration","output","ledger"):ap.add_argument("--"+name,type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration)
    if reg["unit"]!="T76" or reg["registered_unix"]>=time.time():raise ValueError("prior T76 registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned source/evidence changed: "+p)
    if reg["cases"]!=contract()["cases"]:raise ValueError("registered cases changed")
    reg["_hash"]=sha(args.registration);args.output.mkdir(parents=True,exist_ok=False)
    budget=Budget(args.ledger,reg["_hash"],validate_contract(read(ROOT/reg["config"]))["budget"])
    budget.data["runs"].append(dict(output=args.output.name,status="started"));budget.flush()
    try:
        run(reg,args.output,budget);budget.check();budget.data["runs"][-1]["status"]="complete"
    except Exception as exc:
        budget.data["runs"][-1]["status"]="failed";save(args.output/"failure.json",dict(type=type(exc).__name__,message=str(exc)));raise
    finally:budget.flush()


if __name__=="__main__":main()
