"""Run the registered T83 privileged feedback and finite common-command screen."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"scripts"))
from validate_task_admission import read,sha,save
from validate_task_information import Budget
from aistheion.environments.dynamic_pusht import InitialMotion,make_dynamic_pusht
from aistheion.environments.contact_materials import apply_materials,ContactObserver
from aistheion.diagnostics.contact_material_probe import reconstruct_pd,impulse_metrics
from aistheion.diagnostics.contact_action_bank import contact_cases,endpoint_metrics
from aistheion.control.contact_feedback import ContactFeedback
from aistheion.control.tangential_correction import TangentialCorrection

PHYSICAL=("case","friction","reset","material","telemetry","trace","events","substeps",
          "pd_max_error","native_targets","nominal_targets","metrics","actions","full_horizon")


def summarize_pairs(c,records,values):
    pairs=[]
    for mu in c["materials"]:
        for minus,plus in zip(c["cases"][::2],c["cases"][1::2]):
            cases=(minus,plus)
            keys=[f"m{int(mu)}_{case['case_id']}" for case in cases]
            own=[records[k+"_immediate"] for k in keys]
            immediate=np.array([r["metrics"]["cost"] for r in own])
            holds=np.array([records[k+"_hold"]["metrics"]["cost"] for k in keys])
            delays=np.array([records[k+"_delayed"]["metrics"]["cost"] for k in keys])
            success=[r["metrics"]["success"] for r in own]
            competent=[bool(s and h>0 and x<=.8*h and r["full_horizon"]) for s,h,x,r in zip(success,holds,immediate,own)]
            common=np.array([[records[k+f"_donor{d}"]["metrics"]["cost"] for d in range(2)] for k in keys])
            common_success=np.array([[records[k+f"_donor{d}"]["metrics"]["success"] for d in range(2)] for k in keys])
            excess=common-immediate[:,None]
            selected=int(np.argmin(np.max(excess,axis=0)))
            a,b=[values[k+"_immediate"] for k in keys]
            matched=all(np.array_equal(a[field][2],b[field][2]) for field in ("rgb","proprio"))
            matched=matched and np.array_equal(a["goal_rgb"],b["goal_rgb"])
            different=not np.array_equal(a["rgb"][:2],b["rgb"][:2])
            pose_delta=float(np.max(abs(np.array(own[0]["telemetry"][2]["state7"])[2:5]-np.array(own[1]["telemetry"][2]["state7"])[2:5])))
            contact_free=all(not any(e["tick"]<2 for e in r["events"]) for r in own)
            wait_success=[records[k+"_delayed"]["metrics"]["success"] for k in keys]
            common_ok=any(bool(np.all(common_success[:,d]) and np.all(excess[:,d]<=5)) for d in range(2))
            wait_ok=bool(all(wait_success) and np.all(delays-immediate<=5))
            pairs.append(dict(friction=mu,family_id=minus["family_id"],
                exact_last_packet=bool(matched),earlier_images_differ=different,
                last_pose_max_difference=pose_delta,prefix_contact_free=contact_free,
                matched=bool(matched and different and pose_delta<1e-9 and contact_free),
                immediate_costs=immediate.tolist(),immediate_success=success,immediate_competent=competent,
                hold_costs=holds.tolist(),delayed_costs=delays.tolist(),delayed_success=wait_success,
                common_costs=common.tolist(),common_success=common_success.tolist(),
                common_excess_over_immediate=excess.tolist(),common_minimax_donor=selected,
                common_minimax_max_excess=float(np.max(excess[:,selected])),
                bounded_common_comparable=common_ok,delayed_privileged_comparable=wait_ok,
                finite_screen=bool(all(competent) and matched and different and pose_delta<1e-9 and contact_free and not common_ok and not wait_ok),
                scientific_admission=False))
    return pairs


def run(reg,out,budget):
    c=read(ROOT/reg["config"])
    if c["unit"]!="T83" or c["cases"]!=contact_cases():
        raise ValueError("registered T83 case contract changed")
    env=make_dynamic_pusht(horizon=24,resolution=96,action_mode="reject")
    records,values={},{}
    checks=read(ROOT/"configs/evaluation/contact_material_probe_v2.json")["numeric_checks"]

    def rollout(case,mu,arm,commands=None):
        budget.check()
        if budget.data.get("full_resets",0)>=c["budget"]["full_resets"]:
            raise RuntimeError("reset allowance exhausted")
        budget.data["full_resets"]=budget.data.get("full_resets",0)+1
        budget.flush()
        key=f"m{int(mu)}_{case['case_id']}_{arm}"
        actor,goal=env.reset(seed=case["seed"],episode_id="T83-"+key,
            state=np.array(case["state"]),goal_state=np.array(case["goal_state"]),
            motion=InitialMotion(tuple(case["block_velocity"]),case["block_angular_velocity"],1.),
            access="evaluator_only")
        material=apply_materials(env,mu)
        polygons=[r["geometry"]["vertices"] for r in material["after"] if r["body"]=="block"]
        expected=[sorted([[-60.,0.],[60.,0.],[60.,30.],[-60.,30.]]),
                  sorted([[-15.,30.],[15.,30.],[15.,120.],[-15.,120.]])]
        if sorted(polygons)!=sorted(expected):
            raise ValueError("controller geometry does not match native shapes")
        observer=ContactObserver(env.base.env)
        controller=(ContactFeedback if arm=="baseline" else TangentialCorrection)(mu,access="evaluator_only")
        images,props,telemetry=[actor.rgb.copy()],[actor.proprio.copy()],[env.evaluator_state(access="evaluator_only")]
        applied,trace,decisions=[],[],[]
        try:
            while not env.ended:
                tick=actor.step_id
                if commands is not None:
                    if tick>=len(commands):
                        raise ValueError("donor ended before receiving case")
                    cmd=commands[tick].copy();decision=dict(mode="recorded_donor",tick=tick)
                elif arm=="hold" or (arm=="delayed" and tick<7):
                    cmd=np.zeros(2,np.float32);decision=dict(mode="hold",tick=tick)
                else:
                    cmd,decision=controller.command(actor.proprio,telemetry[-1],case["goal_state"],tick,access="evaluator_only")
                observer.begin(tick)
                step=budget.step(env,cmd)
                np.testing.assert_array_equal(step.trace["applied_command"],cmd)
                if observer.substep!=10:
                    raise ValueError("incomplete physics control")
                points=sum(len(e["points"]) for e in observer.events if e["tick"]==tick)
                if points!=env.base.env.n_contact_points:
                    raise ValueError("original contact callback count changed")
                trace.append(dict(tick=tick,time_before=step.trace["time_before"],time_after=step.trace["time_after"],
                    nominal_target=step.trace["PD_target_canvas_xy"],contact_points=points,
                    terminated=step.trace["terminated"],truncated=step.trace["truncated"],ending_reason=step.trace["ending_reason"]))
                decisions.append(decision);applied.append(cmd.copy())
                actor=step.actor;images.append(actor.rgb.copy());props.append(actor.proprio.copy())
                telemetry.append(env.evaluator_state(access="evaluator_only"))
            arrays=dict(rgb=np.array(images),proprio=np.array(props),commands=np.array(applied),goal_rgb=goal.rgb.copy())
            arrays["inputs"]=arrays["rgb"].copy();arrays["inputs"][3:7]=0
            predicted,targets,nominal=reconstruct_pd(props[0],arrays["commands"])
            np.testing.assert_array_equal(nominal,np.array([t["nominal_target"] for t in trace]))
            record=dict(key=key,case=case,friction=mu,arm=arm,reset=env.reset_receipt,material=material,
                telemetry=telemetry,trace=trace,decisions=decisions,events=observer.events,substeps=observer.substeps,
                observer_errors=observer.errors,pd_max_error=float(np.max(abs(predicted-np.array(props)))),
                native_targets=targets.tolist(),nominal_targets=nominal.tolist(),
                metrics=endpoint_metrics(telemetry[-1]["state7"],case),actions=len(applied),full_horizon=len(applied)==24,
                impulse_checks=all(all(impulse_metrics(e,checks)[k] for k in ("unit_ok","cone_ok","product_ok","zero_friction_ok")) for e in observer.events))
            save(out/(key+".json"),record);np.savez_compressed(out/(key+".npz"),**arrays)
            records[key],values[key]=record,arrays
            return record,arrays
        except Exception:
            save(out/(key+"_partial.json"),dict(trace=trace,decisions=decisions,telemetry=telemetry,events=observer.events,substeps=observer.substeps,errors=observer.errors))
            raise
        finally:
            observer.close()
    try:
        replays=[]
        for mu in c["materials"]:
            for case in c["cases"]:
                for arm in c["arms"]:
                    rec,_=rollout(case,mu,arm)
                print(json.dumps(dict(friction=mu,case_id=case["case_id"],
                    costs={a:records[f"m{int(mu)}_{case['case_id']}_{a}"]["metrics"] for a in c["arms"]})),flush=True)
            for minus,plus in zip(c["cases"][::2],c["cases"][1::2]):
                pair=(minus,plus)
                for donor_index,donor in enumerate(pair):
                    original_key=f"m{int(mu)}_{donor['case_id']}_immediate"
                    original=records[original_key];donor_arrays=values[original_key]
                    for target in pair:
                        replay,arrays=rollout(target,mu,f"donor{donor_index}",donor_arrays["commands"])
                        np.testing.assert_array_equal(arrays["commands"],donor_arrays["commands"])
                        if target==donor:
                            same_record=all(replay[k]==original[k] for k in PHYSICAL)
                            same_arrays=all(np.array_equal(arrays[k],donor_arrays[k]) for k in arrays)
                            replays.append(dict(key=replay["key"],physical_record_exact=same_record,arrays_exact=same_arrays))

        baseline_replays=[]
        for mu in c["materials"]:
            for case in c["cases"]:
                fresh,data=rollout(case,mu,"baseline")
                key=f"m{int(mu)}_{case['case_id']}_immediate"
                archived=read(ROOT/c["baseline_archive"]/(key+".json"))
                assert all(fresh[k]==archived[k] for k in PHYSICAL),key
                assert fresh["decisions"]==archived["decisions"],key
                with np.load(ROOT/c["baseline_archive"]/(key+".npz")) as old:
                    assert set(old.files)==set(data)
                    for field in old.files:
                        np.testing.assert_array_equal(old[field],data[field])
                baseline_replays.append(key)
        pairs=summarize_pairs(c,records,values)
        reset_pairs=[]
        for case in c["cases"]:
            a,b=[values[f"m{int(mu)}_{case['case_id']}_immediate"] for mu in c["materials"]]
            reset_pairs.append(all(np.array_equal(a[k][0],b[k][0]) for k in ("rgb","proprio")) and np.array_equal(a["goal_rgb"],b["goal_rgb"]))
        integrity=all(r["physical_record_exact"] and r["arrays_exact"] for r in replays)
        integrity=integrity and all(reset_pairs) and all(r["full_horizon"] and r["pd_max_error"]<=1e-8 and r["impulse_checks"] for r in records.values())
        result=dict(unit="T83",registration_sha256=reg["_hash"],source=env.base.source_evidence,
            baseline_replays=baseline_replays,pairs=pairs,replays=replays,reset_material_packets_exact=all(reset_pairs),engineering_integrity=bool(integrity),
            trials=[dict(key=k,friction=r["friction"],case_id=r["case"]["case_id"],arm=r["arm"],
                metrics=r["metrics"],actions=r["actions"],agent_block_events=sum(e["agent_block"] for e in r["events"]),
                wall_events=sum("wall" in e["bodies"] for e in r["events"]),
                modes={mode:sum(d["mode"]==mode for d in r["decisions"]) for mode in sorted(set(d["mode"] for d in r["decisions"]))}) for k,r in records.items()],
            competence_by_material={str(int(mu)):sum(sum(p["immediate_competent"]) for p in pairs if p["friction"]==mu) for mu in c["materials"]},
            rollouts=len(records),actions=sum(r["actions"] for r in records.values()),scientific_admission=False,
            learned_memory_benefit=False,training_updates=0,automatic_material_selection=False)
        save(out/"result.json",result)
        print(json.dumps({k:result[k] for k in ("engineering_integrity","competence_by_material","rollouts","actions")}),flush=True)
    finally:
        env.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("registration","output","ledger"):
        ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args();reg=read(a.registration)
    if reg["unit"]!="T83" or reg["registered_unix"]>=time.time():
        raise ValueError("prior T83 registration required")
    for path,digest in reg["pins"].items():
        if sha(ROOT/path)!=digest:
            raise ValueError("registered source/evidence changed: "+path)
    reg["_hash"]=sha(a.registration)
    c=read(ROOT/reg["config"])
    budget=Budget(a.ledger,reg["_hash"],c["budget"])
    a.output.mkdir(parents=True,exist_ok=False)
    budget.data["runs"].append(dict(output=a.output.name,status="started"));budget.flush()
    try:
        run(reg,a.output,budget);budget.check();budget.data["runs"][-1]["status"]="complete"
    except Exception as exc:
        budget.data["runs"][-1]["status"]="failed"
        save(a.output/"failure.json",dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        budget.flush()


if __name__=="__main__":
    main()
