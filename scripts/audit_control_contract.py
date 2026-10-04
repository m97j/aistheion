"""Analyze existing T76 traces without native execution or model imports."""
from pathlib import Path
import argparse,json,hashlib,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from aistheion.diagnostics.control_contract_audit import trace_metrics,motion_geometry,search_metrics
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run(plan):
    for p,h in plan["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("source/evidence changed: "+p)
    parent=ROOT/plan["parent"];r=read(parent/"run_v1/result.json")
    cases={c["case_id"]:c for c in read(parent/"registration_v1.json")["cases"]}
    arrays=np.load(parent/"run_v1/arrays.npz",allow_pickle=False)
    selected={s["selected_key"] for s in r["selected"]};rows=[];seen={}
    for record in r["records"]:
        if record["kind"]=="replay":continue
        k=record["key"];c=cases[record["case_id"]]
        u=arrays[k+"_command"];prop=arrays[k+"_proprio"];vel=arrays[k+"_block_velocity"]
        omega=arrays[k+"_block_angular_velocity"]
        metrics=trace_metrics(prop,u,vel,omega,[t["contacts"] for t in record["trace"]])
        metrics["command_sha256"]=hashlib.sha256(u.tobytes()).hexdigest()
        seen.setdefault(c["case_id"],set()).add(metrics["command_sha256"])
        row=dict(key=k,case_id=c["case_id"],motion_kind=c["kind"],cohort=record["kind"],
                 selected=k in selected,success=record["metrics"]["success"],
                 endpoint=record["metrics"],**metrics)
        if k in selected:
            row["motion_geometry"]=motion_geometry(c,arrays[k+"_block_com"][2],vel[2],vel[-1])
            first=metrics["first_contact_action"]
            if first is not None:
                state=arrays[k+"_state7"][first];theta=state[4]
                R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
                row["agent_center_local_before_first_contact"]=(R.T@(prop[first,:2]-state[2:4])).tolist()
        rows.append(row)
    summaries=[]
    for case in cases.values():
        cohort=[x for x in rows if x["case_id"]==case["case_id"]]
        props=[x for x in cohort if x["cohort"]=="proposal"]
        ss=[x for x in r["searches"] if x["case_id"]==case["case_id"]]
        timing=lambda x:"none" if x["first_contact_action"] is None else "pre_gap" if x["first_contact_action"]<3 else "gap" if x["first_contact_action"]<7 else "reveal_or_later"
        summaries.append(dict(case_id=case["case_id"],kind=case["kind"],
            proposals=len(props),unique_all_command_sequences=len(seen[case["case_id"]]),
            unique_proposal_commands=len({x["command_sha256"] for x in props}),
            success_count=sum(x["success"] for x in props),
            contact_timing={s:sum(timing(x)==s for x in props) for s in ("none","pre_gap","gap","reveal_or_later")},
            speed_decrease_trials=sum(x["speed_decrease_actions"]>0 for x in props),
            saturated_world_components=sum(x["saturated_world_components"] for x in props),
            world_command_components=sum(x["command_components"] for x in props),
            pd_max_error=max(x["pd_max_error"] for x in cohort),
            search=search_metrics(ss)))
    result=dict(schema="aistheion.control-contract-audit.v1",unit="T77",
        analysis="post-outcome descriptive audit; no new task scores",
        parent_registration_sha256=r["registration_sha256"],cohort_rows=len(rows),
        proposal_count=sum(x["cohort"]=="proposal" for x in rows),
        reference_count=sum(x["cohort"]=="reference" for x in rows),
        replay_rows_excluded=8,rows=rows,cases=summaries,
        selected=[x for x in rows if x["selected"]],
        pd_max_error=max(x["pd_max_error"] for x in rows),
        pd_equations_match=all(x["pd_max_error"]<=1e-8 for x in rows),
        ideal_float64_pd_max_error=max(x["ideal_float64_pd_max_error"] for x in rows),
        nominal_vs_native_target_max_error=max(x["nominal_vs_native_target_max_error"] for x in rows),
        historical_contact_normals_available=False,historical_contact_impulses_available=False,
        physics_steps=0,environment_resets=0,training_updates=0,scientific_admission=False)
    arrays.close();return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--plan",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();result=run(read(a.plan))
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","cases","selected")}))
    print(json.dumps(result["cases"]))
    print(json.dumps(result["selected"]))
