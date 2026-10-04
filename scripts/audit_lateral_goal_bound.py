"""Check a necessary lateral-COM condition implied by the existing goal tolerances."""
from pathlib import Path
import argparse,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def run(parent):
    reg=json.loads((parent/"registration_v1.json").read_text())
    result=json.loads((parent/"run_v1/result.json").read_text())
    cases={c["case_id"]:c for c in reg["cases"]}
    arrays=np.load(parent/"run_v1/arrays.npz",allow_pickle=False)
    limit=20.+45.*np.sin(np.pi/9)
    selected={s["selected_key"] for s in result["selected"]}
    rows=[];checked=0;successes=0;violations=0
    for r in result["records"]:
        if r["kind"]=="replay":continue
        k=r["key"];c=cases[r["case_id"]];theta=c["goal_state"][4]
        tangent=np.array([np.cos(theta),np.sin(theta)])
        goalcom=np.array(c["goal_state"][2:4])+45*np.array([-np.sin(theta),np.cos(theta)])
        residual=float((arrays[k+"_block_com"][-1]-goalcom)@tangent)
        outside=bool(abs(residual)>limit+1e-9)
        checked+=1;successes+=r["metrics"]["success"];violations+=outside
        if r["metrics"]["success"] and outside:raise ValueError("goal/CoG geometry contradicts necessary bound")
        if k in selected:
            rows.append(dict(case_id=c["case_id"],kind=c["kind"],goal_lateral_com_error=residual,
                necessary_bound=float(limit),violation=outside,
                minimum_lateral_displacement_correction=max(0.,abs(residual)-limit),
                success=r["metrics"]["success"]))
    return dict(unit="T77",label="derived necessary condition, not a new success criterion or global controllability bound",
        derivation="In goal body coordinates, e_COM,t = e_origin,t - 45*sin(delta_angle). Existing success implies abs(e_origin,t)<=20 and abs(delta_angle)<=pi/9, hence abs(e_COM,t)<=20+45*sin(pi/9).",
        necessary_lateral_com_bound=float(limit),rows_checked=checked,successful_rows=successes,
        rows_outside_bound=violations,successes_outside_bound=0,selected=rows,
        physics_steps=0)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--parent",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();r=run(a.parent)
    with a.output.open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps(r))
