"""Independent finite-difference and frame audit of stored T80 analysis."""
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def verify(plan_path,analysis_path,repeat_path):
    plan=read(plan_path);analysis=read(analysis_path)
    assert analysis_path.read_bytes()==repeat_path.read_bytes()
    for name,h in plan["pins"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    max_wrench,max_telescoping,max_point,max_component=0.,0.,0.,0.
    controls,substeps,points=0,0,0
    parent=ROOT/plan["parent"]/plan["primary"]
    assert len(analysis["trials"])==80
    for trial in analysis["trials"]:
        key=trial["summary"]["key"];record=read(parent/(key+".json"))
        assert trial["summary"]["final_metrics"]==record["metrics"]
        for row in trial["controls"]:
            tick=row["tick"];first=record["telemetry"][tick];last=record["telemetry"][tick+1]
            dv=np.zeros(2);dw=0.
            for sub in record["substeps"][tick*10:(tick+1)*10]:
                dv+=np.array(sub["after"]["block_velocity"])-sub["before"]["block_velocity"]
                dw+=sub["after"]["block_omega"]-sub["before"]["block_omega"]
                substeps+=1
            direct=np.array(last["block_velocity"])-first["block_velocity"]
            max_telescoping=max(max_telescoping,float(np.max(abs(dv-direct))),
                abs(dw-(last["block_angular_velocity"]-first["block_angular_velocity"])))
            angle=first["block_angle_unwrapped"];co,si=math.cos(angle),math.sin(angle)
            observed=[(co*dv[0]+si*dv[1])*10,(-si*dv[0]+co*dv[1])*10,dw*3000*10/45]
            max_wrench=max(max_wrench,float(np.max(abs(np.array(observed)-row["actual_wrench"]))))
            decision=record["decisions"][tick]
            if row["mode"] in ("hold","recorded_donor","shared_prefix"):
                assert row["projected_wrench"] is None and row["desired_wrench"] is None
            if row["projected_wrench"] is not None:
                projected=np.array(row["projected_wrench"])
                actual=np.array(row["actual_wrench"])
                assert abs(float(np.sqrt(np.sum((actual-projected)**2)))-row["realization_error"])<1e-8
            if row["push_components"]:
                component=row["push_components"]
                raw=np.array(component["surface"])+component["impulse"]+component["correction"]
                scaled=raw*min(1.,140/max(1e-12,float(np.linalg.norm(raw))))
                max_component=max(max_component,float(np.max(abs(scaled-decision["desired_agent_velocity"]))))
                assert component["correction_dominates"]==bool(np.linalg.norm(component["correction"])>np.linalg.norm(component["impulse"]))
            assert abs(row["cost_change"]-(row["cost_after"]-row["cost_before"]))<1e-12
            controls+=1
        grouped={}
        for item in trial["contacts"]:
            grouped.setdefault((item["tick"],item["substep"]),[]).append(item)
        for key2,items in grouped.items():
            tick,substep=key2
            after=record["substeps"][tick*10+substep-1]["after"]
            co,si=math.cos(after["block_angle"]),math.sin(after["block_angle"])
            original=[]
            for e in record["events"]:
                if e["agent_block"] and (e["tick"],e["substep"])==key2:
                    field="a" if e["bodies"][0]=="block" else "b"
                    original.extend(p[field] for p in e["points"])
            assert len(original)==len(items)
            for item,world in zip(items,original):
                x,y=item["local_point"];ox,oy=after["block_position"]
                restored=np.array([ox+co*x-si*y,oy+si*x+co*y])
                max_point=max(max_point,float(np.max(abs(restored-world))))
                points+=1
    assert controls==1920 and substeps==19200
    assert max(max_wrench,max_telescoping,max_point,max_component)<1e-8
    assert analysis["new_space_steps"]==0 and not analysis["raw_impulse_assigned_to_body"]
    return dict(unit="T80",audit_pass=True,plan_pins_verified=len(plan["pins"]),offline_json_exact=True,
        controls=controls,substeps=substeps,points=points,
        max_wrench_error=max_wrench,max_substep_telescoping_error=max_telescoping,
        max_point_roundtrip_error=max_point,max_command_component_error=max_component,
        new_native_steps=0,scientific_admission=False)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","analysis","repeat","output"):
        ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args();result=verify(a.plan,a.analysis,a.repeat)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps(result),flush=True)
