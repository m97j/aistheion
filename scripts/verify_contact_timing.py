"""Independent scalar audit of T82 geometry, event timing and source coverage."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
VERTICES=[(-60,0),(60,0),(60,30),(15,30),(15,120),(-15,120),(-15,30),(-60,30)]


def read(p): return json.loads(p.read_text(encoding="utf-8"))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def frame(point,angle,origin):
    c,s=math.cos(angle),math.sin(angle)
    x,y=point[0]-origin[0],point[1]-origin[1]
    return (c*x+s*y,-s*x+c*y)


def independent_geometry(agent,av,origin,angle,bv,omega,identity):
    a,b=VERTICES[identity//3],VERTICES[(identity//3+1)%8]
    ex,ey=b[0]-a[0],b[1]-a[1]
    length=math.hypot(ex,ey);tx,ty=ex/length,ey/length
    nx,ny=-ty,tx
    f=(identity%3+1)/4
    px,py=a[0]+f*ex,a[1]+f*ey
    qx,qy=frame(agent,angle,origin)
    t=((qx-a[0])*ex+(qy-a[1])*ey)/length**2
    z=max(0,min(1,t));zx,zy=a[0]+z*ex,a[1]+z*ey
    c,s=math.cos(angle),math.sin(angle)
    lx,ly=c*px-s*(py-45),s*px+c*(py-45)
    vx,vy=av[0]-bv[0]+omega*ly,av[1]-bv[1]-omega*lx
    return dict(local_agent=[qx,qy],finite_gap=math.hypot(qx-zx,qy-zy)-15,
        signed_gap=-(qx-px)*nx-(qy-py)*ny-15,tangent_offset=(qx-px)*tx+(qy-py)*ty,
        edge_fraction=t,closing_speed=vx*(c*nx-s*ny)+vy*(s*nx+c*ny),
        tangential_speed=vx*(c*tx-s*ty)+vy*(s*tx+c*ty))


def verify(plan_path,analysis_path,repeat_path,manifest_path):
    plan=read(plan_path);out=read(analysis_path);manifest=read(manifest_path)
    for name,h in {**plan["pins"],**manifest["pins"]}.items(): assert sha(ROOT/name)==h,name
    assert analysis_path.read_bytes()==repeat_path.read_bytes()
    assert out["plan_sha256"]==sha(plan_path)
    assert out["traces"]==64 and out["controls"]==1536
    sources={x["name"]:ROOT/x["path"] for x in plan["cohorts"]}
    coverage=set();groups={};max_error=0.;geometries=0;events_total=0;point_total=0
    def compare(g,h):
        nonlocal max_error,geometries
        for name in g:
            for x,y in zip(np.atleast_1d(g[name]),np.atleast_1d(h[name])):
                err=abs(x-y);max_error=max(max_error,float(err))
                assert err<1e-9,(name,x,y)
        geometries+=1
    for trial in out["trials"]:
        cohort,key=trial["cohort"],trial["key"]
        assert (cohort,key) not in coverage
        coverage.add((cohort,key))
        source=sources[cohort]/"run_v1"/(key+".json")
        rec=read(source)
        assert source.read_bytes()==(sources[cohort]/"run_v1_repeat"/source.name).read_bytes()
        assert trial["metrics"]==rec["metrics"]
        assert rec["arm"] in ("immediate","delayed")
        with np.load(source.with_suffix(".npz")) as data:
            assert len(trial["controls"])==24
            count=groups.setdefault((cohort,rec["friction"],rec["arm"]),Counter())
            count["traces"]+=1
            for tick,row in enumerate(trial["controls"]):
                dec=rec["decisions"][tick]
                assert row["tick"]==tick and row["mode"]==dec["mode"]
                events=[e for e in rec["events"] if e["tick"]==tick and e["agent_block"]]
                events_total+=len(events)
                occupied=sorted(set(e["substep"] for e in events))
                w=row["window"]
                assert w["occupied"]==occupied
                assert w["occupied_steps"]==len(occupied)
                assert w["sampled_seconds"]==.01*len(occupied)
                assert w["first"]==(min(occupied) if occupied else None)
                assert w["last"]==(max(occupied) if occupied else None)
                segments=sum(s-1 not in occupied for s in occupied)
                assert w["segments"]==segments
                impulses=[e for e in events if math.hypot(*e["impulse"])>1e-12]
                assert w["first_impulse"]==(min(e["substep"] for e in impulses) if impulses else None)
                assert abs(w["impulse_norm_sum"]-sum(math.hypot(*e["impulse"]) for e in events))<1e-9
                prev=any(e["agent_block"] and e["tick"]==tick-1 and e["substep"]==10 for e in rec["events"])
                assert row["previous_final_contact"]==prev
                identity=dec.get("contact_id")
                assert row["selected_contact_id"]==identity
                if identity is None:
                    assert row["geometry"] is None
                    continue
                s=rec["telemetry"][tick];p=data["proprio"][tick]
                g=independent_geometry(p[:2],p[2:],s["state7"][2:4],s["block_angle_unwrapped"],
                    s["block_velocity"],s["block_angular_velocity"],identity)
                compare(g,row["geometry"])
                near=g["finite_gap"]<=1e-6
                category=("near_contact" if near else ("far_contact_substep1" if occupied[0]==1 else "far_later_contact")) if occupied else ("near_no_contact" if near else "far_no_contact")
                assert category==row["proximity_class"]
                assert len(row["substeps"])==10
                for j,item in enumerate(row["substeps"]):
                    raw=rec["substeps"][10*tick+j]
                    assert item["substep"]==j+1
                    assert raw["tick"]==tick and raw["substep"]==j+1
                    assert item["contact"]==bool(j+1 in occupied)
                    assert abs(item["impulse_norm_sum"]-sum(math.hypot(*e["impulse"]) for e in events if e["substep"]==j+1))<1e-9
                    for phase in ("before","after"):
                        q=raw[phase]
                        compare(independent_geometry(q["agent_position"],q["agent_velocity"],
                            q["block_position"],q["block_angle"],q["block_velocity"],q["block_omega"],identity),item[phase])
                distances=[];offsets=[]
                a,b=VERTICES[identity//3],VERTICES[(identity//3+1)%8]
                vx,vy=b[0]-a[0],b[1]-a[1]
                f=(identity%3+1)/4;point=(a[0]+f*vx,a[1]+f*vy)
                for event in events:
                    after=rec["substeps"][10*tick+event["substep"]-1]["after"]
                    for pnt in event["points"]:
                        x,y=frame(pnt["a" if event["bodies"][0]=="block" else "b"],after["block_angle"],after["block_position"])
                        z=max(0,min(1,((x-a[0])*vx+(y-a[1])*vy)/(vx*vx+vy*vy)))
                        distances.append(math.hypot(x-a[0]-z*vx,y-a[1]-z*vy))
                        offsets.append(math.hypot(x-point[0],y-point[1]));point_total+=1
                for values,name in [(distances,"actual_selected_edge_distance"),(offsets,"actual_selected_point_distance")]:
                    stats=row[name];assert stats["count"]==len(values)
                    if values:
                        assert abs(stats["max"]-max(values))<1e-9
                        assert abs(stats["mean"]-sum(values)/len(values))<1e-9
                if row["mode"]=="push":
                    ex=row["exposure"];meta=dec.get("correction_control")
                    assert ex["geometric_gate"]==near
                    assert ex["actual_gate"]==bool(meta and meta["gate_active"])
                    # Independent selected-point correction and impulse components.
                    cn=math.hypot(g["tangent_offset"],g["signed_gap"])/.15
                    assert abs(cn-ex["correction_norm"])<1e-9
                    assert abs(ex["correction_normal"]-g["signed_gap"]/.15)<1e-9
                    fn,ft=dec["force_coefficients"]
                    length=math.hypot(vx,vy);nx,ny=-vy/length,vx/length
                    fx,fy=nx*fn+vx/length*ft,ny*fn+vy/length*ft
                    torque=point[0]*fy-(point[1]-45)*fx
                    dx=.1*(fx-torque/3000*(point[1]-45))
                    dy=.1*(fy+torque/3000*point[0])
                    dn=math.hypot(dx,dy)
                    assert abs(dn-ex["impulse_norm"])<1e-9
                    assert ex["needs_cap"]==(cn>.5*dn+1e-10)
                    reduced=bool(meta and math.hypot(*meta["applied"])<cn-1e-10)
                    assert reduced==ex["reduced"]
                    count["pushes"]+=1;count[category]+=1
                    count["needs_cap"]+=ex["needs_cap"];count["reduced"]+=reduced
                    count["gate_misses_with_contact"]+=bool(not near and occupied)
                    count["boundary_contact_outside_gate"]+=bool(not near and prev and occupied and occupied[0]==1)
                    count["occupied_steps"]+=len(occupied)
    assert len(coverage)==64
    for g in out["groups"]:
        c=groups[(g["cohort"],g["friction"],g["arm"])]
        for key in ("traces","pushes","needs_cap","reduced","gate_misses_with_contact","boundary_contact_outside_gate","occupied_steps"):
            assert g[key]==c[key],(key,g,c)
        assert all(g["classes"][k]==c[k] for k in g["classes"])
    assert not any(n=="pymunk" or n.startswith("stable_worldmodel.envs") for n in sys.modules)
    return dict(unit="T82",audit_pass=True,pins_verified=len(plan["pins"]),
        source_pins_verified=len(manifest["pins"]),traces=64,controls=1536,
        independent_geometry_checks=geometries,max_geometry_error=max_error,
        contact_events_checked=events_total,manifold_points_checked=point_total,
        analysis_processes_byte_exact=True,new_native_actions=0,new_space_steps=0,
        scientific_admission=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","analysis","repeat","manifest","output"): ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args();result=verify(a.plan,a.analysis,a.repeat,a.manifest)
    with a.output.open("x",encoding="utf-8") as f: json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps(result))
