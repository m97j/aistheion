"""Offline independent numeric and replay audit of T83; never executes physics."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from pymunk import Vec2d
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"));sys.path.insert(0,str(ROOT/"src"))
from validate_task_admission import read,sha,save
from aistheion.control.contact_feedback import ContactFeedback
from aistheion.control.tangential_correction import TangentialCorrection
from verify_tangential_components import audit_components,verify_pair_flags


def verify(registration,primary,repeat,ledger_path):
    reg=read(registration);c=read(ROOT/reg["config"])
    for name,digest in reg["pins"].items():
        assert sha(ROOT/name)==digest,name
    assert {p.name for p in primary.iterdir()}=={p.name for p in repeat.iterdir()}
    for p in primary.glob("*.json"):
        assert p.read_bytes()==(repeat/p.name).read_bytes(),p.name
    actions,substeps,contact_events,feedback_actions=0,0,0,0
    max_pd,max_target=0.,0.
    records,arrays={},{}
    for p in sorted(primary.glob("*.npz")):
        with np.load(p) as a,np.load(repeat/p.name) as b:
            assert set(a.files)==set(b.files)
            for field in a.files:
                np.testing.assert_array_equal(a[field],b[field])
            data={k:a[k].copy() for k in a.files}
        record=read(p.with_suffix(".json"));case=record["case"];key=record["key"]
        records[key],arrays[key]=record,data
        assert data["commands"].shape==(24,2)
        assert data["commands"].dtype==np.float32 and abs(data["commands"]).max()<=.40000001
        np.testing.assert_array_equal(data["commands"][:2],0)
        expected=data["rgb"].copy();expected[3:7]=0
        np.testing.assert_array_equal(data["inputs"],expected)
        assert record["reset"]["additional_initialization_physics_steps"]==0
        assert record["material"]["additional_initialization_physics_steps"]==0
        shape_materials={s["id"]:s for s in record["material"]["after"]}
        for row in shape_materials.values():
            assert row["friction"]==(0 if row["body"]=="wall" else record["friction"])
        state=np.array(record["telemetry"][-1]["state7"]);goal=np.array(case["goal_state"])
        distance=float(np.linalg.norm(state[2:4]-goal[2:4]))
        angle=float(abs(np.arctan2(np.sin(state[4]-goal[4]),np.cos(state[4]-goal[4]))))
        assert abs(distance-record["metrics"]["distance"])<1e-10
        assert abs(angle-record["metrics"]["angle"])<1e-10
        assert record["metrics"]["success"]==bool(distance<=20 and angle<=np.pi/9)
        assert abs(record["metrics"]["cost"]-np.sqrt(distance**2+(45*angle)**2))<1e-9
        controller=(ContactFeedback if record["arm"]=="baseline" else TangentialCorrection)(record["friction"],access="evaluator_only")
        pos,vel=Vec2d(*map(float,data["proprio"][0,:2])),Vec2d(*map(float,data["proprio"][0,2:]))
        assert len(record["substeps"])==240
        for tick,command in enumerate(data["commands"]):
            if record["arm"] in ("immediate","delayed","hold","baseline"):
                if record["arm"]=="hold" or (record["arm"]=="delayed" and tick<7):
                    predicted=np.zeros(2,np.float32)
                else:
                    predicted,decision=controller.command(data["proprio"][tick],record["telemetry"][tick],case["goal_state"],tick,access="evaluator_only")
                    assert decision==record["decisions"][tick]
                    feedback_actions+=1
                np.testing.assert_array_equal(command,predicted)
            target=pos+command*100
            assert list(target)==record["native_targets"][tick]
            nominal=data["proprio"][tick,:2]+command*100
            np.testing.assert_array_equal(nominal,record["nominal_targets"][tick])
            max_target=max(max_target,float(np.max(abs(nominal-target))))
            for sub in range(10):
                vel=Vec2d(*map(float,vel+(100*(target-pos)+20*(Vec2d(0,0)-vel))*.01))
                pos=pos+vel*.01
                step=record["substeps"][10*tick+sub]
                assert step["tick"]==tick and step["substep"]==sub+1
                assert step["time_after"]==(10*tick+sub+1)*.01
                observed=step["after"]["agent_position"]+step["after"]["agent_velocity"]
                max_pd=max(max_pd,float(np.max(abs(np.array([*pos,*vel])-observed))))
                selected=record["events"][step["event_start"]:step["event_end"]]
                assert all(e["tick"]==tick and e["substep"]==sub+1 for e in selected)
                substeps+=1
            np.testing.assert_allclose([*pos,*vel],data["proprio"][tick+1],atol=1e-8,rtol=0)
            count=sum(len(e["points"]) for e in record["events"] if e["tick"]==tick)
            assert count==record["trace"][tick]["contact_points"]
            actions+=1
        for event in record["events"]:
            n=np.array(event["normal"]);j=np.array(event["impulse"]);mu=event["arbiter_friction"]
            assert event["bodies"]==[shape_materials[s]["body"] for s in event["shapes"]]
            assert event["shape_friction"]==[shape_materials[s]["friction"] for s in event["shapes"]]
            assert mu==event["shape_friction"][0]*event["shape_friction"][1]
            assert abs(np.linalg.norm(n)-1)<1e-6
            jn=abs(float(n@j));jt=abs(float(n[0]*j[1]-n[1]*j[0]))
            assert jt<=mu*jn+1e-7+1e-6*jn
            contact_events+=1
    report=read(primary/"result.json")
    own_replays,common_equal,paired_packets=0,0,0
    competence={}
    for mu in c["materials"]:
        competent=0
        for minus,plus in zip(c["cases"][::2],c["cases"][1::2]):
            keys=[f"m{int(mu)}_{case['case_id']}" for case in (minus,plus)]
            own=[records[k+"_immediate"] for k in keys]
            a,b=[arrays[k+"_immediate"] for k in keys]
            for field in ("rgb","proprio"):
                np.testing.assert_array_equal(a[field][2],b[field][2])
            np.testing.assert_array_equal(a["goal_rgb"],b["goal_rgb"])
            assert not np.array_equal(a["rgb"][:2],b["rgb"][:2])
            assert all(not any(e["tick"]<2 for e in r["events"]) for r in own)
            paired_packets+=1
            for k,r in zip(keys,own):
                hold=records[k+"_hold"]["metrics"]["cost"]
                competent+=int(r["metrics"]["success"] and hold>0 and r["metrics"]["cost"]<=.8*hold)
                for arm in ("delayed","hold"):
                    for field in ("rgb","proprio"):
                        np.testing.assert_array_equal(arrays[k+"_"+arm][field][:3],arrays[k+"_immediate"][field][:3])
            pair_report=next(p for p in report["pairs"] if p["friction"]==mu and p["family_id"]==minus["family_id"])
            for donor,k in enumerate(keys):
                original=arrays[k+"_immediate"]
                same=arrays[k+f"_donor{donor}"]
                for field in original:
                    np.testing.assert_array_equal(original[field],same[field])
                own_replays+=1
                for target_index,target in enumerate(keys):
                    candidate=arrays[target+f"_donor{donor}"]
                    np.testing.assert_array_equal(candidate["commands"],original["commands"])
                    cost=records[target+f"_donor{donor}"]["metrics"]["cost"]
                    assert cost==pair_report["common_costs"][target_index][donor]
                    common_equal+=1
        competence[str(int(mu))]=competent
    for case in c["cases"]:
        a,b=[arrays[f"m{int(mu)}_{case['case_id']}_immediate"] for mu in c["materials"]]
        for field in ("rgb","proprio"):
            np.testing.assert_array_equal(a[field][0],b[field][0])
        np.testing.assert_array_equal(a["goal_rgb"],b["goal_rgb"])
    assert competence==report["competence_by_material"]
    ledger=read(ledger_path)
    assert actions==2304 and ledger["attempts"]==4608 and ledger["full_resets"]==192
    assert len(ledger["runs"])==2 and all(r["status"]=="complete" for r in ledger["runs"])
    assert ledger["seconds"]<900
    assert report["engineering_integrity"] and not report["scientific_admission"]
    baseline_count=0
    for key,record in records.items():
        if record["arm"]!="baseline":
            continue
        prior_key=key.removesuffix("_baseline")+"_immediate"
        old=read(ROOT/c["baseline_archive"]/(prior_key+".json"))
        from validate_contact_feedback import PHYSICAL
        assert all(record[k]==old[k] for k in (*PHYSICAL,"decisions")),key
        with np.load(ROOT/c["baseline_archive"]/(prior_key+".npz")) as prior:
            assert set(prior.files)==set(arrays[key])
            for field in prior.files:
                np.testing.assert_array_equal(prior[field],arrays[key][field])
        baseline_count+=1
    assert baseline_count==16
    verify_pair_flags(report,records)
    mechanisms=audit_components(records,arrays)
    return dict(unit="T83",baseline_archive_exact=baseline_count,mechanisms=mechanisms,audit_pass=True,pins_verified=len(reg["pins"]),process_json_arrays_exact=True,
        rollouts_audited=len(records),actions_audited=actions,independent_pd_substeps=substeps,
        contact_events_audited=contact_events,feedback_actions_recomputed=feedback_actions,
        max_pd_error=max_pd,max_nominal_native_target_difference=max_target,
        full_reset_own_donor_replays=own_replays,common_command_executions=common_equal,
        matched_pairs=paired_packets,competence_by_material=competence,
        new_native_steps=0,scientific_admission=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("registration","primary","repeat","ledger","output"):
        ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args()
    result=verify(a.registration,a.primary,a.repeat,a.ledger)
    save(a.output,result);print(json.dumps(result),flush=True)
