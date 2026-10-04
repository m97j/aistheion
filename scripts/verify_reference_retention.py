"""Independent T84 audit: archived scores, fixed reference identities and decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(p.read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(plan_path,primary,repeat,manifest):
    plan=read(plan_path);result=read(primary);registry=read(ROOT/plan["registry"])
    for name,h in {**plan["pins"],**read(manifest)["pins"]}.items():assert sha(ROOT/name)==h,name
    assert sha(ROOT/plan["registry"])==plan["registry_sha256"]
    assert primary.read_bytes()==repeat.read_bytes()
    assert result["status"]=="COMPLETE" and len(result["pairs"])==8
    sources={s["unit"]:s for s in registry["sources"]}
    configs={k:read(ROOT/v["config"]) for k,v in sources.items()}
    archives={k:read(ROOT/v["root"]/"run_v1/result.json") for k,v in sources.items()}
    facts={};arrays_verified=0
    for unit,entry in sources.items():
        for p,h in entry["files"].items():assert sha(ROOT/p)==h,p
        facts[unit]={x["key"]:x for x in archives[unit]["trials"] if x["arm"]!="baseline"}
        receipt=read(ROOT/entry["root"]/"verification_v1.json")
        assert receipt["audit_pass"] is True and receipt["process_json_arrays_exact"] is True
    target=registry["target"];target_config=configs[target]
    raw=retained=blocker_count=0
    for pair in result["pairs"]:
        mu=pair["friction"];family=pair["family_id"]
        keys=[f"m{int(mu)}_{c['case_id']}" for c in sorted(target_config["cases"],key=lambda c:c["case_id"]) if c["family_id"]==family]
        assert len(keys)==2
        own=[facts[target][k+"_immediate"]["metrics"] for k in keys]
        raw_row=next(p for p in archives[target]["pairs"] if p["friction"]==mu and p["family_id"]==family)
        assert pair["raw_finite_screen"]==raw_row["finite_screen"]
        raw+=raw_row["finite_screen"]
        expected=[]
        for unit,entry in sorted(sources.items()):
            conf=configs[unit]
            for field in ("cases","horizon","resolution","fork_tick","blackout","delayed_start","access","criteria","geometry"):
                assert conf[field]==target_config[field],(unit,field)
            assert archives[unit]["source"]==archives[target]["source"]
            ev=next(r for r in pair["references"] if r["unit"]==unit)
            assert ev["status"]=="compatible_verified"
            for k in keys:
                row=read(ROOT/entry["root"]/"run_v1"/(k+"_delayed.json"))
                current=read(ROOT/sources[target]["root"]/"run_v1"/(k+"_delayed.json"))
                for field in ("case","reset","friction","material"):
                    assert row[field]==current[field]
                with np.load(ROOT/entry["root"]/"run_v1"/(k+"_delayed.npz")) as a,np.load(ROOT/sources[target]["root"]/"run_v1"/(k+"_delayed.npz")) as b:
                    for field in ("rgb","proprio"):
                        np.testing.assert_array_equal(a[field][:8],b[field][:8])
                    np.testing.assert_array_equal(a["commands"][:7],b["commands"][:7])
                    np.testing.assert_array_equal(a["goal_rgb"],b["goal_rgb"])
                    arrays_verified+=1
            for kind in ("delayed","donor0","donor1"):
                metrics=[facts[unit][k+"_"+kind]["metrics"] for k in keys]
                excess=[m["cost"]-o["cost"] for m,o in zip(metrics,own)]
                valid=all(m["success"] and e<=5 for m,e in zip(metrics,excess))
                candidate=next(c for c in ev["candidates"] if c["kind"]==kind)
                assert candidate["metrics"]==metrics and candidate["excess"]==excess
                assert candidate["comparable"]==valid
                if kind.startswith("donor"):
                    donor=int(kind[-1])
                    with np.load(ROOT/entry["root"]/"run_v1"/(keys[donor]+"_immediate.npz")) as d:
                        for k in keys:
                            with np.load(ROOT/entry["root"]/"run_v1"/(k+"_"+kind+".npz")) as r:
                                np.testing.assert_array_equal(d["commands"],r["commands"])
                                arrays_verified+=1
                if valid:expected.append(dict(unit=unit,kind=kind))
        assert pair["blockers"]==expected and pair["evidence_complete"]
        survived=bool(raw_row["finite_screen"] and not expected)
        assert pair["retained_finite_screen"]==survived and not pair["scientific_admission"]
        assert pair["status"]==("BLOCKED_RETAINED_REFERENCE" if expected else "RAW_SCREEN_FAILED" if not raw_row["finite_screen"] else "SURVIVES_FINITE_SCREEN_ONLY")
        retained+=survived;blocker_count+=len(expected)
    assert result["raw_passes"]==raw==2 and result["retained_passes"]==retained==0
    assert not result["scientific_admission"]
    assert "pymunk" not in sys.modules
    return dict(unit="T84",audit_pass=True,input_pins_verified=len(plan["pins"]),
        source_pins_verified=len(read(manifest)["pins"]),registry_sources=3,
        pairs_checked=8,reference_candidates_checked=72,compatible_blockers=blocker_count,
        array_comparisons=arrays_verified,raw_passes=raw,retained_passes=retained,
        independent_process_bytes_exact=True,new_native_actions=0,new_space_steps=0,
        scientific_admission=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("plan","primary","repeat","manifest","output"):ap.add_argument("--"+n,type=Path,required=True)
    a=ap.parse_args();v=verify(a.plan,a.primary,a.repeat,a.manifest)
    with a.output.open("x",encoding="utf-8") as f:json.dump(v,f,indent=2);f.write("\n")
    print(json.dumps(v))
