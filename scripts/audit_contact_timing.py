"""Analyze T79/T81 contact timing offline without importing a native environment."""
import argparse
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"scripts"))
from audit_contact_response import read,sha,save
from aistheion.diagnostics.contact_timing import analyze,aggregate


def run(plan_path,output):
    plan=read(plan_path)
    if plan["unit"]!="T82" or "post-outcome" not in plan["status"]:
        raise ValueError("explicit exploratory analysis plan required")
    for name,h in plan["pins"].items():
        if sha(ROOT/name)!=h:
            raise ValueError("source changed: "+name)
    trials=[]
    for cohort in plan["cohorts"]:
        folder=ROOT/cohort["path"]
        for p in sorted((folder/"run_v1").glob("*.npz")):
            record=read(p.with_suffix(".json"))
            if record["arm"] not in plan["arms"]:
                continue
            repeat=folder/"run_v1_repeat"/p.name
            assert p.with_suffix(".json").read_bytes()==repeat.with_suffix(".json").read_bytes()
            with np.load(p) as a,np.load(repeat) as b:
                assert set(a.files)==set(b.files)
                for field in a.files: np.testing.assert_array_equal(a[field],b[field])
                trials.append(analyze(cohort["name"],record,{k:a[k].copy() for k in a.files}))
    assert len(trials)==plan["expected_traces"]
    assert sum(len(t["controls"]) for t in trials)==plan["expected_controls"]
    for group in aggregate(trials): assert group["traces"]==8
    forbidden=[n for n in sys.modules if n=="pymunk" or n.startswith("stable_worldmodel.envs")]
    assert not forbidden,forbidden
    result=dict(unit="T82",status=plan["status"],plan_sha256=sha(plan_path),
        traces=len(trials),controls=sum(len(t["controls"]) for t in trials),
        groups=aggregate(trials),trials=trials,parent_arrays_repeated_exact=True,
        new_native_actions=0,new_resets=0,new_space_steps=0,gpu_hours=0,training_updates=0,
        scientific_admission=False)
    save(output,result)
    print({k:result[k] for k in ("unit","traces","controls","new_space_steps")})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();run(a.plan,a.output)
