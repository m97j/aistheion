"""Audit stored T79 records offline; no simulator import or rollout."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from aistheion.diagnostics.contact_response_audit import analyze_record,aggregate,stats

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p,x):
    with p.open("x",encoding="utf-8") as f:
        json.dump(x,f,indent=2,allow_nan=False);f.write("\n")

def run(plan_path,output):
    plan=read(plan_path)
    if plan["unit"]!="T80" or "post-outcome" not in plan["status"]:
        raise ValueError("explicit post-outcome analysis plan required")
    for name,h in plan["pins"].items():
        if sha(ROOT/name)!=h:
            raise ValueError("parent evidence changed: "+name)
    source=ROOT/plan["parent"]/plan["primary"]
    repeated=ROOT/plan["parent"]/plan["repeat"]
    trials=[]
    for p in sorted(source.glob("*.npz")):
        record=read(p.with_suffix(".json"))
        if p.with_suffix(".json").read_bytes()!=(repeated/p.with_suffix(".json").name).read_bytes():
            raise ValueError("parent JSON repeat mismatch")
        with np.load(p) as a,np.load(repeated/p.name) as b:
            arrays={k:a[k].copy() for k in a.files}
            for field in arrays:
                np.testing.assert_array_equal(arrays[field],b[field])
        trials.append(analyze_record(record,arrays))
    if len(trials)!=80:
        raise ValueError("all80 traces required")
    target_errors=[c["push_components"]["target_reconstruction_error"] for t in trials for c in t["controls"] if c["push_components"]]
    result=dict(unit="T80",status="POST_OUTCOME_OFFLINE_DIAGNOSTIC",
        plan_sha256=sha(plan_path),traces=len(trials),controls=sum(len(t["controls"]) for t in trials),
        points=sum(len(t["contacts"]) for t in trials),groups=aggregate(trials),trials=trials,
        command_component_reconstruction=stats(target_errors),parent_repeated_arrays_exact=True,
        new_native_actions=0,new_native_resets=0,new_space_steps=0,gpu_hours=0,training_updates=0,
        scientific_admission=False,raw_impulse_assigned_to_body=False)
    if any(n.startswith("stable_worldmodel.envs") for n in sys.modules):
        raise RuntimeError("offline audit imported native environment")
    save(output,result)
    print(json.dumps({k:result[k] for k in ("traces","controls","points","command_component_reconstruction","new_space_steps")}),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();run(a.plan,a.output)
