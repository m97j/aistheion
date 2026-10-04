"""Registered, cache-only localization of candidate-response and selection errors."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from aistheion.control.block_goal import GoalReadout
from aistheion.diagnostics.candidate_response import (
    response,aggregate_response,mean_residual_swaps,cost_summary,routing)

def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    with Path(p).open("x",encoding="utf-8") as f:json.dump(x,f,indent=2,allow_nan=False)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for path,h in reg["pins"].items():
        if sha(ROOT/path)!=h:raise ValueError("pinned input changed: "+path)
    args.output.mkdir(parents=True,exist_ok=False);started=time.time()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    state=load_file(str(ROOT/reg["readout"]));head=GoalReadout(state["mean"],state["scale"],"mlp")
    head.load_state_dict(state);head.eval().requires_grad_(False)
    def project(z):
        with torch.no_grad():return head(torch.tensor(z,dtype=torch.float32)).numpy()
    audit_keys=[];artifacts={};checks=[];opened=[]
    with np.load(ROOT/reg["predictions"],allow_pickle=False) as cache:
        def take(key):
            if "_audit" in key:raise ValueError("audit-array access forbidden for this diagnosis")
            opened.append(key);return cache[key].copy()
        name="native_calibration"
        group=take(name+"_group");truth=take(name+"_endpoint_target");target_z=take(name+"_latent_target")
        expected=[g["group_id"] for g in read(ROOT/reg["collection_manifest"])["groups"] if g["role"]=="calibration"]
        if set(group)!=set(expected) or any(np.sum(group==g)!=49 for g in expected):
            raise ValueError("calibration groups/candidate descendants changed")
        artifacts.update(group=group,image_target=truth,latent_target=target_z)
        readout_actual=project(target_z);artifacts["actual_image_readout"]=readout_actual
        readable_rows=[response(readout_actual[group==g],truth[group==g]) for g in expected]
        readable=aggregate_response(readable_rows)
        results={}
        for arm in reg["arms"]:
            actual_z=take(arm+"_"+name+"_actual_latent")
            zero_z=take(arm+"_"+name+"_zero_latent")
            expected_xy=take(arm+"_"+name+"_actual_endpoint")
            actual_xy=project(actual_z);gap=float(np.max(np.abs(actual_xy-expected_xy)))
            if gap>reg["canvas_tolerance"]:raise ValueError("cached predicted readout changed")
            checks.append({"arm":arm,"stored_readout_gap":gap})
            artifacts[arm+"_latent"]=actual_z;artifacts[arm+"_zero_latent"]=zero_z
            artifacts[arm+"_readout"]=actual_xy
            rows=[]
            for g in expected:
                mask=group==g;pred,true=actual_z[mask],target_z[mask]
                raw=response(pred,true);normalized=response(pred/head.scale.numpy(),true/head.scale.numpy())
                interventions=mean_residual_swaps(pred,true);swap_rows={}
                for variant,z in interventions.items():
                    xy=project(z);artifacts[arm+"_"+g+"_"+variant]=xy
                    swap_rows[variant]=response(xy,readout_actual[mask])
                rows.append({"group":g,"latent":raw,"readout_normalized_latent":normalized,
                    "zero_action_latent":response(zero_z[mask],true),
                    "predicted_xy_vs_image":response(actual_xy[mask],truth[mask]),
                    "swaps_vs_actual_readout":swap_rows})
            summary={k:aggregate_response([r[k] for r in rows]) for k in
                ("latent","readout_normalized_latent","zero_action_latent","predicted_xy_vs_image")}
            summary["swaps"]={k:aggregate_response([r["swaps_vs_actual_readout"][k] for r in rows])
                              for k in rows[0]["swaps_vs_actual_readout"]}
            summary["routing"]=routing(readable,summary["swaps"]["true_mean_pred_residual"],
                                       summary["swaps"]["pred_mean_true_residual"])
            results[arm]={"summary":summary,"groups":rows}
        # Reused legacy evaluation is separate from the calibration response study.
        lc=read(ROOT/reg["legacy_cases"])["cases"]
        ids=read(ROOT/reg["legacy_receipt"])["evidence"]["cases"]
        legacy={}
        with np.load(ROOT/reg["legacy_cache"],allow_pickle=False) as old, np.load(ROOT/reg["legacy_image_features"],allow_pickle=False) as images:
            for arm in reg["arms"]:
                rows=[]
                for i,c in enumerate(lc):
                    if not ids[i]["primary"]:continue
                    if c["id"]!=ids[i]["id"]:raise ValueError("legacy identity mismatch")
                    key=f"case{i:02d}_"
                    prediction=take(arm+f"_legacy_{i:02d}_endpoint")
                    stored=take(arm+f"_legacy_{i:02d}_cost")
                    realized=project(old[key+"actual"][:41])
                    goal=project(old[key+"goal"])[0];image_goal=images[key+"goal"]
                    true=old[key+"image_xy"][:41];relative=old[key+"relative"][:41]
                    physical=np.array(c["physical_distances"][:41])
                    penalty=.001*np.mean(relative**2,axis=(1,2))
                    variants={
                        "predicted":(prediction,goal,penalty),
                        "without_action_penalty":(prediction,goal,np.zeros_like(penalty)),
                        "observed_future_readout":(realized,goal,penalty),
                        "observed_future_image_metric":(true,image_goal,penalty),
                        "oracle_correct_prediction_mean":(prediction-prediction.mean(0)+true.mean(0),goal,penalty),
                        "oracle_replace_candidate_residual":(prediction.mean(0)+true-true.mean(0),goal,penalty),
                        "oracle_goal_image_centroid":(prediction,image_goal,penalty)}
                    outcomes={}
                    for variant,(xy,gg,pp) in variants.items():
                        cost=np.linalg.norm(xy-gg,axis=1)/512+pp
                        if variant=="predicted":
                            if np.max(np.abs(cost-stored))>1e-7:raise ValueError("legacy cost changed")
                            # Keep the original FP32 result for exact reproduction.
                            cost=stored
                        outcomes[variant]=cost_summary(cost,physical)
                        artifacts[arm+f"_legacy_{i:02d}_"+variant+"_cost"]=cost
                    artifacts[f"legacy_{i:02d}_physical"]=physical
                    artifacts[f"legacy_{i:02d}_actual_xy"]=true
                    artifacts[f"legacy_{i:02d}_realized_readout"]=realized
                    artifacts[f"legacy_{i:02d}_goal"]=goal
                    artifacts[f"legacy_{i:02d}_image_goal"]=image_goal
                    artifacts[f"legacy_{i:02d}_relative"]=relative
                    artifacts[arm+f"_legacy_{i:02d}_prediction"]=prediction
                    rows.append({"id":c["id"],"index":i,"goal_readout_error":float(np.linalg.norm(goal-image_goal)),
                        "penalty_range":float(np.ptp(penalty)),"variants":outcomes})
                summary={k:{"mean_regret":float(np.mean([r["variants"][k]["regret"] for r in rows])),
                            "positive_regret_cases":sum(r["variants"][k]["regret"]>1e-8 for r in rows),
                            "median_top_two_margin":float(np.median([r["variants"][k]["top_two_margin"] for r in rows]))}
                         for k in rows[0]["variants"]}
                legacy[arm]={"summary":summary,"cases":rows}
    if any("_audit" in key for key in opened):raise ValueError("audit arrays accessed")
    if any(not torch.equal(head.state_dict()[k],v) for k,v in state.items()):raise ValueError("frozen readout changed")
    np.savez_compressed(args.output/"diagnostic_arrays.npz",**artifacts)
    result={"schema":"aistheion.candidate-response.v1","unit":"T53","status":"measured",
        "registration_sha256":sha(args.registration),"native_calibration_groups":expected,
        "actual_readout":{"summary":readable,"groups":dict(zip(expected,readable_rows))},
        "models":results,"legacy":legacy,"identity_checks":checks,"accessed_prediction_keys":opened,
        "audit_arrays_accessed":[],"frozen_readout_unchanged":True,"optimizer_updates":0,
        "oracle_interventions":"offline actual-future diagnostics only; never deployed, fitted or adopted as a policy",
        "routing_scope":"engineering priority only, not a new scientific pass criterion",
        "elapsed_seconds":time.time()-started,"torch":str(torch.__version__),
        "arrays_sha256":sha(args.output/"diagnostic_arrays.npz"),
        "t49_gate_retained":False,"t51_t52_adoption_gates_retained":False}
    save(args.output/"result.json",result)
    print(json.dumps({"phase":"complete","readout":readable,"models":{k:v["summary"] for k,v in results.items()},
                      "legacy":{k:v["summary"] for k,v in legacy.items()}}),flush=True)
if __name__=="__main__":main()
