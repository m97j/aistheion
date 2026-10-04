"""Registered frozen-representation comparison of source versus paired-data fitting."""
from pathlib import Path
import argparse,json,hashlib,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from diagnose_control_costs import load_model
from aistheion.training.block_dynamics import module_hash
from aistheion.diagnostics.history_control import three_observation_beliefs
from aistheion.diagnostics.belief_support import matched_arms
from aistheion.diagnostics.paired_utility import fit_probe,paired_metrics
from aistheion.diagnostics.block_support import bootstrap_gain
from aistheion.diagnostics.native_probe import score_case
from evaluate_native_probe import aggregate

ARMS=("coordinate_history","coordinate_future","belief_history","belief_future")
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    with Path(p).open("x",encoding="utf-8") as f:json.dump(x,f,indent=2,allow_nan=False)
def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def extract(reg,output):
    model,_=load_model(ROOT/reg["snapshot"]);before=module_hash(model)
    manifest=read(ROOT/reg["collection_manifest"])
    groups=[];belief=[];checks=[]
    with torch.no_grad():
        for row in manifest["groups"]:
            path=(ROOT/reg["collection_manifest"]).parent/row["path"]
            if sha(path)!=row["sha256"]:raise ValueError("native payload changed")
            # Only prefix arrays enter representation extraction. Future frames,
            # labels, state receipts and goal pose are not read into the model.
            with np.load(path,allow_pickle=False) as z:
                rgb=torch.tensor(z["prefix_rgb"],dtype=torch.float32).div(255)
                prop=torch.tensor(z["prefix_proprio"]);act=torch.tensor(z["prefix_actions"])
            previous=torch.cat((torch.zeros_like(act[:1]),act),0)[None]
            direct=model.observe(rgb[None],prop[None],previous)[0][0,-1]
            cache=None
            for i in range(3):
                stream,_,cache=model.observe(rgb[i:i+1][None],prop[i:i+1][None],previous[:,i:i+1],cache)
            features=model.encode(rgb[None])[0]
            alternate=three_observation_beliefs(model,features,prop,act,np.array([2]))[0]
            gap=max(float((direct-stream[0,-1]).abs().max()),float((direct-alternate).abs().max()))
            if gap>reg["extraction_tolerance"]:raise ValueError("three-observation encoding mismatch")
            groups.append(row["group_id"]);belief.append(direct.numpy());checks.append(gap)
    if module_hash(model)!=before:raise ValueError("backbone state changed")
    np.savez_compressed(output/"native_beliefs.npz",group=np.array(groups),belief=np.stack(belief))
    receipt={"sha256":sha(output/"native_beliefs.npz"),"registration_sha256":reg["_hash"],
        "frozen_state_sha256":before,"frozen_unchanged":True,"groups":len(groups),
        "stream_and_alternate_max_gap":max(checks),"per_group_gap":checks}
    save(output/"extraction_receipt.json",receipt)
    return arrays(output/"native_beliefs.npz"),receipt


def metrics_for(pred,data):
    return {role:paired_metrics(pred,data["y"],data["group"],
        (data["role"]==role)&data["valid"]) for role in ("calibration","audit")}


def decision(results,persistence):
    comparison={}
    for seed in results:
        r=results[seed]
        by=lambda treatment,arm:r[treatment][arm]["native"]["audit"]
        data_gain=bootstrap_gain(by("source","belief_future")["all"]["episode_mse"],
            by("paired","belief_future")["all"]["episode_mse"],seed=5014)
        action_gain=bootstrap_gain(by("paired","belief_history")["all"]["episode_mse"],
            by("paired","belief_future")["all"]["episode_mse"],seed=5014)
        centered_gain=bootstrap_gain(by("paired","belief_history")["centered"]["episode_mse"],
            by("paired","belief_future")["centered"]["episode_mse"],seed=5014)
        future=by("paired","belief_future")["all"]["episode_macro_rms"]
        coordinate=by("paired","coordinate_future")["all"]["episode_macro_rms"]
        utility=(data_gain["gain"]>=.1 and data_gain["bootstrap_95_interval"][0]>0
            and action_gain["gain"]>=.1 and action_gain["bootstrap_95_interval"][0]>0
            and centered_gain["gain"]>=.1 and centered_gain["bootstrap_95_interval"][0]>0
            and future<persistence["audit"]["all"]["episode_macro_rms"])
        comparison[seed]={"data_gain":data_gain,"action_gain":action_gain,"centered_action_gain":centered_gain,
            "paired_belief_to_coordinate_rms":future/coordinate,"data_utility":bool(utility),
            "representation_close":bool(future<=1.25*coordinate)}
    return comparison


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--native-cache",type=Path)
    a=ap.parse_args();reg=read(a.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned source/input changed: "+p)
    if read(ROOT/reg["t49_audit"])["qualified_for_fixed_probe_pilot"] is not False:
        raise ValueError("T49 failed qualification provenance changed")
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    a.output.mkdir(parents=True,exist_ok=False);started=time.time();reg["_hash"]=sha(a.registration)
    if a.native_cache:
        extraction=read(a.native_cache.parent/"extraction_receipt.json")
        if extraction["sha256"]!=sha(a.native_cache) or extraction["registration_sha256"]!=reg["_hash"]:
            raise ValueError("native cache binding differs")
        b=arrays(a.native_cache)
    else:b,extraction=extract(reg,a.output)
    source=arrays(ROOT/reg["source_features"]);short=arrays(ROOT/reg["source_short_features"])
    if read(ROOT/reg["source_short_receipt"])["sha256"]!=sha(ROOT/reg["source_short_features"]):
        raise ValueError("source cache receipt differs")
    np.testing.assert_array_equal(source["episode"],short["episode"])
    np.testing.assert_array_equal(source["anchor"],short["anchor"])
    native=arrays(ROOT/reg["native_features"])
    mapping={g:v for g,v in zip(b["group"],b["belief"])}
    native_belief=np.stack([mapping[g] for g in native["group"]])
    sa=matched_arms(short["belief"],source["history"],source["future"])
    na=matched_arms(native_belief,native["history"],native["future"])
    legacy=arrays(ROOT/reg["legacy_features"])
    lc=[(i,c) for i,c in enumerate(read(ROOT/reg["legacy_receipt"])["evidence"]["cases"]) if c["primary"]]
    sd={"y":source["target"],"role":source["role"],"group":source["episode"],"valid":np.ones(len(source["target"]),bool)}
    nd={"y":native["target"],"role":native["role"],"group":native["group"],"valid":native["valid"]}
    # Store one source-bound target/mask table for independent arithmetic checks.
    np.savez_compressed(a.output/"scoring_inputs.npz",source_target=sd["y"],source_role=sd["role"],source_group=sd["group"],
        native_target=nd["y"],native_role=nd["role"],native_group=nd["group"],native_valid=nd["valid"])
    predictions={};results={}
    for seed in reg["seeds"]:
        results[str(seed)]={}
        for treatment in ("source","paired"):
            results[str(seed)][treatment]={}
            for arm in ARMS:
                fitted=fit_probe({**sd,"x":sa[arm]},{**nd,"x":na[arm]},treatment,seed,
                    queries={f"legacy_{i:02d}":legacy[f"case{i:02d}_{arm}"][:41] for i,_ in lc})
                prefix=f"{seed}_{treatment}_{arm}"
                predictions[prefix+"_source"]=fitted["predictions"]["source"]
                predictions[prefix+"_native"]=fitted["predictions"]["native"]
                predictions[prefix+"_calibration_checkpoints"]=fitted["calibration_predictions"]
                rows=[]
                for i,c in lc:
                    pred=fitted["predictions"][f"legacy_{i:02d}"]
                    predictions[prefix+f"_legacy_{i:02d}"]=pred;k=f"case{i:02d}"
                    rows.append({"id":c["id"],"family":c["family"],
                        **score_case(pred,legacy[k+"_actual"][:41],legacy[k+"_anchor"],legacy[k+"_goal"],
                          legacy[k+"_relative"][:41],c["physical_distances"][:41])})
                item={k:v for k,v in fitted.items() if k not in ("predictions","calibration_predictions")}
                item.update(source=metrics_for(fitted["predictions"]["source"],sd),
                    native=metrics_for(fitted["predictions"]["native"],nd),legacy={"summary":aggregate(rows),"cases":rows})
                results[str(seed)][treatment][arm]=item
                print(json.dumps({"phase":"fit","seed":seed,"treatment":treatment,"arm":arm,"selected_step":fitted["selected_step"]}),flush=True)
    persistence=metrics_for(np.zeros_like(nd["y"]),nd)
    comparisons=decision(results,persistence)
    np.savez_compressed(a.output/"predictions.npz",**predictions)
    output={"schema":"aistheion.paired-utility.v1","status":"measured","registration_sha256":reg["_hash"],
        "t49_qualification_retained":False,"extraction":extraction,"seeds":results,
        "persistence":persistence,"comparisons":comparisons,
        "both_seed_data_utility":all(c["data_utility"] for c in comparisons.values()),
        "both_seed_representation_close":all(c["representation_close"] for c in comparisons.values()),
        "prediction_sha256":sha(a.output/"predictions.npz"),"scoring_inputs_sha256":sha(a.output/"scoring_inputs.npz"),
        "elapsed_seconds":time.time()-started,"source_pins_verified":len(reg["pins"]),
        "scope":"exploratory frozen-representation probe comparison, not main-model training or closed-loop control"}
    save(a.output/"result.json",output)


if __name__=="__main__":main()
