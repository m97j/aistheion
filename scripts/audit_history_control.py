"""Registered same-anchor three-observation versus parent-history probe control."""
from pathlib import Path
import argparse,json,hashlib,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from diagnose_control_costs import load_model
from evaluate_native_probe import aggregate
from aistheion.training.block_dynamics import module_hash
from aistheion.diagnostics.history_control import three_observation_beliefs
from aistheion.diagnostics.belief_support import matched_arms
from aistheion.diagnostics.block_support import select_probe,score_prediction,bootstrap_gain
from aistheion.diagnostics.native_probe import score_case

def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    with Path(p).open("x",encoding="utf-8") as f:json.dump(x,f,indent=2,allow_nan=False)

def extract(reg,d):
    model,_=load_model(ROOT/reg["snapshot"]);before=module_hash(model)
    mp=ROOT/reg["manifest"];manifest=read(mp);short=np.empty_like(d["belief"]);checks=[];opened=[]
    with torch.no_grad():
        for row in manifest["episodes"]:
            if row["split"]!="train":continue
            p=mp.parent/row["path"]
            if sha(p)!=row["sha256"]:raise ValueError("episode hash changed")
            ind=np.flatnonzero(d["episode"]==row["episode_id"]);anchors=d["anchor"][ind]
            if len(ind)==0:raise ValueError("missing original episode anchors")
            with np.load(p,allow_pickle=False) as a:
                rgb=torch.tensor(a["rgb"],dtype=torch.float32).div(255)
                prop=torch.tensor(a["proprio"]);act=torch.tensor(a["actions"])
            if len(act)!=row["length"]:raise ValueError("length mismatch")
            features=torch.cat([model.encode(b[None])[0] for b in rgb.split(16)],0)
            short[ind]=three_observation_beliefs(model,features,prop,act,anchors).numpy()
            # Direct observation path at first and last anchors, and original
            # parent history recovery at the last anchor of every episode.
            direct_gaps=[]
            for local in sorted(set((0,len(anchors)-1))):
                t=int(anchors[local]);past=torch.cat((torch.zeros_like(act[:1]),act[t-2:t]),0)[None]
                direct=model.observe(rgb[t-2:t+1][None],prop[t-2:t+1][None],past)[0][0,-1]
                direct_gaps.append(float(np.max(abs(direct.numpy()-short[ind[local]]))))
            t=int(anchors[-1]);s=int(d["start"][ind[-1]])
            past=torch.cat((torch.zeros_like(act[:1]),act[s:t]),0)[None]
            parent=model.observe(rgb[s:t+1][None],prop[s:t+1][None],past)[0][0,-1]
            parent_gap=float(np.max(abs(parent.numpy()-d["belief"][ind[-1]])))
            unchanged=(anchors-d["start"][ind])==2
            zero_gap=float(np.max(abs(short[ind][unchanged]-d["belief"][ind][unchanged]))) if unchanged.any() else 0.
            if max(direct_gaps+[parent_gap,zero_gap])>reg["extraction_tolerance"]:raise ValueError("encoding control mismatch")
            checks.append({"episode":row["episode_id"],"direct_gap":max(direct_gaps),
                "parent_gap":parent_gap,"offset2_gap":zero_gap,"offset2_count":int(unchanged.sum())})
            opened.append({"episode":row["episode_id"],"sha256":row["sha256"]})
            if len(opened)%12==0:print(json.dumps({"phase":"three_observation_features","episodes":len(opened)}),flush=True)
    if module_hash(model)!=before:raise ValueError("frozen model changed")
    delta=short-d["belief"]
    return short,{"opened_train_episodes":opened,"checks":checks,"parent_state_sha256":before,"frozen_unchanged":True,
        "samples":len(short),"offset2_count":sum(x["offset2_count"] for x in checks),
        "feature_delta_rms":float(np.sqrt(np.mean(delta.astype(float)**2)))}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--cache",type=Path)
    a=ap.parse_args();reg=read(a.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned input changed: "+p)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);started=time.time()
    a.output.mkdir(parents=True,exist_ok=False)
    with np.load(ROOT/reg["train_features"],allow_pickle=False) as c:d={k:c[k].copy() for k in c.files}
    if a.cache:
        receipt=read(a.cache.parent/"features_receipt.json")
        if receipt["sha256"]!=sha(a.cache) or receipt["registration_sha256"]!=sha(a.registration):raise ValueError("cache binding differs")
        with np.load(a.cache,allow_pickle=False) as c:short=c["belief"].copy()
        extraction=receipt["extraction"]
        mp=ROOT/reg["manifest"]
        for row in read(mp)["episodes"]:
            if row["split"]=="train" and sha(mp.parent/row["path"])!=row["sha256"]:raise ValueError("episode changed")
    else:
        short,extraction=extract(reg,d);np.savez_compressed(a.output/"short_features.npz",belief=short,anchor=d["anchor"],episode=d["episode"])
        save(a.output/"features_receipt.json",{"sha256":sha(a.output/"short_features.npz"),"registration_sha256":sha(a.registration),"extraction":extraction})
    prior=read(ROOT/reg["t46_results"]);prior45=read(ROOT/reg["t45_results"])
    native_receipt=read(ROOT/reg["native_receipt"])
    if native_receipt["sha256"]!=sha(ROOT/reg["native_features"]):raise ValueError("native receipt differs")
    with np.load(ROOT/reg["native_features"],allow_pickle=False) as c:n={k:c[k].copy() for k in c.files}
    cases=native_receipt["evidence"]["cases"]
    predictions={};results={};audit=d["role"]=="audit";moving=audit&(np.linalg.norm(d["target"],axis=1)>5)
    with np.load(ROOT/reg["t46_predictions"],allow_pickle=False) as old:
        for treatment,belief in (("parent",d["belief"]),("three",short)):
            results[treatment]={};arms=matched_arms(belief,d["history"],d["future"])
            for seed in reg["seeds"]:
                sr={}
                for arm,x in arms.items():
                    # Coordinates are identical across treatments; verify once.
                    if treatment=="three" and arm.startswith("coordinate"):continue
                    qs={f"case{i:02d}":n[f"case{i:02d}_{arm}"] for i in range(len(cases)) if f"case{i:02d}_{arm}" in n}
                    selected,_=select_probe(x,d["target"],d["role"],d["episode"],seed,queries=qs)
                    item=selected["mlp"]
                    if treatment=="parent":
                        previous=prior45["seeds"][str(seed)][arm]["mlp"]
                        if item["selected"]!=previous["selected"] or item["candidates"]!=previous["candidates"]:raise ValueError("parent fit selection differs")
                        np.testing.assert_array_equal(item["prediction"],old[f"{seed}_{arm}_corpus"])
                    predictions[f"{treatment}_{seed}_{arm}_corpus"]=item["prediction"]
                    rows=[]
                    for i,c in enumerate(cases):
                        key=f"case{i:02d}"
                        if key not in item["queries"]:continue
                        pred=item["queries"][key];predictions[f"{treatment}_{seed}_{arm}_{key}"]=pred
                        if treatment=="parent":np.testing.assert_array_equal(pred,old[f"{seed}_{arm}_{key}"])
                        rows.append({"index":i,"id":c["id"],"family":c["family"],"primary":c["primary"],
                            **score_case(pred,n[key+"_actual"],n[key+"_anchor"],n[key+"_goal"],n[key+"_relative"],c["physical_distances"])})
                    primary=aggregate([r for r in rows if r["primary"]])
                    sec=[r for r in rows if not r["primary"]]
                    if treatment=="parent" and primary!=prior["seeds"][str(seed)][arm]["primary"]:raise ValueError("parent native score differs")
                    sr[arm]={"selected":item["selected"],"candidates":item["candidates"],"rows":rows,"primary":primary,
                        "short_history":aggregate(sec) if sec else None,
                        "audit":score_prediction(item["prediction"][audit],d["target"][audit],d["episode"][audit]),
                        "audit_moving5":score_prediction(item["prediction"][moving],d["target"][moving],d["episode"][moving])}
                    print(json.dumps({"treatment":treatment,"seed":seed,"arm":arm,"complete":True}),flush=True)
                qs={f"case{i:02d}":n[f"case{i:02d}_belief_history"][:1] for i in range(len(cases))}
                selected,_=select_probe(arms["belief_history"],d["block"],d["role"],d["episode"],seed,queries=qs)
                item=selected["mlp"];pred=np.concatenate([item["queries"][f"case{i:02d}"] for i in range(len(cases))])
                if treatment=="parent":np.testing.assert_array_equal(pred,old[f"{seed}_current_centroid"])
                predictions[f"{treatment}_{seed}_centroid"]=pred
                predictions[f"{treatment}_{seed}_centroid_corpus"]=item["prediction"]
                mask=np.array([c["primary"] for c in cases]);truth=np.stack([n[f"case{i:02d}_anchor"] for i in range(len(cases))])
                sr["current_centroid"]={"selected":item["selected"],"candidates":item["candidates"],
                    "audit":score_prediction(item["prediction"][audit],d["block"][audit],d["episode"][audit]),
                    "primary_rms":float(np.sqrt(np.mean(np.sum((pred[mask]-truth[mask])**2,axis=1)))),
                    "short_history_rms":float(np.sqrt(np.mean(np.sum((pred[~mask]-truth[~mask])**2,axis=1))))}
                sr["offline_action_gain"]=bootstrap_gain(sr["belief_history"]["audit"]["episode_mse"],sr["belief_future"]["audit"]["episode_mse"],seed)
                results[treatment][str(seed)]=sr
    criteria={};effect={}
    for seed in reg["seeds"]:
        s=str(seed);f=results["three"][s]["belief_future"]["primary"];b=results["three"][s]["belief_history"]["primary"]
        old=results["parent"][s]["belief_future"]["primary"];persist=prior["persistence"]["primary"]
        criteria[s]={"prediction_over_persistence_le_0p8":f["rms"]<=.8*persist["rms"],
            "mse_gain_over_history_ge_5pct":1-(f["rms"]/b["rms"])**2>=.05,
            "selected_distance_better_than_hold":f["selected_distance"]<f["hold_distance"],
            "selected_distance_better_than_uniform_bank":f["selected_distance"]<f["uniform_bank_distance"]}
        effect[s]={"native_mse_gain_vs_parent":1-(f["rms"]/old["rms"])**2,
            "distance_change_vs_parent":f["selected_distance"]-old["selected_distance"],
            "history_explanation_supported":1-(f["rms"]/old["rms"])**2>=.05 and f["selected_distance"]<=old["selected_distance"],
            "offline_gain_vs_parent":bootstrap_gain(results["parent"][s]["belief_future"]["audit"]["episode_mse"],results["three"][s]["belief_future"]["audit"]["episode_mse"],seed)}
    np.savez_compressed(a.output/"predictions.npz",**predictions)
    save(a.output/"result.json",{"status":"measured","registration_sha256":sha(a.registration),"extraction":extraction,
        "results":results,"criteria":criteria,"effects":effect,"persistence":prior["persistence"],"seconds":time.time()-started,
        "scope":"same-anchor history control; reused native bank, no new simulator rollout or main-model training"})
if __name__=="__main__":main()
