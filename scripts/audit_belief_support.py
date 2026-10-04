"""Registered CPU probes of a frozen parent's action-predictive information."""
from pathlib import Path
import argparse, hashlib, json, sys, time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from diagnose_control_costs import load_model
from aistheion.training.block_dynamics import module_hash
from aistheion.diagnostics.block_support import temporal_examples,select_probe,score_prediction,bootstrap_gain
from aistheion.diagnostics.belief_support import parent_start,belief_from_features,matched_arms

def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    with Path(p).open("x",encoding="utf-8") as f:json.dump(x,f,indent=2,allow_nan=False)

def extract(reg):
    parent=read(ROOT/reg["t44_registration"]);mp=ROOT/parent["manifest"];manifest=read(mp)
    roles={e:k for k,ids in parent["partitions"].items() for e in ids}
    model,_=load_model(ROOT/reg["snapshot"]);initial=module_hash(model)
    rows=[];opened=[];checks=[];excluded=0
    with np.load(ROOT/reg["labels"],allow_pickle=False) as labels,torch.no_grad():
        for r in manifest["episodes"]:
            if r["split"]!="train":continue
            path=mp.parent/r["path"]
            if sha(path)!=r["sha256"]:raise ValueError("episode identity mismatch")
            with np.load(path,allow_pickle=False) as a:
                rgb=torch.tensor(a["rgb"],dtype=torch.float32).div(255)
                prop=a["proprio"].copy();actions=a["actions"].copy()
            d=temporal_examples(labels[r["episode_id"]+"_centroid"],labels[r["episode_id"]+"_valid"],prop,actions,4,4)
            opened.append(r["episode_id"])
            if len(actions)!=r["length"]:raise ValueError("length mismatch")
            if d is None:continue
            starts=[parent_start(len(actions),int(t)) for t in d["anchor"]]
            keep=np.array([s is not None for s in starts]);excluded+=int((~keep).sum())
            d={k:v[keep] for k,v in d.items()};starts=np.array([s for s in starts if s is not None])
            d["future"]=np.stack([actions[int(t):int(t)+4].reshape(-1) for t in d["anchor"]])
            # Vision is frame-local in frozen eval mode; amortize duplicated windows.
            features=torch.cat([model.encode(b[None])[0] for b in rgb.split(16)],0)
            belief=np.empty((len(starts),model.config.width),np.float32)
            for s in sorted(set(starts)):
                fi=features[s:s+16][None]
                pr=torch.tensor(prop[s:s+16])[None];ac=torch.tensor(actions[s:s+16])[None]
                b=belief_from_features(model,fi,pr,ac)
                chosen=np.flatnonzero(starts==s);offset=d["anchor"][chosen]-s
                belief[chosen]=b[0,offset].numpy()
            # Every episode: direct forward, cached path, prefix-only and future-action
            # perturbation checks at the first retained anchor. No outcome selection.
            s=int(starts[0]);t=int(d["anchor"][0]-s)
            pr=torch.tensor(prop[s:s+17])[None];ac=torch.tensor(actions[s:s+16])[None]
            direct=model.forward_latent(rgb[s:s+17][None],pr,ac)["belief"]
            cached=belief_from_features(model,features[s:s+16][None],pr[:,:16],ac)
            short=belief_from_features(model,features[s:s+t+1][None],pr[:,:t+1],ac[:,:t+1])
            changed=ac.clone();changed[:,t:]+=17
            perturbed=belief_from_features(model,features[s:s+16][None],pr[:,:16],changed)
            gaps={"direct":float((direct-cached).abs().max()),
                  "prefix":float((short[0,-1]-cached[0,t]).abs().max()),
                  "future_action":float((perturbed[0,t]-cached[0,t]).abs().max())}
            if max(gaps.values())>reg["extraction_tolerance"]:raise ValueError("parent semantics mismatch")
            checks.append({"episode":r["episode_id"],**gaps})
            d.update(belief=belief,start=starts,episode=np.repeat(r["episode_id"],len(starts)),
                     role=np.repeat(roles[r["episode_id"]],len(starts)))
            rows.append(d)
            if len(opened)%12==0:print(json.dumps({"phase":"frozen_features","episodes":len(opened)}),flush=True)
    if module_hash(model)!=initial:raise ValueError("frozen model mutated")
    return {k:np.concatenate([d[k] for d in rows]) for k in rows[0]},{
        "opened_train_episodes":opened,"excluded_no_complete_parent_window":excluded,
        "parent_state_sha256":initial,"frozen_state_unchanged":True,"checks":checks}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--cache",type=Path);a=ap.parse_args();reg=read(a.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned input changed: "+p)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);started=time.time()
    a.output.mkdir(parents=True,exist_ok=False)
    if a.cache:
        receipt=read(a.cache.parent/"features_receipt.json")
        if receipt["registration_sha256"]!=sha(a.registration) or receipt["sha256"]!=sha(a.cache):
            raise ValueError("feature cache binding mismatch")
        parent=read(ROOT/reg["t44_registration"]);mp=ROOT/parent["manifest"]
        for r in read(mp)["episodes"]:
            if r["split"]=="train" and sha(mp.parent/r["path"])!=r["sha256"]:raise ValueError("episode changed")
        with np.load(a.cache,allow_pickle=False) as f:d={k:f[k].copy() for k in f.files}
        extraction=receipt["extraction"]
    else:
        d,extraction=extract(reg);np.savez_compressed(a.output/"features.npz",**d)
        save(a.output/"features_receipt.json",{"sha256":sha(a.output/"features.npz"),
            "registration_sha256":sha(a.registration),"extraction":extraction})
    arms=matched_arms(d["belief"],d["history"],d["future"])
    audit=d["role"]=="audit";moving=audit&(np.linalg.norm(d["target"],axis=1)>5)
    result={"status":"running","registration_sha256":sha(a.registration),"extraction":extraction,
        "samples":{r:int((d["role"]==r).sum()) for r in ("fit","calibration","audit")},
        "input_width":next(iter(arms.values())).shape[1],"seeds":{}}
    result["mlp_parameters"]=(result["input_width"]+1)*128+129*128+129*2
    predictions={k:d[k] for k in ("target","episode","role","anchor","start","block")}
    for seed in reg["seeds"]:
        rows={}
        for arm,x in arms.items():
            reassigned=x.copy()
            for ep in set(d["episode"]):
                ind=np.flatnonzero(d["episode"]==ep)
                reassigned[ind,-8:]=np.roll(x[ind,-8:],1,axis=0)
            selected,_=select_probe(x,d["target"],d["role"],d["episode"],seed,
                                    queries={"reassigned":reassigned})
            rows[arm]={}
            for family,item in selected.items():
                pred=item["prediction"];query=item["queries"]["reassigned"]
                predictions[f"{seed}_{arm}_{family}"]=pred
                predictions[f"{seed}_{arm}_{family}_reassigned"]=query
                rows[arm][family]={"selected":item["selected"],"candidates":item["candidates"],
                    "audit":score_prediction(pred[audit],d["target"][audit],d["episode"][audit]),
                    "moving5":score_prediction(pred[moving],d["target"][moving],d["episode"][moving]),
                    "reassigned":score_prediction(query[audit],d["target"][audit],d["episode"][audit])}
            print(json.dumps({"seed":seed,"arm":arm,"complete":True}),flush=True)
        rows["gains"]={}
        for name,base,action in (("coordinate","coordinate_history","coordinate_future"),
                                ("belief_first","belief_history","belief_first"),
                                ("belief_future","belief_history","belief_future")):
            rows["gains"][name]={family:bootstrap_gain(rows[base][family]["audit"]["episode_mse"],
                  rows[action][family]["audit"]["episode_mse"],seed) for family in ("ridge","mlp")}
        # Can the same frozen belief read the current visible block centroid?
        chosen,_=select_probe(arms["belief_history"],d["block"],d["role"],d["episode"],seed)
        rows["current_centroid"]={}
        for family,item in chosen.items():
            predictions[f"{seed}_current_centroid_{family}"]=item["prediction"]
            rows["current_centroid"][family]={"selected":item["selected"],"candidates":item["candidates"],
                "audit":score_prediction(item["prediction"][audit],d["block"][audit],d["episode"][audit])}
        result["seeds"][str(seed)]=rows
    result["persistence"]=score_prediction(np.zeros_like(d["target"])[audit],d["target"][audit],d["episode"][audit])
    result["criteria_by_seed"]={s:{
        "coordinate_support":r["gains"]["coordinate"]["mlp"]["gain"]>=.05 and r["gains"]["coordinate"]["mlp"]["bootstrap_95_interval"][0]>0,
        "belief_action_support":r["gains"]["belief_future"]["mlp"]["gain"]>=.05 and r["gains"]["belief_future"]["mlp"]["bootstrap_95_interval"][0]>0,
        "belief_beats_persistence":r["belief_future"]["mlp"]["audit"]["episode_macro_rms"]<result["persistence"]["episode_macro_rms"],
        "belief_within_1p25_coordinate_rms":r["belief_future"]["mlp"]["audit"]["episode_macro_rms"]<=1.25*r["coordinate_future"]["mlp"]["audit"]["episode_macro_rms"]
        } for s,r in result["seeds"].items()}
    result["status"]="measured";result["seconds"]=time.time()-started
    np.savez_compressed(a.output/"predictions.npz",**predictions);save(a.output/"result.json",result)
if __name__=="__main__":main()
