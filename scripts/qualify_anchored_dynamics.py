"""Preregistered readout and seven-observation path qualification, without fitting."""
from pathlib import Path
import argparse, hashlib, json, sys, time
import numpy as np
import torch
from safetensors.torch import load_file
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
from diagnose_control_costs import load_model, encode_frames
from aistheion.control.block_goal import GoalReadout
from aistheion.training.block_dynamics import module_hash, block_prediction_loss
from aistheion.training.anchored_h4 import anchored_batch, anchor_rollout, readout_gate
from aistheion.models.objectives import _loss_masks
from aistheion.diagnostics.block_support import score_prediction

def read(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, value):
    with Path(p).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
def arrays(p):
    with np.load(p, allow_pickle=False) as z: return {k:z[k].copy() for k in z.files}

def check_path(model, batch, cached_belief, head):
    with torch.no_grad():
        out = model.forward_latent(batch["rgb"], batch["proprio"], batch["actions"])
        pred = out["next_latent"][:,2]
        cached = anchor_rollout(model, torch.tensor(cached_belief)[None], batch["actions"][:,2:])
        modified = {k:v.clone() for k,v in batch.items()}
        modified["rgb"][:,3:] = 1-modified["rgb"][:,3:]
        modified["proprio"][:,3:] = -modified["proprio"][:,3:]
        other = model.forward_latent(modified["rgb"], modified["proprio"], modified["actions"])
        _,_,_,selected = _loss_masks(batch)
        selected = selected.unfold(1,4,1).all(-1)
        if selected.tolist() != [[False,False,True]]:
            raise ValueError("decision selection changed")
        loss, detail = block_prediction_loss(out,batch,head)
        direct = ((head(pred)-batch["block_centroid"][:,6])/256).square().mean()
        target = model.latent_projector(model.vision(batch["rgb"][:,6:]))[:,0]
        gaps = {"cached_rollout":float((cached-pred).abs().max()),
                "future_input_causality":float((pred-other["next_latent"][:,2]).abs().max()),
                "target_coordinate":float((target-out["target_latent"][:,2]).abs().max()),
                "anchor_loss":float((direct-loss).abs()), "selected_targets":int(detail["block_targets"])}
        if max(gaps[k] for k in gaps if k!="selected_targets") > 2e-5 or gaps["selected_targets"]!=1:
            raise ValueError("H4 path mismatch: "+str(gaps))
        return gaps

def summarize(a):
    output = {}
    for role in ("fit","calibration"):
        mask = a["role"]==role
        score = lambda x,y: score_prediction(x[mask],y[mask],a["group"][mask])
        endpoint = score(a["prediction"],a["target"])
        delta = a["prediction"]-a["anchor_prediction"]
        actual = a["target"]-a["anchor"]
        displacement = score(delta,actual)
        persistence = score(np.zeros_like(actual),actual)
        output[role] = {"rows":int(mask.sum()),"groups":len(set(a["group"][mask])),
            "endpoint_rms":endpoint["episode_macro_rms"],
            "displacement_rms":displacement["episode_macro_rms"],
            "persistence_rms":persistence["episode_macro_rms"],
            "endpoint":endpoint,"displacement":displacement,"persistence":persistence}
    return output

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args(); reg=read(args.registration)
    if reg["registered_unix"]>=time.time(): raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h: raise ValueError("pinned file changed: "+p)
    args.output.mkdir(parents=True,exist_ok=False);started=time.time()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    model,_=load_model(ROOT/reg["snapshot"]);before=module_hash(model)
    state=load_file(str(ROOT/reg["readout"]))
    head=GoalReadout(state["mean"],state["scale"],"mlp")
    head.load_state_dict(state);head.eval().requires_grad_(False);head_before=module_hash(head)
    if head_before != reg["readout_state_sha256"]: raise ValueError("readout state identity changed")
    source=arrays(ROOT/reg["source_features"]); short=arrays(ROOT/reg["source_short_features"])
    np.testing.assert_array_equal(source["episode"],short["episode"])
    np.testing.assert_array_equal(source["anchor"],short["anchor"])
    labels=arrays(ROOT/reg["labels"])
    native_beliefs=arrays(ROOT/reg["native_beliefs"])
    beliefs=dict(zip(native_beliefs["group"],native_beliefs["belief"]))
    collected={}; opened=[];checks=[];exclusions=[]
    with torch.no_grad():
        rows=[];manifest=read(ROOT/reg["source_manifest"]);mp=(ROOT/reg["source_manifest"]).parent
        for entry in manifest["episodes"]:
            idx=np.flatnonzero((source["episode"]==entry["episode_id"]) & (source["role"]!="audit"))
            if not len(idx): continue
            if entry["split"]!="train": raise ValueError("protected source split")
            p=mp/entry["path"]
            if sha(p)!=entry["sha256"]: raise ValueError("source payload changed")
            z=arrays(p);opened.append(str(p.relative_to(ROOT)).replace("\\","/"))
            times=source["anchor"][idx].astype(int)
            needed=np.unique(np.concatenate((times,times+4)))
            features=torch.cat([encode_frames(model,z["rgb"][chunk]) for chunk in np.array_split(needed,max(1,int(np.ceil(len(needed)/32))))])
            lookup=dict(zip(needed,range(len(needed))))
            coords=head(features).numpy()
            for i,t in zip(idx,times):
                cid=entry["episode_id"]; c=labels[cid+"_centroid"];valid=labels[cid+"_valid"]
                np.testing.assert_allclose(c[t+4]-c[t],source["target"][i],atol=1e-5)
                rows.append(dict(group=cid,role=source["role"][i],index=int(i),anchor=c[t],target=c[t+4],
                    prediction=coords[lookup[t+4]],anchor_prediction=coords[lookup[t]],
                    endpoint_latent=features[lookup[t+4]].numpy(),anchor_latent=features[lookup[t]].numpy()))
                if len(checks)<4 and source["role"][i]=="fit":
                    batch=anchored_batch(z["rgb"][t-2:t+5],z["proprio"][t-2:t+5],z["actions"][t-2:t+4],c[t-2:t+5],valid[t-2:t+5])
                    checks.append({"kind":"source","id":cid,"anchor":int(t),**check_path(model,batch,short["belief"][i],head)})
            if len(opened)%20==0: print(json.dumps({"phase":"source","episodes":len(opened)}),flush=True)
        collected["source"]={k:np.array([r[k] for r in rows]) for k in rows[0]}
        rows=[]; manifest=read(ROOT/reg["collection_manifest"]);mp=(ROOT/reg["collection_manifest"]).parent
        native_checks=0
        for entry in manifest["groups"]:
            if entry["role"]=="audit": continue
            if entry["role"] not in ("fit","calibration"): raise ValueError("unexpected role")
            p=mp/entry["path"]
            if sha(p)!=entry["sha256"]: raise ValueError("native payload changed")
            z=arrays(p);opened.append(str(p.relative_to(ROOT)).replace("\\","/"))
            if z["endings"].any(): raise ValueError("terminal candidate")
            keep=np.flatnonzero(z["future_valid"][:,-1]&z["prefix_valid"][2])
            exclusions.extend({"group":entry["group_id"],"candidate":int(i)} for i in range(49) if i not in keep)
            frames=np.concatenate((z["prefix_rgb"][2:3],z["future_rgb"][keep,-1]),axis=0)
            features=torch.cat([encode_frames(model,part) for part in np.array_split(frames,2)])
            coords=head(features).numpy()
            for j,i in enumerate(keep):
                rows.append(dict(group=entry["group_id"],role=entry["role"],index=int(i),
                    anchor=z["prefix_centroid"][2],target=z["future_centroid"][i,-1],
                    prediction=coords[j+1],anchor_prediction=coords[0],endpoint_latent=features[j+1].numpy(),
                    anchor_latent=features[0].numpy()))
            if native_checks<4 and entry["role"]=="fit":
                i=int(keep[0]);batch=anchored_batch(np.concatenate((z["prefix_rgb"],z["future_rgb"][i])),
                    np.concatenate((z["prefix_proprio"],z["future_proprio"][i])),
                    np.concatenate((z["prefix_actions"],z["actions"][i])),
                    np.concatenate((z["prefix_centroid"],z["future_centroid"][i])),
                    np.concatenate((z["prefix_valid"],z["future_valid"][i])))
                checks.append({"kind":"native","id":entry["group_id"],"candidate":i,
                    **check_path(model,batch,beliefs[entry["group_id"]],head)});native_checks+=1
            if len(rows)%490==0: print(json.dumps({"phase":"native","rows":len(rows)}),flush=True)
        collected["native"]={k:np.array([r[k] for r in rows]) for k in rows[0]}
    if module_hash(model)!=before or module_hash(head)!=head_before: raise ValueError("frozen state changed")
    scores={k:summarize(a) for k,a in collected.items()}
    gate=readout_gate(scores["native"]["calibration"],scores["source"]["calibration"])
    np.savez_compressed(args.output/"features.npz",**{d+"_"+k:v for d,a in collected.items() for k,v in a.items()})
    result={"schema":"aistheion.anchored-dynamics-qualification.v1","unit":"T51","status":"measured",
        "registration_sha256":sha(args.registration),"scores":scores,"readout_gate":gate,
        "path_checks":checks,"excluded_native_endpoints":exclusions,"opened_payloads":opened,
        "audit_payloads_opened":0,"model_state_sha256":before,"readout_state_sha256":head_before,
        "frozen_unchanged":True,"optimizer_updates":0,"torch":str(torch.__version__),
        "feature_sha256":sha(args.output/"features.npz"),"elapsed_seconds":time.time()-started,
        "next":"register matched objective comparison" if gate["passed"] else "qualify a fit-only paired endpoint readout before dynamics training"}
    save(args.output/"result.json",result);print(json.dumps({"phase":"complete","gate":gate,"scores":{d:{r:{k:v for k,v in s.items() if not isinstance(v,dict)} for r,s in x.items()} for d,x in scores.items()}}),flush=True)
if __name__=="__main__":main()
