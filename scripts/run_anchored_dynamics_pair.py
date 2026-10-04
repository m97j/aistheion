"""Bounded actual H4 dynamics comparison after registered readout qualification."""
from pathlib import Path
from copy import deepcopy
import argparse,io,json,hashlib,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from qualify_anchored_dynamics import read,sha,save,arrays,encode_frames,load_model
from aistheion.control.block_goal import GoalReadout
from aistheion.training.block_dynamics import module_hash,freeze_coordinates,block_prediction_loss
from aistheion.training.anchored_h4 import anchored_batch
from aistheion.training.cached_h4 import CachedH4Trainer,components,parameter_gradient,core_outputs,frozen_hash
from aistheion.models.objectives import latent_loss_terms,ObjectiveConfig
from aistheion.diagnostics.paired_utility import paired_metrics
from aistheion.diagnostics.block_support import bootstrap_gain
from safetensors.torch import load_file

def equal(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def assemble(reg,model,head,audit=False):
    q=arrays(ROOT/reg["qualified_features"])
    src=arrays(ROOT/reg["source_features"]);short=arrays(ROOT/reg["source_short_features"])
    nb=arrays(ROOT/reg["native_beliefs"]);nb=dict(zip(nb["group"],nb["belief"]))
    out={};sample_windows=[]
    for domain in ("source","native"):
        rows=[];manifest=read(ROOT/reg["source_manifest" if domain=="source" else "collection_manifest"])
        mp=(ROOT/reg["source_manifest" if domain=="source" else "collection_manifest"]).parent
        if domain=="source":
            for entry in manifest["episodes"]:
                rolemask=(src["role"]=="audit") if audit else (src["role"]!="audit")
                indices=np.flatnonzero((src["episode"]==entry["episode_id"])&rolemask)
                if not len(indices):continue
                if entry["split"]!="train":raise ValueError("protected source payload")
                z=arrays(mp/entry["path"]);times=src["anchor"][indices].astype(int)
                if audit:
                    labels=arrays(ROOT/reg["labels"]);c=labels[entry["episode_id"]+"_centroid"]
                    with torch.no_grad():
                        ids=np.unique(np.concatenate((times,times+4)))
                        zz=torch.cat([encode_frames(model,z["rgb"][part]) for part in np.array_split(ids,max(1,int(np.ceil(len(ids)/32))))]).numpy()
                    zm=dict(zip(ids,zz))
                lookup={int(v):i for i,v in enumerate(q["source_index"])}
                for i,t in zip(indices,times):
                    if audit:lat,anchor_lat,centroid,anchor=zm[t+4],zm[t],c[t+4],c[t]
                    else:
                        j=lookup[int(i)]
                        lat,anchor_lat,centroid,anchor=[q["source_"+k][j] for k in ("endpoint_latent","anchor_latent","target","anchor")]
                    rows.append(dict(group=entry["episode_id"],role=src["role"][i],belief=short["belief"][i],
                        actions=z["actions"][t:t+4],latent=lat,proprio=z["proprio"][t+4],centroid=centroid,
                        anchor=anchor,anchor_latent=anchor_lat))
                    if not audit and len(sample_windows)<2 and src["role"][i]=="fit":
                        lab=arrays(ROOT/reg["labels"]);c=lab[entry["episode_id"]+"_centroid"];v=lab[entry["episode_id"]+"_valid"]
                        sample_windows.append(anchored_batch(z["rgb"][t-2:t+5],z["proprio"][t-2:t+5],z["actions"][t-2:t+4],c[t-2:t+5],v[t-2:t+5]))
        else:
            lookup={(g,int(i)):j for j,(g,i) in enumerate(zip(q["native_group"],q["native_index"]))}
            for entry in manifest["groups"]:
                if (entry["role"]=="audit")!=audit:continue
                z=arrays(mp/entry["path"]);keep=np.flatnonzero(z["future_valid"][:,-1]&z["prefix_valid"][2])
                if audit:
                    frames=np.concatenate((z["prefix_rgb"][2:3],z["future_rgb"][keep,-1]))
                    with torch.no_grad():zz=torch.cat([encode_frames(model,part) for part in np.array_split(frames,2)]).numpy()
                for k,i in enumerate(keep):
                    if audit:lat,anchor_lat=zz[k+1],zz[0]
                    else:
                        j=lookup[(entry["group_id"],int(i))]
                        lat,anchor_lat=q["native_endpoint_latent"][j],q["native_anchor_latent"][j]
                    rows.append(dict(group=entry["group_id"],role=entry["role"],belief=nb[entry["group_id"]],
                        actions=z["actions"][i],latent=lat,proprio=z["future_proprio"][i,-1],
                        centroid=z["future_centroid"][i,-1],anchor=z["prefix_centroid"][2],anchor_latent=anchor_lat))
                    if not audit and len(sample_windows)<4 and entry["role"]=="fit":
                        sample_windows.append(anchored_batch(np.concatenate((z["prefix_rgb"],z["future_rgb"][i])),
                            np.concatenate((z["prefix_proprio"],z["future_proprio"][i])),
                            np.concatenate((z["prefix_actions"],z["actions"][i])),
                            np.concatenate((z["prefix_centroid"],z["future_centroid"][i])),
                            np.concatenate((z["prefix_valid"],z["future_valid"][i]))))
        out[domain]={k:np.array([r[k] for r in rows]) for k in rows[0]}
    return out,sample_windows

def subset(a,role):
    keep=a["role"]==role
    return {k:v[keep] for k,v in a.items()}

def qualification(parent,head,data,windows,reg):
    model=deepcopy(parent);freeze_coordinates(model)
    batch={k:torch.cat([w[k] for w in windows]) for k in windows[0]}
    config=read(ROOT/reg["snapshot"]/"config.json")
    if config["policy_weight"] != 0:raise ValueError("cached branch requires inactive policy loss")
    # The legacy reference computes BC even at zero weight and rejects an empty
    # mask. Give its inactive diagnostic the single decision target; the active
    # predictive and auxiliary masks are unchanged.
    batch["policy_loss_mask"][:,2]=True
    base,_,out=latent_loss_terms(model,batch,config["prediction_weight"],config["policy_weight"],
        ObjectiveConfig(**config["objective"]),return_output=True)
    aux,_=block_prediction_loss(out,batch,head)
    cache={"belief":out["belief"][:,2].detach(),"actions":batch["actions"][:,2:],
        "latent":out["target_latent"][:,2].detach(),"proprio":batch["proprio"][:,6],
        "centroid":batch["block_centroid"][:,6]}
    gb=parameter_gradient(base,model,True);ge=parameter_gradient(aux,model)
    cb,ce=components(model,head,cache)
    gcb=parameter_gradient(cb,model,True);gce=parameter_gradient(ce,model)
    bgap=float((gb-gcb).abs().max());egap=float((ge-gce).abs().max())
    if max(bgap,egap)>2e-5:raise ValueError("cached objective gradient differs")
    trainer=CachedH4Trainer(model,head,subset(data["source"],"fit"),subset(data["native"],"fit"),
        seed=reg["seeds"][0],weight=0,identity=reg["_hash"])
    gradient_rows=[];first=None
    for i in range(4):
        batch,_=trainer.batch()
        if first is None:first=batch
        b,e=components(model,head,batch)
        g=parameter_gradient(b,model,True);h=parameter_gradient(e,model)
        if min(float(g.norm()),float(h.norm()))<=1e-12:raise ValueError("zero calibration gradient")
        gradient_rows.append({"base_norm":float(g.norm()),"block_norm":float(h.norm()),"ratio":float(g.norm()/h.norm())})
    weight=float(np.clip(.25*np.median([r["ratio"] for r in gradient_rows]),.01,100.))
    b,e=components(model,head,first);fp_loss=b+weight*e
    fp_grad=parameter_gradient(fp_loss,model)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        b,e=components(model,head,first);bf_loss=b+weight*e
    bf_grad=parameter_gradient(bf_loss,model)
    cosine=float(torch.nn.functional.cosine_similarity(fp_grad,bf_grad,dim=0))
    loss_gap=abs(float(bf_loss-fp_loss))/max(abs(float(fp_loss)),1e-12)
    if cosine<.98 or loss_gap>.1:raise ValueError("CPU BF16 qualification failed")
    recovery=[]
    for w in (0.,weight):
        def make():return CachedH4Trainer(deepcopy(parent),head,subset(data["source"],"fit"),subset(data["native"],"fit"),
            seed=reg["seeds"][0],weight=w,identity=reg["_hash"])
        a=make();a.update();stream=io.BytesIO();torch.save(a.state_dict(),stream)
        actual=a.update();expected=a.state_dict()
        b=make();stream.seek(0);b.load_state_dict(torch.load(stream,weights_only=False,map_location="cpu"))
        replay=b.update()
        if not equal(actual,replay) or not equal(expected,b.state_dict()):raise ValueError("RAM resume mismatch")
        recovery.append({"weight":w,"next_update_exact":True,"state_exact":True})
    return {"gradient_equivalence_max_gap":{"base":bgap,"auxiliary":egap},"gradient_calibration":gradient_rows,
        "weight":weight,"cpu_bf16":{"cosine":cosine,"loss_relative_gap":loss_gap},"recovery":recovery}

def predict(model,head,data,mode="actual"):
    pred=[];lat=[]
    with torch.no_grad():
        for start in range(0,len(data["belief"]),256):
            sl=slice(start,start+256);b=torch.tensor(data["belief"][sl],dtype=torch.float32)
            a=torch.tensor(data["actions"][sl],dtype=torch.float32)
            if mode=="hold":a=torch.tensor(data["actions"][sl,0:1],dtype=torch.float32).expand(-1,4,-1)
            if mode=="zero":a=torch.zeros_like(a)
            z,_=core_outputs(model,b,a);pred.append(head(z).numpy());lat.append(z.numpy())
        anchor=head(torch.tensor(data["anchor_latent"],dtype=torch.float32)).numpy()
    return np.concatenate(pred),np.concatenate(lat),anchor

def scores(pred,z,anchor,data):
    valid=np.ones(len(pred),bool);target=data["centroid"]-data["anchor"]
    delta=pred-anchor
    return {"displacement":paired_metrics(delta,target,data["group"],valid),
        "endpoint":paired_metrics(pred,data["centroid"],data["group"],valid)["all"],
        "latent_mse":float(np.mean((z-data["latent"])**2))}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();reg=read(a.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("input changed: "+p)
    reg["_hash"]=sha(a.registration)
    if not read(ROOT/reg["qualification_result"])["readout_gate"]["passed"]:raise ValueError("readout not qualified")
    a.output.mkdir(parents=True,exist_ok=False);started=time.time();torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    parent,_=load_model(ROOT/reg["snapshot"]);before=module_hash(parent)
    state=load_file(str(ROOT/reg["readout"]));head=GoalReadout(state["mean"],state["scale"],"mlp");head.load_state_dict(state)
    head.eval().requires_grad_(False)
    data,windows=assemble(reg,parent,head)
    checks=qualification(parent,head,data,windows,reg);save(a.output/"correctness.json",checks)
    print(json.dumps({"phase":"qualified","weight":checks["weight"]}),flush=True)
    trained={};updates={}
    for seed in reg["seeds"]:
        pair=[]
        for arm,w in (("base",0.),("block",checks["weight"])):
            model=deepcopy(parent);trainer=CachedH4Trainer(model,head,subset(data["source"],"fit"),subset(data["native"],"fit"),
                seed=seed,weight=w,identity=reg["_hash"]);initial_frozen=frozen_hash(model)
            trace=[]
            for step in range(reg["updates"]):trace.append(trainer.update())
            if frozen_hash(model)!=initial_frozen:raise ValueError("frozen coordinates changed")
            key=str(seed)+"_"+arm
            updates[key]={"trace":trace,"contract":trainer.contract,"final_model_sha256":module_hash(model),
                "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)}
            trained[key]=model;pair.append([x["indices"] for x in trace])
            print(json.dumps({"phase":"trained","arm":key,"steps":reg["updates"]}),flush=True)
        if pair[0]!=pair[1]:raise ValueError("matched sampler diverged")
    # Only now open protected-within-train audit images, after all endpoints fixed.
    audit,_=assemble(reg,parent,head,audit=True)
    results={};predictions={};all_data={}
    for domain in data:
        all_data[domain+"_calibration"]=subset(data[domain],"calibration")
        all_data[domain+"_audit"]=audit[domain]
    for key,model in {"parent":parent,**trained}.items():
        results[key]={}
        for name,d in all_data.items():
            results[key][name]={}
            for mode in ("actual","zero"):
                p,z,anchor=predict(model,head,d,mode)
                results[key][name][mode]=scores(p,z,anchor,d)
                predictions[key+"_"+name+"_"+mode]=p-anchor
                predictions[key+"_"+name+"_"+mode+"_endpoint"]=p
                if key=="parent":predictions[name+"_target"]=d["centroid"]-d["anchor"];predictions[name+"_group"]=d["group"]
    comparisons={}
    for seed in reg["seeds"]:
        b=results[str(seed)+"_base"]["native_audit"]["actual"]["displacement"]
        t=results[str(seed)+"_block"]["native_audit"]["actual"]["displacement"]
        zero=results[str(seed)+"_block"]["native_audit"]["zero"]["displacement"]
        gain=bootstrap_gain(b["all"]["episode_mse"],t["all"]["episode_mse"],seed=5114)
        action=bootstrap_gain(zero["centered"]["episode_mse"],t["centered"]["episode_mse"],seed=5114)
        target=audit["native"]["centroid"]-audit["native"]["anchor"]
        persistence=paired_metrics(np.zeros_like(target),target,audit["native"]["group"],np.ones(len(target),bool))["all"]["episode_macro_rms"]
        checks_gate={"mse_gain_ge10pct":gain["gain"]>=.1,"gain_interval_positive":gain["bootstrap_95_interval"][0]>0,
            "centered_action_gain_ge10pct":action["gain"]>=.1,"action_interval_positive":action["bootstrap_95_interval"][0]>0,
            "prediction_over_persistence_le08":t["all"]["episode_macro_rms"]<=.8*persistence}
        comparisons[str(seed)]={"gain":gain,"centered_action_gain":action,"persistence_rms":persistence,
            "checks":checks_gate,"diagnostic_passed":all(checks_gate.values())}
    legacy=arrays(ROOT/reg["legacy_cache"]);cases=read(ROOT/reg["legacy_cases"])["cases"]
    primary=read(ROOT/reg["legacy_receipt"])["evidence"]["cases"]
    legacy_scores={}
    for key,model in {"parent":parent,**trained}.items():
        rows=[]
        for i,c in enumerate(cases):
            if not primary[i]["primary"]:continue
            prefix=f"case{i:02d}_"
            with torch.no_grad():
                b=torch.tensor(legacy[prefix+"belief"]).expand(41,-1)
                ac=torch.tensor(legacy[prefix+"actions"][:41])
                z,_=core_outputs(model,b,ac);p=head(z).numpy()
                anchor=head(torch.tensor(legacy[prefix+"anchor"])).numpy()
                goal=head(torch.tensor(legacy[prefix+"goal"])).numpy()
            relative=legacy[prefix+"relative"][:41]
            cost=np.linalg.norm(p-goal,axis=1)/512+.001*np.mean(relative**2,axis=(1,2))
            pick=int(cost.argmin());physical=np.array(c["physical_distances"][:41])
            predictions[key+f"_legacy_{i:02d}_endpoint"]=p
            predictions[key+f"_legacy_{i:02d}_cost"]=cost
            rows.append({"id":c["id"],"index":i,"selected":pick,"regret":float(physical[pick]-physical.min()),
                "distance":float(physical[pick]),"endpoint_rms":float(np.sqrt(np.mean(np.sum((p-legacy[prefix+"image_xy"][:41])**2,axis=1))))})
        legacy_scores[key]={"cases":rows,"mean_regret":float(np.mean([r["regret"] for r in rows])),
            "macro_endpoint_rms":float(np.sqrt(np.mean([r["endpoint_rms"]**2 for r in rows])))}
    if module_hash(parent)!=before:raise ValueError("parent changed")
    np.savez_compressed(a.output/"predictions.npz",**predictions)
    save(a.output/"training.json",updates)
    save(a.output/"result.json",{"schema":"aistheion.anchored-dynamics-pair.v1","unit":"T51","status":"measured",
        "registration_sha256":reg["_hash"],"correctness":checks,"results":results,"comparisons":comparisons,
        "legacy":legacy_scores,"elapsed_seconds":time.time()-started,"frozen_parent_unchanged":True,
        "audit_opened_after_all_endpoints_fixed":True,"updates_per_arm":reg["updates"],"seeds":reg["seeds"],
        "predictions_sha256":sha(a.output/"predictions.npz"),"training_sha256":sha(a.output/"training.json"),
        "torch":str(torch.__version__),"device":"CPU FP32","t49_gate_retained":False,
        "scope":"exploratory dynamics objective pilot; no main/control/PO completion; no new persisted model weights"})
    print(json.dumps({"phase":"complete","comparisons":comparisons}),flush=True)
if __name__=="__main__":main()
