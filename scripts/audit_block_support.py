"""Registered train-only block-motion coverage and predictive support audit.

No network, main-model training, simulator generation or benchmark promotion.
"""
from pathlib import Path
import argparse,json,hashlib,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src")]
from aistheion.data import load_manifest,_episode_path
from aistheion.control.block_goal import qualified_target,readout_partition
from aistheion.diagnostics.block_support import temporal_examples,select_probe,score_prediction,bootstrap_gain

def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    with Path(p).open("x",encoding="utf-8") as f:json.dump(x,f,indent=2,allow_nan=False)

def coverage(d):
    mag=np.linalg.norm(d["target"],axis=1);e=d["episode"]
    return {"samples":len(mag),"episodes":len(set(e)),"displacement_quantiles":np.quantile(mag,[0,.25,.5,.75,.9,.95,1]).tolist(),
        "moving":{str(t):{"samples":int((mag>t).sum()),"fraction":float(np.mean(mag>t)),
            "episodes":len(set(e[mag>t]))} for t in (1.,5.,10.)},
        "robust_moving_fraction":float(np.mean(mag>np.maximum(5.,d["uncertainty"]))),
        "centroid_near_agent_fraction":float(np.mean(d["proximity"]<=100.)),
        "spatial_grid_8x8":np.histogram2d(d["block"][:,0],d["block"][:,1],bins=8,range=[[0,512],[0,512]])[0].astype(int).tolist()}

def stratified(pred,d,mask):
    out={}
    for name,extra in (("all",np.ones(len(mask),bool)),("moving5",np.linalg.norm(d["target"],axis=1)>5),
                       ("stationary5",np.linalg.norm(d["target"],axis=1)<=5),("near_centroid100",d["proximity"]<=100)):
        chosen=mask&extra
        out[name]=score_prediction(pred[chosen],d["target"][chosen],d["episode"][chosen])
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--cache",type=Path)
    args=ap.parse_args();reg=read(args.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["source_sha256"].items():
        if sha(ROOT/p)!=h:raise ValueError("source identity changed: "+p)
    path=ROOT/reg["manifest"]
    if sha(path)!=reg["manifest_sha256"]:raise ValueError("manifest identity changed")
    manifest=load_manifest(path)
    train=[r for r in manifest["episodes"] if r["split"]=="train"]
    partitions=readout_partition([r["episode_id"] for r in train])
    if partitions!=reg["partitions"]:raise ValueError("partition changed")
    roles={e:k for k,v in partitions.items() for e in v}
    if len({r["group_id"] for r in train})!=144:raise ValueError("group boundary requires review")
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    started=time.time();report={"status":"running","registration_sha256":sha(args.registration),"torch":str(torch.__version__),
        "opened_train_files":[],"partitions":partitions,"horizons":{}}
    tables={h:[] for h in reg["horizons"]};cacheout={};labels_summary=[];parent_windows=[]
    cached=None
    if args.cache:
        receipt=read(args.cache.parent/"cache_receipt.json")
        if sha(args.cache)!=receipt["sha256"] or receipt["registration_sha256"]!=sha(args.registration):
            raise ValueError("cache binding mismatch")
        cached=np.load(args.cache,allow_pickle=False)
    try:
        for i,r in enumerate(train):
            p=_episode_path(path.parent,r["path"])
            if sha(p)!=r["sha256"]:raise ValueError("training episode changed")
            with np.load(p,allow_pickle=False) as a:
                rgb=a["rgb"];proprio=a["proprio"].copy();actions=a["actions"].copy();times=a["timestamps"].copy()
            if np.max(abs(np.diff(times)-.1))>1e-4:raise ValueError("unexpected tick interval")
            if cached is None:
                labels=[qualified_target(frame) for frame in rgb]
                c=np.array([x["centroid"] if x["accepted"] else [0.,0.] for x in labels])
                valid=np.array([x["accepted"] for x in labels]);spread=np.array([x["threshold_spread"] if x["accepted"] else 0. for x in labels])
            else:
                c=cached[r["episode_id"]+"_centroid"];valid=cached[r["episode_id"]+"_valid"];spread=cached[r["episode_id"]+"_spread"]
            for key,value in (("centroid",c),("valid",valid),("spread",spread)):cacheout[r["episode_id"]+"_"+key]=value
            report["opened_train_files"].append({"path":r["path"],"sha256":r["sha256"]})
            labels_summary.append({"episode":r["episode_id"],"role":roles[r["episode_id"]],"frames":len(c),
                "valid":int(valid.sum()),"threshold_spread_quantiles":np.quantile(spread[valid],[.5,.95,1]).tolist() if valid.any() else None})
            # Exact T42/T43 window multiplicities, distinct from probe anchors.
            for s in range(0,r["length"]-15,8):
                t=np.arange(s,s+13);ok=valid[t]&valid[t+4];mag=np.linalg.norm(c[t+4]-c[t],axis=1)
                parent_windows.append({"episode":r["episode_id"],"start":s,"eligible_H4_endpoints":int(valid[t+4].sum()),
                    "qualified_endpoint_pairs":int(ok.sum()),"moving5_pairs":int((ok&(mag>5)).sum())})
            for h in reg["horizons"]:
                d=temporal_examples(c,valid,proprio,actions,h,reg["stride"])
                if d is None:continue
                d["episode"]=np.repeat(r["episode_id"],len(d["anchor"]));d["role"]=np.repeat(roles[r["episode_id"]],len(d["anchor"]))
                d["uncertainty"]=spread[d["anchor"]]+spread[d["anchor"]+h];tables[h].append(d)
            if (i+1)%24==0:print(json.dumps({"phase":"labels","episodes":i+1}),flush=True)
        if cached is None:
            np.savez_compressed(args.output/"labels.npz",**cacheout)
            save(args.output/"cache_receipt.json",{"sha256":sha(args.output/"labels.npz"),"registration_sha256":sha(args.registration)})
        report["labels"]=labels_summary
        report["label_acceptance"]=sum(x["valid"] for x in labels_summary)/sum(x["frames"] for x in labels_summary)
        report["parent_window_support"]={"windows":len(parent_windows),"H4_endpoint_exposures":len(parent_windows)*13,
            **{k:sum(r[k] for r in parent_windows) for k in ("eligible_H4_endpoints","qualified_endpoint_pairs","moving5_pairs")}}
        save(args.output/"window_support.json",{"rows":parent_windows})
        predictions={}
        for h,blocks in tables.items():
            d={k:np.concatenate([r[k] for r in blocks]) for k in blocks[0]}
            masks={role:d["role"]==role for role in partitions}
            hist=d["history"];full=np.c_[hist,d["future"]];shuffled=full.copy()
            for e in sorted(set(d["episode"])):
                ix=np.flatnonzero(d["episode"]==e)
                shuffled[ix,hist.shape[1]:]=np.roll(d["future"][ix],max(1,len(ix)//2),axis=0)
            result={"coverage":{k:coverage({key:value[m] for key,value in d.items()}) for k,m in masks.items()},
                "baselines":{"persistence":stratified(np.zeros_like(d["target"]),d,masks["audit"]),
                             "constant_velocity":stratified(d["velocity"],d,masks["audit"])},"probes":{}}
            for arm,x in (("history",hist),("history_future",full)):
                selected,norm=select_probe(x,d["target"],d["role"],d["episode"],reg["seed"],
                    queries={"reassigned_future":shuffled} if arm=="history_future" else {})
                result["probes"][arm]={}
                for family,item in selected.items():
                    pred=item["prediction"];key=f"H{h}_{arm}_{family}";predictions[key]=pred
                    result["probes"][arm][family]={"selected":item["selected"],"candidates":item["candidates"],
                        "audit":stratified(pred,d,masks["audit"]),
                        "fit":stratified(pred,d,masks["fit"])}
                    for name,q in item["queries"].items():
                        predictions[key+"_"+name]=q
                        result["probes"][arm][family][name]=stratified(q,d,masks["audit"])
                print(json.dumps({"phase":"probes","H":h,"arm":arm}),flush=True)
            for key in ("target","episode","role","anchor","proximity","block","uncertainty"):predictions[f"H{h}_{key}"]=d[key]
            result["conditional_gain"]={}
            for family in ("ridge","mlp"):
                base=result["probes"]["history"][family]["audit"]["all"]["episode_mse"]
                action=result["probes"]["history_future"][family]["audit"]["all"]["episode_mse"]
                result["conditional_gain"][family]=bootstrap_gain(base,action,reg["seed"],reg["bootstrap_repeats"])
            report["horizons"][str(h)]=result
        np.savez_compressed(args.output/"probe_predictions.npz",**predictions)
        main_h=report["horizons"]["4"];audit=main_h["coverage"]["audit"];gain=main_h["conditional_gain"]["mlp"]
        probe=main_h["probes"]["history_future"]["mlp"]
        ratio=(probe["reassigned_future"]["all"]["episode_macro_rms"]/probe["audit"]["all"]["episode_macro_rms"])**2
        report["decision_checks"]={"label_acceptance_at_least_95pct":report["label_acceptance"]>=.95,
            "audit_at_least20_episodes":audit["episodes"]>=20,
            "moving_audit_at_least100_samples10_episodes":audit["moving"]["5.0"]["samples"]>=100 and audit["moving"]["5.0"]["episodes"]>=10,
            "MLP_relative_MSE_gain_at_least5pct":gain["gain"]>=.05,
            "paired_episode_bootstrap_lower_above_zero":gain["bootstrap_95_interval"][0]>0,
            "reassigned_future_MSE_ratio_at_least1p05":ratio>=1.05}
        report["reassigned_future_MSE_ratio"]=ratio
        report["bounded_predictive_support"]=all(report["decision_checks"].values())
        report["causal_action_identification"]=False;report["main_model_or_control_gate_passed"]=False
        report["status"]="measured"
    except Exception as e:
        report["status"]="failed";report["error"]={"type":type(e).__name__,"message":str(e)};raise
    finally:
        if cached is not None:cached.close()
        report["elapsed_seconds"]=time.time()-started;save(args.output/"result.json",report)
if __name__=="__main__":main()
