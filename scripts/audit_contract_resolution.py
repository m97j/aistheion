"""Fit-only audit of H4 proprioception contracts and recorded step-search coverage."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from run_displacement_dynamics_pair import setup
from run_anchored_dynamics_pair import read,sha,save
from aistheion.training.block_dynamics import freeze_coordinates,module_hash
from aistheion.training.cached_h4 import core_outputs
from aistheion.diagnostics.contract_resolution import (
 normalize_agent_xy,validate_h4,proprio_units,constraint_slacks,secant_interval)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned input changed: "+p)
    args.output.mkdir(parents=True,exist_ok=False);started=time.time()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(6314)
    artifacts={};opened=[];source_rows=[];native_rows=[];rawxy=[];storedxy=[];source_targets=[]
    q=np.load(ROOT/reg["qualified_features"],allow_pickle=False)
    sf=np.load(ROOT/reg["source_features"],allow_pickle=False)
    sm=read(ROOT/reg["source_manifest"]);nm=read(ROOT/reg["collection_manifest"])
    control=sm["control_contract"]
    if control["coordinate_affine"]!="normalized = raw / 256 - 1" or control["loader_normalize"] or control["dt_seconds"]!=.1:
        raise ValueError("source normalization/control contract mismatch")
    source_fit=set(sf["episode"][sf["role"]=="fit"])
    source_index=set(int(x) for x in q["source_index"])
    for entry in sm["episodes"]:
        if entry["episode_id"] not in source_fit:continue
        if entry["split"]!="train":raise ValueError("nontrain source group")
        path=(ROOT/reg["source_manifest"]).parent/entry["path"]
        if sha(path)!=entry["sha256"]:raise ValueError("source episode hash changed")
        opened.append(str(path.relative_to(ROOT)).replace("\\","/"))
        with np.load(path,allow_pickle=False) as z:
            p,a,t=z["proprio"],z["actions"],z["timestamps"]
            ix=np.flatnonzero((sf["role"]=="fit")&(sf["episode"]==entry["episode_id"]))
            if not set(ix)<=source_index:raise ValueError("source qualified fit membership mismatch")
            anchors=sf["anchor"][ix].astype(int)
            target,actions=validate_h4(p,a,t,anchors)
            if np.any(abs(p)>1) or np.any(abs(a)>1):raise ValueError("source model coordinates outside declared geometry")
            source_targets.extend(target)
            source_rows.append({"episode":entry["episode_id"],"windows":len(ix),"observations":len(p),
                                "time_error_max":float(np.max(abs(t[anchors+4]-t[anchors]-.4)))})
    sample=None;native_count=0
    for entry in nm["groups"]:
        if entry["role"]!="fit":continue
        path=(ROOT/reg["collection_manifest"]).parent/entry["path"]
        receipt=path.with_suffix(".json")
        if sha(path)!=entry["sha256"] or sha(receipt)!=entry["receipt_sha256"]:raise ValueError("native payload changed")
        opened.extend([str(p.relative_to(ROOT)).replace("\\","/") for p in (path,receipt)])
        evidence=read(receipt)
        with np.load(path,allow_pickle=False) as z:
            prefix=z["prefix_proprio"];future=z["future_proprio"];actions=z["actions"];times=z["timestamps"]
            prefix_raw=np.array([x["state"][:2] for x in evidence["prefix_trace"]])
            future_raw=np.array([[x["state"][:2] for x in candidate["trace"]] for candidate in evidence["candidate_traces"]])
            command=np.array([[x["action"] for x in candidate["trace"]] for candidate in evidence["candidate_traces"]],dtype=np.float32)
            np.testing.assert_array_equal(prefix,normalize_agent_xy(prefix_raw))
            np.testing.assert_array_equal(future,normalize_agent_xy(future_raw))
            np.testing.assert_array_equal(actions,command)
            rawxy.extend(prefix_raw);rawxy.extend(future_raw.reshape(-1,2))
            storedxy.extend(prefix);storedxy.extend(future.reshape(-1,2))
            keep=np.flatnonzero(z["future_valid"][:,-1]&z["prefix_valid"][2])
            qi=q["native_index"][q["native_group"]==entry["group_id"]]
            np.testing.assert_array_equal(qi,keep)
            for index in keep:
                pp=np.concatenate((prefix,future[index]));aa=np.concatenate((z["prefix_actions"],actions[index]))
                target,window=validate_h4(pp,aa,times,np.array([2]))
                np.testing.assert_array_equal(target[0],future[index,-1])
                np.testing.assert_array_equal(window[0],actions[index])
            native_rows.append({"group":entry["group_id"],"valid_endpoints":len(keep),"observations_checked":3+future.shape[0]*4})
            native_count+=len(keep)
            if sample is None:
                sample={"group":entry["group_id"],"actions":actions[keep[:2]].copy(),"target":future[keep[:2],-1].copy()}
    if len(native_rows)!=48 or native_count!=2351 or set(x["episode"] for x in source_rows)!=source_fit:
        raise ValueError("fit population mismatch")
    artifacts["native_trace_xy"]=np.array(rawxy);artifacts["native_stored_xy"]=np.array(storedxy)
    artifacts["source_fit_h4_proprio_targets"]=np.array(source_targets)
    sf.close();q.close()
    # Structural forward/gradient check only: no optimizer or historical endpoint replay.
    parent,head=setup(reg);before=module_hash(parent);headbefore=module_hash(head)
    names=freeze_coordinates(parent)
    if any(not n.startswith(("transition.","latent_predictor.")) for n in names):raise ValueError("unexpected trainable module")
    if any(p.requires_grad for p in parent.proprio_head.parameters()):raise ValueError("proprio head must be frozen")
    with np.load(ROOT/reg["native_beliefs"],allow_pickle=False) as z:
        belief=z["belief"][list(z["group"]).index(sample["group"])]
    b=torch.tensor(np.repeat(belief[None],2,axis=0),dtype=torch.float32)
    a=torch.tensor(sample["actions"],dtype=torch.float32);target=torch.tensor(sample["target"],dtype=torch.float32)
    z,p=core_outputs(parent,b,a)
    rolled=b[:,None]
    for i in range(4):rolled=rolled+parent.transition(torch.cat((rolled,a[:,i:i+1]),dim=-1))
    mz=parent.latent_predictor(rolled[:,0]);mp=parent.proprio_head(rolled[:,0])
    if not torch.equal(z,mz) or not torch.equal(p,mp):raise ValueError("manual four-step path mismatch")
    params=[(n,w) for n,w in parent.named_parameters() if w.requires_grad]
    prop_loss=(p-target).square().mean()
    pg=torch.autograd.grad(prop_loss,[w for _,w in params],retain_graph=True,allow_unused=True)
    zg=torch.autograd.grad(head(z).square().mean(),[w for _,w in params],allow_unused=True)
    def summarize(gradients):
        return {prefix:{"norm":float(np.sqrt(sum(float(g.detach().double().square().sum()) for (n,_),g in zip(params,gradients) if n.startswith(prefix) and g is not None))),
                        "unused_tensors":sum(g is None for (n,_),g in zip(params,gradients) if n.startswith(prefix)),
                        "tensors":sum(n.startswith(prefix) for n,_ in params)}
                for prefix in ("transition.","latent_predictor.")}
    propgrad,xygrad=summarize(pg),summarize(zg)
    if propgrad["transition."]["norm"]<=0 or propgrad["latent_predictor."]["unused_tensors"]!=propgrad["latent_predictor."]["tensors"]:
        raise ValueError("proprio gradient path mismatch")
    if any(x["norm"]<=0 for x in xygrad.values()):raise ValueError("position readout gradient path missing")
    if module_hash(parent)!=before or module_hash(head)!=headbefore:raise ValueError("audit mutated model")
    artifacts["manual_latent"]=mz.detach().numpy();artifacts["cached_latent"]=z.detach().numpy()
    artifacts["manual_proprio"]=mp.detach().numpy();artifacts["cached_proprio"]=p.detach().numpy()
    actual=read(ROOT/reg["T62_result"]);slack_checks=0;search={}
    for arm,result in actual["results"].items():
        trial=result["trials"]["block"]["trial"];rows=[]
        for step in trial["trace"]:
            slacks={}
            for role,m in step["metrics"].items():
                s=constraint_slacks(trial["before"][role],m,step["norm"],result["radius"])
                if {k:v>=0 for k,v in s.items()}!=step["checks"][role]:raise ValueError("T62 decision reconstruction mismatch")
                slack_checks+=len(s);slacks.update({role+"/"+k:v for k,v in s.items()})
            rows.append({"alpha":step["alpha"],"slacks":slacks,"observed_pass":all(v>=0 for v in slacks.values())})
        rows.sort(key=lambda x:x["alpha"]);intervals=[]
        for left,right in zip(rows,rows[1:]):
            intervals.append({"bracket":[left["alpha"],right["alpha"]],
                             **secant_interval(left["alpha"],left["slacks"],right["alpha"],right["slacks"])})
        units={role:{d:proprio_units(m[d]["proprio_mse"]) for d in ("source","native")} for role,m in trial["before"].items()}
        search[arm]={"recorded_scales":rows,"secant_intervals":intervals,"proprio_units":units,
                     "new_scales_evaluated":0}
    np.savez_compressed(args.output/"arrays.npz",**artifacts)
    out={"schema":"aistheion.contract-resolution.v1","unit":"T63","registration_sha256":sha(args.registration),
      "data":{"native":native_rows,"source":source_rows,"native_valid_endpoints":native_count,
              "native_observations_checked":len(rawxy),"source_fit_windows":len(source_targets),"opened_fit_payloads":opened,
              "source_original_parquet_video_redecoded":False},
      "model":{"parent_hash_unchanged":before,"readout_hash_unchanged":headbefore,
               "trainable_names":names,"manual_H4_exact":True,"proprio_gradient":propgrad,"position_gradient":xygrad,
               "probe_scope":"two cached native-fit examples at original parent, not endpoint gradient diagnosis"},
      "search":search,"slack_checks":slack_checks,"new_optimizer_steps":0,"new_scales_evaluated":0,
      "arrays_sha256":sha(args.output/"arrays.npz"),"elapsed_seconds":time.time()-started}
    save(args.output/"result.json",out)
    print(json.dumps({"phase":"complete","native_observations":len(rawxy),"source_windows":len(source_targets),"slack_checks":slack_checks,
       "seconds":out["elapsed_seconds"],"intervals":{k:v["secant_intervals"] for k,v in search.items()}},indent=2),flush=True)
if __name__=="__main__":main()
