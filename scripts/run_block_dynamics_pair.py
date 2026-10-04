"""Bounded paired dynamics pilot with a CUDA/HF recovery gate.

Explicit immutable bindings are required. Operational tensor files remain on the
execution host and private Hub. Native audit caches are evaluation-only inputs.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time,subprocess,gc
from pathlib import Path
from copy import deepcopy
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from aistheion.models import ModelConfig,AistheionModel
from aistheion.training.block_dynamics import BlockDynamicsTrainer,TargetWindowDataset,fork_parent_state,module_hash
from aistheion.training.checkpoints import load_snapshot,save_snapshot,HubSyncConfig,sync_snapshot,download_snapshot,export_inference,load_weights
from aistheion.training.engine import precision_context,seed_all,rng_state,restore_rng
from aistheion.control.block_goal import GoalReadout,block_goal_cost,rms
from aistheion.control.latent_mpc import imagine_latent
from qualify_block_dynamics import flatten_grad,frozen_hash,equal
from qualify_block_goal import score
from safetensors.torch import load_file

def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x",encoding="utf-8") as f:json.dump(x,f,indent=2,allow_nan=False)
def state_hash(value):
    h=hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            h.update(str((str(x.dtype),tuple(x.shape))).encode())
            h.update(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=lambda k:(type(k).__name__,str(k))):
                h.update(repr(k).encode());visit(x[k])
        elif isinstance(x,(list,tuple)):
            h.update(type(x).__name__.encode())
            for y in x:visit(y)
        else:h.update(repr(x).encode())
    visit(value);return h.hexdigest()

def validate_recipe(recipe):
    common=recipe["common"]
    required={"batch_size":32,"precision":"bf16","device":"cuda","additional_updates":200,
              "checkpoint_every":100,"scheduler":"constant","lr":.00003,"context":16,"stride":8}
    if any(common.get(k)!=v for k,v in required.items()):raise ValueError("registered common recipe differs")
    if recipe["arms"]!={"control":{"block_weight":0},"treatment":{"block_weight":1.9375441136403302}}:
        raise ValueError("registered treatment differs")

def load_context(binding,root):
    for p,h in binding["source_sha256"].items():
        if sha(ROOT/p)!=h:raise ValueError("source binding changed: "+p)
    for name,spec in binding["assets"].items():
        if sha(root/spec["file"])!=spec["sha256"]:raise ValueError("asset binding changed: "+name)
    recipe=read(ROOT/binding["recipe"]);validate_recipe(recipe)
    if sha(ROOT/binding["recipe"])!=binding["recipe_sha256"]:raise ValueError("recipe identity differs")
    parent_spec=binding["parent"]
    parent=download_snapshot(repo_id=binding["hf_repo"],commit_oid=parent_spec["commit_oid"],
        remote_path=parent_spec["snapshot"],cache_dir=root/"hf_parent")
    config=read(parent/"config.json");model=AistheionModel(ModelConfig(**config["model"]))
    state=load_snapshot(parent,model,trusted=True)
    for name,h in parent_spec["payload_sha256"].items():
        if sha(parent/name)!=h:raise ValueError("parent checkpoint changed")
    weights=load_file(str(root/binding["assets"]["readout"]["file"]))
    head=GoalReadout(weights["mean"],weights["scale"],"mlp");head.load_state_dict(weights)
    head.eval().requires_grad_(False)
    if module_hash(head)!=binding["readout_state_sha256"]:raise ValueError("readout state differs")
    manifest=root/binding["manifest"]
    if sha(manifest)!=binding["manifest_sha256"]:raise ValueError("manifest differs")
    dataset=TargetWindowDataset(manifest,state["contract"])
    identity={"model_sha256":sha(parent/"model.safetensors"),"trainer_sha256":sha(parent/"trainer_state.pt")}
    def make(arm):
        t=BlockDynamicsTrainer(deepcopy(model),dataset,deepcopy(head),
            block_weight=recipe["arms"][arm]["block_weight"],parent_identity=identity,
            seed=config["seed"],batch_size=32,lr=state["optimizer"]["param_groups"][0]["lr"],
            weight_decay=config["weight_decay"],grouped_weight_decay=True,device="cuda",precision="bf16",
            prediction_weight=config["prediction_weight"],policy_weight=config["policy_weight"],
            clip_norm=config["clip_norm"],objective=config["objective"],scheduler="constant")
        fork_parent_state(t,state)
        t.contract["paired_execution"]={"binding_sha256":binding["binding_identity"],
            "fixed_additional_updates":200,"readout_asset_sha256":binding["assets"]["readout"]["sha256"]}
        return t
    return make,dataset

def fingerprint(t,metrics):
    return {"model":module_hash(t.model),"optimizer":state_hash(t.optimizer.state_dict()),
        "sampler":state_hash(t.stream.state_dict()),"rng":state_hash(rng_state()),
        "scheduler":state_hash(t.scheduler.state_dict()),
        "metrics":{k:metrics[k] for k in ("total","base_total","block_prediction","latent_prediction","gradient_norm","lr")}}

def checkpoint(t,folder,repo,prefix,final=False):
    path=save_snapshot(folder,step=t.step_number,model=t.model,trainer_state=t.state_dict(),config=t.contract)
    receipt=sync_snapshot(path,HubSyncConfig(enabled=True,repo_id=repo,path_prefix=prefix),
                          refs=("latest","final") if final else ("latest",))
    return path,receipt

def native_evaluate(model,head,root,binding):
    cases=read(root/binding["assets"]["cases"]["file"])["cases"]
    rows=[]
    with np.load(root/binding["assets"]["features"]["file"],allow_pickle=False) as cache,torch.no_grad():
        for i,case in enumerate(cases):
            def get(name):return torch.from_numpy(cache[f"case{i:02d}_{name}"]).to("cuda")
            belief=get("belief");actual=get("actual");goal=get("goal");relative=get("relative");actions=get("actions")
            xy=head(actual);anchor=head(get("anchor"));truth=get("image_xy")
            pred=imagine_latent(model,belief.expand(len(actions),-1),actions)["latent"][:,-1]
            zero=imagine_latent(model,belief.expand(len(actions),-1),torch.zeros_like(actions))["latent"][:,-1]
            # Reverse future time only; the entire observed prefix stays fixed.
            shuffled=imagine_latent(model,belief.expand(len(actions),-1),actions.flip(1))["latent"][:,-1]
            penalty=.001*relative.square().mean((1,2))
            costs={"original_realized":(actual-goal).square().mean(-1)+penalty,
                   "original_predicted":(pred-goal).square().mean(-1)+penalty,
                   "readout_realized":block_goal_cost(head,actual,goal,relative),
                   "readout_predicted":block_goal_cost(head,pred,goal,relative)}
            values={"actual":xy,"predicted":head(pred),"zero":head(zero),"shuffled":head(shuffled),
                    "persistence":anchor.expand(len(actions),-1)}
            rows.append({**case,"xy":{k:v.cpu().tolist() for k,v in values.items()},
                "scores":{k:score(v.cpu().numpy(),case["physical_distances"]) for k,v in costs.items()},
                "latent_prediction_mse":(pred-actual).square().mean(-1).cpu().tolist(),
                "latent_persistence_mse":(get("anchor")-actual).square().mean(-1).cpu().tolist(),
                "parent_prediction_max_gap":float((pred-get("parent_predicted")).abs().max())})
    strata={}
    for stratum in ("all","contact","no_contact","moving","stationary"):
        truths=[];preds={k:[] for k in rows[0]["xy"]};latent=[];persist=[]
        for row in rows:
            mask=np.ones(41,dtype=bool)
            if stratum in ("contact","no_contact"):mask=np.array(row["contact"][:41])==(stratum=="contact")
            if stratum in ("moving","stationary"):mask=np.array(row["moving"][:41])==(stratum=="moving")
            truths.extend(np.array(row["image_xy"][:41])[mask])
            for k in preds:preds[k].extend(np.array(row["xy"][k][:41])[mask])
            latent.extend(np.array(row["latent_prediction_mse"][:41])[mask])
            persist.extend(np.array(row["latent_persistence_mse"][:41])[mask])
        strata[stratum]={"candidates":len(truths),"rms":{k:rms(v,truths) for k,v in preds.items()} if truths else {},
                         "latent_prediction_mse":float(np.mean(latent)) if latent else None,
                         "latent_persistence_mse":float(np.mean(persist)) if persist else None}
    costs={}
    for k in rows[0]["scores"]:
        corr=[r["scores"][k]["correlation"] for r in rows if r["scores"][k]["correlation"] is not None]
        costs[k]={"median_correlation":float(np.median(corr)) if corr else None,
                  "mean_regret":float(np.mean([r["scores"][k]["regret"] for r in rows]))}
    return {"rows":rows,"strata":strata,"costs":costs,"closed_loop_promoted":False,
            "coordinate_source":"sealed CPU T36 frozen features; dynamics/readout FP32 CUDA"}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binding",type=Path,required=True);ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--phase",choices=("preflight","pair","recover"),required=True)
    ap.add_argument("--arm",choices=("control","treatment"));ap.add_argument("--receipt",type=Path)
    a=ap.parse_args();binding=read(a.binding)
    if binding["registered_unix"]>=time.time():raise ValueError("prior registration required")
    # Identity excludes its own hash field.
    from aistheion.training.engine import digest_json
    if digest_json({k:v for k,v in binding.items() if k!="binding_identity"})!=binding["binding_identity"]:
        raise ValueError("binding identity differs")
    if not os.environ.get("HF_TOKEN"):raise ValueError("authorized HF credential required")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise ValueError("CUDA BF16 required")
    torch.set_num_threads(6);seed_all(1211);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    a.output.mkdir(parents=True,exist_ok=False)
    make,dataset=load_context(binding,a.root)
    report={"status":"running","phase":a.phase,"binding_identity":binding["binding_identity"],"started_unix":time.time(),
            "torch":str(torch.__version__),"gpu":torch.cuda.get_device_name(),"arms":{}}
    try:
        if a.phase=="preflight":
            weights=load_file(str(a.root/binding["assets"]["readout"]["file"]))
            durable=GoalReadout(weights["mean"],weights["scale"],"mlp");durable.load_state_dict(weights)
            exported=export_inference(a.root/"spool"/"readout",step=1000,model=durable,
                config={"kind":"T41_frozen_readout","state_sha256":binding["readout_state_sha256"]})
            head_receipt=sync_snapshot(exported,HubSyncConfig(enabled=True,repo_id=binding["hf_repo"],
                path_prefix=binding["hf_prefix"]+"/readout"),refs=("final",))
            restored=download_snapshot(repo_id=binding["hf_repo"],commit_oid=head_receipt["commit_oid"],
                remote_path=head_receipt["snapshot"],cache_dir=a.root/"head_recovery")
            load_weights(restored,durable)
            if module_hash(durable)!=binding["readout_state_sha256"]:raise ValueError("HF readout differs")
            report["readout_hf_receipt"]=head_receipt
        if a.phase=="recover":
            receipt=read(a.receipt);t=make(a.arm)
            snap=download_snapshot(repo_id=binding["hf_repo"],commit_oid=receipt["commit_oid"],
                remote_path=receipt["snapshot"],cache_dir=a.root/"recovery_cache")
            state=load_snapshot(snap,t.model,trusted=True,expected_config=t.contract);t.load_state_dict(state)
            row=t.step();report["next_update"]=fingerprint(t,row);report["status"]="recovered"
        elif a.phase=="preflight":
            t=make("treatment")
            batch={k:v.to("cuda") if torch.is_tensor(v) else v for k,v in t.stream.next().items()}
            params=[p for p in t.model.parameters() if p.requires_grad]
            base,aux,_,_,out=t.components(batch)
            gb=flatten_grad(base,params);ga=flatten_grad(aux,params);totalgrad=gb+t.block_weight*ga
            with precision_context("cuda","bf16"):b16,a16,_,_,_=t.components(batch)
            ga16=flatten_grad(a16,params);gt16=flatten_grad(b16+t.block_weight*a16,params,False)
            def parity(g,h,x,y):
                return {"cosine":float(torch.dot(g,h)/(g.norm()*h.norm())),
                        "loss_relative_gap":float(abs(x.detach()-y.detach())/x.detach().abs().clamp_min(1e-8)),
                        "finite":bool(torch.isfinite(h).all()),"fp32_gradient_norm":float(g.norm())}
            report["auxiliary_parity"]=parity(ga,ga16,aux,a16)
            report["total_parity"]=parity(totalgrad,gt16,base+t.block_weight*aux,b16+t.block_weight*a16)
            for p in (report["auxiliary_parity"],report["total_parity"]):
                if not p["finite"] or p["cosine"]<.98 or p["loss_relative_gap"]>.1 or p["fp32_gradient_norm"]<=1e-12:
                    raise ValueError("CUDA precision/gradient gate failed")
            report["trainable_parameters"]=sum(p.numel() for p in params)
            del t,batch,params,base,aux,out,gb,ga,totalgrad,ga16,gt16,b16,a16
            gc.collect();torch.cuda.empty_cache()
            for arm in ("control","treatment"):
                t=make(arm);frozen=frozen_hash(t.model);head=module_hash(t.readout)
                t.step()
                _,receipt=checkpoint(t,a.root/"spool"/("preflight-"+arm),binding["hf_repo"],
                    binding["hf_prefix"]+"/preflight-"+arm)
                save(a.output/(arm+"_receipt.json"),receipt)
                expected=fingerprint(t,t.step())
                command=[sys.executable,"-B",str(Path(__file__).resolve()),"--binding",str(a.binding),
                    "--root",str(a.root),"--output",str(a.output/("recover-"+arm)),"--phase","recover",
                    "--arm",arm,"--receipt",str(a.output/(arm+"_receipt.json"))]
                with (a.output/(arm+"_recovery.log")).open("x") as log:
                    child=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=240,check=False)
                if child.returncode:raise RuntimeError("fresh-process HF recovery failed; inspect scoped log")
                actual=read(a.output/("recover-"+arm)/"result.json")["next_update"]
                if expected!=actual:raise ValueError("fresh-process next update differs")
                if frozen!=frozen_hash(t.model) or head!=module_hash(t.readout):raise ValueError("frozen coordinates changed")
                report["arms"][arm]={"hf_receipt":receipt,"next_update_exact":True,"fingerprint":expected}
                del t;gc.collect();torch.cuda.empty_cache()
            report["status"]="qualified_cuda_hf"
        else:
            pre=read(a.output.parent/"preflight"/"result.json")
            if pre["status"]!="qualified_cuda_hf" or pre["binding_identity"]!=binding["binding_identity"]:
                raise ValueError("same-binding CUDA/HF preflight required")
            endpoints={}
            t=make("control");t.model.eval()
            save(a.output/"native_parent.json",native_evaluate(t.model,t.readout,a.root,binding))
            del t;gc.collect();torch.cuda.empty_cache()
            for arm in ("control","treatment"):
                t=make(arm);frozen=frozen_hash(t.model);head=module_hash(t.readout)
                torch.cuda.reset_peak_memory_stats();rows=[];receipts=[]
                with (a.output/(arm+"_metrics.jsonl")).open("x") as log:
                    for step in range(1,201):
                        row=t.step();rows.append(row);log.write(json.dumps(row,allow_nan=False)+"\n");log.flush()
                        if step%100==0:
                            path,receipt=checkpoint(t,a.root/"spool"/arm,binding["hf_repo"],binding["hf_prefix"]+"/"+arm,step==200)
                            receipts.append(receipt)
                        if step%25==0:print(json.dumps({"arm":arm,"additional_updates":step}),flush=True)
                if frozen!=frozen_hash(t.model) or head!=module_hash(t.readout):raise ValueError("frozen state changed")
                endpoints[arm]=state_hash(t.stream.state_dict())
                t.model.eval()
                save(a.output/("native_"+arm+".json"),native_evaluate(t.model,t.readout,a.root,binding))
                report["arms"][arm]={"updates":len(rows),"final_step":t.step_number,"frozen_sha256":frozen,
                    "readout_sha256":head,"final_model_sha256":module_hash(t.model),"sampler_sha256":endpoints[arm],
                    "hf_receipts":receipts,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes":torch.cuda.max_memory_reserved(),
                    "median_step_seconds":float(np.median([x["step_seconds"] for x in rows[5:]])),
                    "total_step_seconds":sum(x["step_seconds"] for x in rows),
                    "window_exposures":sum(x["window_exposures"] for x in rows),
                    "transition_exposures":sum(x["transition_frames"] for x in rows)}
                del t;gc.collect();torch.cuda.empty_cache()
            if len(set(endpoints.values()))!=1:raise ValueError("paired sampler endpoints differ")
            report["status"]="paired_200_updates_complete"
    except Exception as exc:
        report["status"]="failed";report["error_type"]=type(exc).__name__;report["error"]=str(exc) if not "http" in str(exc).lower() else "network operation failed"
        raise
    finally:
        report["elapsed_seconds"]=time.time()-report["started_unix"]
        report["opened_train_episode_count"]=len(dataset.opened);save(a.output/"result.json",report)
if __name__=="__main__":main()
