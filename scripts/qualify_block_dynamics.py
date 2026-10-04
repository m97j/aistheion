"""CPU engineering qualification for the frozen-coordinate T42 training branch."""
from __future__ import annotations
import argparse,io,json,hashlib,sys,time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"scripts"))
from qualify_block_goal import train_readout
from aistheion.models import ModelConfig,AistheionModel
from aistheion.training.checkpoints import load_snapshot
from aistheion.training.block_dynamics import (BlockDynamicsTrainer,TargetWindowDataset,
    fork_parent_state,module_hash,block_prediction_loss)
from aistheion.training.engine import precision_context
from aistheion.control.latent_mpc import imagine_latent


def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    encoded=json.dumps(x,indent=2,allow_nan=False)
    with Path(p).open("x",encoding="utf-8") as f:f.write(encoded+"\n")
def flatten_grad(loss,params,retain=True):
    grad=torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).detach().flatten().float() for p,g in zip(params,grad)])
def equal(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b
def frozen_hash(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        if not k.startswith(("transition.","latent_predictor.")):h.update(k.encode());h.update(v.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--registration",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();reg=read(args.registration)
    if args.output.exists() or reg["registered_unix"]>=time.time():raise ValueError("prior registration and fresh output required")
    for group in ("source_sha256","input_sha256"):
        for p,h in reg[group].items():
            if sha(ROOT/p)!=h:raise ValueError("pinned identity changed: "+p)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    report={"status":"running","registration_sha256":sha(args.registration),"started_unix":time.time(),"torch":torch.__version__}
    try:
        parent=ROOT/reg["parent_snapshot"];config=read(parent/"config.json")
        model=AistheionModel(ModelConfig(**config["model"]))
        state=load_snapshot(parent,model,trusted=True)
        prior_reg=read(ROOT/reg["readout_registration"])
        with np.load(ROOT/reg["readout_features"],allow_pickle=False) as cache:
            head,fit=train_readout(cache["T36"],cache["targets"],cache["roles"].tolist(),prior_reg)
        if fit!=read(ROOT/reg["readout_selection"])["fit"]["T36"]:raise ValueError("T41 readout does not recover exactly")
        dataset=TargetWindowDataset(ROOT/reg["manifest"],state["contract"])
        identity={"model_sha256":sha(parent/"model.safetensors"),"trainer_sha256":sha(parent/"trainer_state.pt")}
        def make(weight):
            trainer=BlockDynamicsTrainer(deepcopy(model),dataset,deepcopy(head),block_weight=weight,parent_identity=identity,
                seed=config["seed"],batch_size=2,lr=state["optimizer"]["param_groups"][0]["lr"],
                weight_decay=config["weight_decay"],grouped_weight_decay=True,device="cpu",precision="fp32",
                prediction_weight=config["prediction_weight"],policy_weight=config["policy_weight"],
                clip_norm=config["clip_norm"],objective=config["objective"],scheduler="constant")
            fork_parent_state(trainer,state,qualification_microbatch=True)
            return trainer
        probe=make(0.)
        params=[p for p in probe.model.parameters() if p.requires_grad]
        report["parent"]={"step":state["step"],"optimizer_states":len(state["optimizer"]["state"]),
            "group_sizes":[len(g["params"]) for g in state["optimizer"]["param_groups"]],
            "terminal_lr":[g["lr"] for g in state["optimizer"]["param_groups"]],
            "sampler_cursor":state["sampler"]["cursor"],"sampler_epoch":state["sampler"]["epoch"],
            "full_sampler_order_retained":True,"parent_exact_resume":False}
        report["trainable_parameters"]=sum(p.numel() for p in params)
        calibration=[];first=None
        for i in range(4):
            batch=probe.stream.next()
            if first is None:first=deepcopy(batch)
            base,extra,_,_,out=probe.components(batch)
            gb=flatten_grad(base,params);ge=flatten_grad(extra,params)
            nb,ne=float(gb.norm()),float(ge.norm())
            if min(nb,ne)<=1e-12 or not torch.isfinite(gb).all() or not torch.isfinite(ge).all():raise ValueError("unusable gradient calibration")
            calibration.append({"batch":i,"episode_ids":batch["episode_id"],"starts":batch["start_index"].tolist(),
                "base_loss":float(base.detach()),"block_loss":float(extra.detach()),
                "base_gradient_norm":nb,"block_gradient_norm":ne,"cosine":float(torch.dot(gb,ge)/(nb*ne)),
                "ratio":nb/ne,"valid_targets":int(batch["block_centroid_valid"][:,4:].sum())})
        weight=float(np.clip(.25*np.median([r["ratio"] for r in calibration]),.01,100.))
        report["calibration"]={"rule":"clip(0.25 * median(base_grad_norm / unweighted_block_grad_norm),0.01,100); first8 parent-next windows only",
            "batches":calibration,"block_weight":weight,"cpu_fp32_only":True}
        print(json.dumps({"phase":"calibrated","weight":weight,"trainable":report["trainable_parameters"]}),flush=True)
        # Causal alignment and action interventions use the same observed belief.
        base,extra,_,_,out=probe.components(first)
        reference=out["next_latent"][:,0].detach().clone()
        changed=deepcopy(first);changed["rgb"][:,1:]=1-changed["rgb"][:,1:]
        modified=probe.components(changed)[-1]["next_latent"][:,0].detach()
        causal_gap=float((reference-modified).abs().max())
        manual=imagine_latent(probe.model,out["belief"][:,0].detach(),first["actions"][:,:4])["latent"][:,-1]
        manual_gap=float((manual-reference).abs().max())
        if causal_gap>1e-6 or manual_gap>1e-5:raise ValueError("time/candidate alignment failed")
        intervention={}
        for kind,acts in (("actual",first["actions"]),("zero",torch.zeros_like(first["actions"])),("shuffle",first["actions"].flip(1))):
            fake={**out,"next_latent":probe.model.predict_horizon(out["belief"],acts,4)}
            loss,metrics=block_prediction_loss(fake,first,head)
            intervention[kind]={"loss":float(loss.detach()),"rms":float(metrics["block_rms_canvas"])}
        # FP32 readout/target arithmetic is retained inside BF16 model computation.
        g32=flatten_grad(extra,params)
        with precision_context("cpu","bf16"):_,low,_,_,_=probe.components(first)
        g16=flatten_grad(low,params,False)
        cosine=float(torch.dot(g32,g16)/(g32.norm()*g16.norm()))
        relative=float(abs(low.detach()-extra.detach())/extra.detach().clamp_min(1e-8))
        report["precision"]={"cpu_bf16_loss_relative_difference":relative,"aux_gradient_cosine":cosine,
            "finite":bool(torch.isfinite(g16).all()),"cuda_checked":False}
        if not torch.isfinite(g16).all() or cosine<.98 or relative>.1:raise ValueError("CPU BF16 qualification failed")
        # Local finite difference through the actual frozen MLP, not its parameters.
        z=out["next_latent"].detach().clone().requires_grad_()
        loss,_=block_prediction_loss({**out,"next_latent":z},first,head)
        gradient=torch.autograd.grad(loss,z)[0];direction=gradient/gradient.norm()
        eps=.01
        plus=block_prediction_loss({**out,"next_latent":z.detach()+eps*direction},first,head)[0]
        minus=block_prediction_loss({**out,"next_latent":z.detach()-eps*direction},first,head)[0]
        fd=float((plus-minus)/(2*eps));analytic=float((gradient*direction).sum())
        derivative_error=abs(fd-analytic)/max(abs(analytic),1e-8)
        if derivative_error>.02:raise ValueError("actual readout directional derivative failed")
        report["alignment"]={"future_rgb_to_first_prediction_max_difference":causal_gap,
            "manual_H4_prediction_max_difference":manual_gap,"directional_derivative_relative_error":derivative_error,
            "action_interventions":intervention}
        # Construct both arms from the identical parent. These are only 2-update CPU checks.
        report["arms"]={}
        for name,w in (("control",0.),("treatment",weight)):
            trainer=make(w);frozen_before=frozen_hash(trainer.model);head_before=module_hash(trainer.readout)
            moment_before=deepcopy(trainer.optimizer.state_dict());metrics=[]
            for step in range(2):
                metrics.append(trainer.step())
                if step==0:
                    memory=io.BytesIO();torch.save({"model":trainer.model.state_dict(),"trainer":trainer.state_dict()},memory)
                    memory.seek(0);saved=torch.load(memory,map_location="cpu",weights_only=True)
            if frozen_before!=frozen_hash(trainer.model) or head_before!=module_hash(trainer.readout):raise ValueError("frozen coordinates changed")
            rebuilt=make(w);rebuilt.model.load_state_dict(saved["model"]);rebuilt.load_state_dict(saved["trainer"]);resumed=rebuilt.step()
            if module_hash(rebuilt.model)!=module_hash(trainer.model) or not equal(rebuilt.optimizer.state_dict(),trainer.optimizer.state_dict()) or not equal(rebuilt.stream.state_dict(),trainer.stream.state_dict()):
                raise ValueError("in-memory serialized branch resume mismatch")
            for key in ("total","base_total","block_prediction","latent_prediction","gradient_norm","lr"):
                if metrics[-1][key]!=resumed[key]:raise ValueError("resumed metric differs: "+key)
            after=trainer.optimizer.state_dict()
            frozen_ids=[];active_ids=[]
            for group,live in zip(moment_before["param_groups"],trainer.optimizer.param_groups):
                for ident,param in zip(group["params"],live["params"]):
                    (active_ids if param.requires_grad else frozen_ids).append(ident)
            frozen_moments=all(equal(moment_before["state"].get(i),after["state"].get(i)) for i in frozen_ids)
            if not frozen_moments:raise ValueError("optimizer changed frozen slots")
            report["arms"][name]={"weight":w,"steps":metrics,"resume_exact":True,"final_model_sha256":module_hash(trainer.model),
                "frozen_state_sha256":frozen_before,"readout_sha256":head_before,"frozen_optimizer_slots_unchanged":True,
                "sampler_cursor_after":trainer.stream.cursor,"contract":trainer.contract}
            print(json.dumps({"phase":"arm_qualified","arm":name,"step":trainer.step_number}),flush=True)
        report["opened_train_episode_files"]=sorted(dataset.opened)
        report["cuda_training_ready"]=False
        report["status"]="qualified_cpu"
    except Exception as e:
        report["status"]="failed";report["error"]={"type":type(e).__name__,"message":str(e)};raise
    finally:
        report["elapsed_seconds"]=time.time()-report["started_unix"];save(args.output,report)


if __name__=="__main__":main()
