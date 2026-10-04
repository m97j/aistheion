"""Registered unbiased mean-control qualification and bounded matched comparison."""
from pathlib import Path
from copy import deepcopy
import argparse,io,json,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from run_anchored_dynamics_pair import read,sha,save,arrays,assemble,subset,equal,predict,scores
from run_displacement_dynamics_pair import setup,legacy_evaluate
from run_diverse_dynamics_pair import qualify as qualify_sampler
from aistheion.training.block_dynamics import freeze_coordinates,module_hash
from aistheion.training.cached_h4 import core_outputs,parameter_gradient,frozen_hash
from aistheion.training.mean_control_h4 import MeanControlledH4Trainer,slot_mean_loss,components
from aistheion.models.objectives import latent_loss_terms,ObjectiveConfig
from aistheion.diagnostics.paired_utility import paired_metrics
from aistheion.diagnostics.block_support import bootstrap_gain


def make_trainer(parent,head,data,reg,weight,seed):
    return MeanControlledH4Trainer(deepcopy(parent),head,subset(data["source"],"fit"),
        subset(data["native"],"fit"),seed=seed,mean_weight=weight,identity=reg["_hash"])


def qualify(reg,output):
    start=time.time();sub=output/"sampler_reference";sub.mkdir()
    qualify_sampler(reg,sub)
    prior=read(sub/"qualification.json")
    parent,head=setup(reg);before=module_hash(parent);hbefore=module_hash(head)
    data,windows=assemble(reg,parent,head,audit=False)
    model=deepcopy(parent);freeze_coordinates(model)
    full={k:torch.cat([w[k] for w in windows]) for k in windows[0]}
    config=read(ROOT/reg["snapshot"]/"config.json");full["policy_loss_mask"][:,2]=True
    _,_,out=latent_loss_terms(model,full,config["prediction_weight"],config["policy_weight"],
                             ObjectiveConfig(**config["objective"]),return_output=True)
    e=(head(out["next_latent"][2:,2].float())-full["block_centroid"][2:,6].detach())/256
    explicit=(e.square().mean(0)/49+(48/49)*e[0]*e[1]).mean()
    manual={"belief":out["belief"][:,2].detach(),"actions":full["actions"][:,2:],
            "latent":out["target_latent"][:,2].detach(),"proprio":full["proprio"][:,6],
            "centroid":full["block_centroid"][:,6],"source_count":2,
            "native_group":torch.zeros(2,dtype=torch.long),"native_valid":torch.ones(2,dtype=torch.bool),
            "native_population":torch.tensor([49])}
    ge=parameter_gradient(explicit,model)
    _,_,extra=components(model,head,manual);gc=parameter_gradient(extra,model)
    gap=float((ge-gc).abs().max())
    if gap>2e-5:raise ValueError("full-window mean gradient mismatch")
    trainer=make_trainer(parent,head,data,reg,0,reg["seeds"][0])
    rows=[];first=None
    for _ in range(4):
        b,idx=trainer.batch()
        if first is None:first=b
        base,center,mean=components(trainer.model,head,b)
        ref=parameter_gradient(base+100*center,trainer.model,True)
        g=parameter_gradient(mean,trainer.model)
        if min(float(ref.norm()),float(g.norm()))<=1e-12:raise ValueError("unusable mean gradient")
        rows.append({"reference_norm":float(ref.norm()),"mean_norm":float(g.norm()),
                     "ratio":float(ref.norm()/g.norm()),"indices":idx,"mean_estimate":float(mean.detach())})
    beta=float(np.clip(.25*np.median([x["ratio"] for x in rows]),.01,100.))
    b,c,m=components(trainer.model,head,first);fp=b+100*c+beta*m
    fg=parameter_gradient(fp,trainer.model,True);fm=parameter_gradient(m,trainer.model)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        b,c,m=components(trainer.model,head,first);bf=b+100*c+beta*m
    bg=parameter_gradient(bf,trainer.model,True);bm=parameter_gradient(m,trainer.model)
    precision={"total_cosine":float(torch.nn.functional.cosine_similarity(fg,bg,dim=0)),
      "mean_cosine":float(torch.nn.functional.cosine_similarity(fm,bm,dim=0)),
      "loss_relative_gap":abs(float((bf-fp).detach()))/abs(float(fp.detach())),
      "mean_gradient_relative_gap":float((bm-fm).norm()/fm.norm())}
    if min(precision["total_cosine"],precision["mean_cosine"])<.98 or max(precision["loss_relative_gap"],precision["mean_gradient_relative_gap"])>.1:
        raise ValueError("mean CPU BF16 qualification failed")
    with torch.no_grad():
        z,_=core_outputs(trainer.model,first["belief"],first["actions"]);pos=head(z[32:].float())
    pos.requires_grad_(True)
    args=(first["centroid"][32:],first["native_group"],first["native_population"],first["native_valid"])
    loss=slot_mean_loss(pos,*args);g=torch.autograd.grad(loss,pos)[0];d=g/g.norm()
    eps=.1;fn=lambda x:slot_mean_loss(x,*args).detach()
    numerical=float((fn(pos.detach()+eps*d)-fn(pos.detach()-eps*d))/(2*eps))
    expected=float((g*d).sum());relative=abs(numerical-expected)/abs(expected)
    if relative>.01:raise ValueError("mean directional derivative failed")
    recovery=[]
    for w in (0.,beta):
        a=make_trainer(parent,head,data,reg,w,reg["seeds"][0]);frozen=frozen_hash(a.model)
        a.update();buffer=io.BytesIO();torch.save(a.state_dict(),buffer)
        expected_update=a.update();state=a.state_dict()
        b=make_trainer(parent,head,data,reg,w,reg["seeds"][0]);buffer.seek(0)
        b.load_state_dict(torch.load(buffer,weights_only=False,map_location="cpu"))
        if b.update()!=expected_update or not equal(state,b.state_dict()):raise ValueError("mean recovery mismatch")
        if frozen_hash(a.model)!=frozen or frozen_hash(b.model)!=frozen:raise ValueError("frozen state changed")
        recovery.append({"mean_weight":w,"exact_model_optimizer_sampler_rng":True})
    if module_hash(parent)!=before or module_hash(head)!=hbefore:raise ValueError("parent/head changed")
    result={"schema":"aistheion.mean-control-qualification.v1","passed":True,"registration_sha256":reg["_hash"],
       "weight":beta,"mean_weight":beta,"centered_weight":100.,"gradient_calibration":rows,
       "full_cached_mean_gradient_max_gap":gap,"cpu_bf16":precision,
       "directional_derivative_relative_error":relative,"recovery":recovery,
       "sampler_reference":prior,"audit_scored":0,"elapsed_seconds":time.time()-start}
    save(output/"qualification.json",result)
    print(json.dumps({"phase":"mean_qualified","mean_weight":beta,"precision":precision}),flush=True)


def pair(reg, output, qualification_path):
    started=time.time(); qualification=read(qualification_path)
    if qualification["registration_sha256"]!=reg["_hash"] or qualification["passed"] is not True:
        raise ValueError("same-registration qualification required")
    parent,head=setup(reg); before=module_hash(parent); head_before=module_hash(head)
    data,_=assemble(reg,parent,head,audit=False); trained={};updates={}
    historical_trace=read(ROOT/reg["T56_training"])
    for seed in reg["seeds"]:
        paired=[]
        for arm,w in (("centered",0.),("mean",qualification["weight"])):
            trainer=make_trainer(parent,head,data,reg,w,seed); frozen_before=frozen_hash(trainer.model)
            trace=[trainer.update() for _ in range(reg["updates"])]
            prior=historical_trace[f"{seed}_centered"]["trace"]
            if len(trace)!=len(prior) or any(a["indices"]!=b["indices"] for a,b in zip(trace,prior)):
                raise ValueError("sample stream changed from T56")
            if frozen_hash(trainer.model)!=frozen_before: raise ValueError("frozen coordinates changed")
            key=f"{seed}_{arm}"; state_hash=module_hash(trainer.model)
            if arm=="centered":
                old=historical_trace[key]
                if state_hash!=old["final_model_sha256"] or any(any(a[k]!=b[k] for k in b) for a,b in zip(trace,old["trace"])):
                    raise ValueError("T56 centered control did not reproduce exactly")
            updates[key]={"trace":trace,"contract":trainer.contract,"final_model_sha256":state_hash,
                          "trainable_parameters":sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)}
            trained[key]=trainer.model;paired.append([r["indices"] for r in trace])
            print(json.dumps({"phase":"trained","arm":key,"updates":reg["updates"]}),flush=True)
        if paired[0]!=paired[1]: raise ValueError("matched sampler mismatch")
    # No fitting/selection follows this first access to audit episode images.
    audit,_=assemble(reg,parent,head,audit=True)
    all_data={f"{d}_calibration":subset(data[d],"calibration") for d in data}
    all_data.update({f"{d}_audit":audit[d] for d in audit})
    predictions={};results={};models={"parent":parent,**trained}
    for name,d in all_data.items():
        predictions[name+"_target"]=d["centroid"]-d["anchor"]
        predictions[name+"_endpoint_target"]=d["centroid"]
        predictions[name+"_latent_target"]=d["latent"]
        predictions[name+"_group"]=d["group"]
    for key,model in models.items():
        results[key]={}
        for name,d in all_data.items():
            results[key][name]={}
            for mode in ("actual","zero"):
                p,z,anchor=predict(model,head,d,mode)
                results[key][name][mode]=scores(p,z,anchor,d)
                prefix=key+"_"+name+"_"+mode
                predictions[prefix]=p-anchor;predictions[prefix+"_endpoint"]=p
                predictions[prefix+"_latent"]=z
    legacy=legacy_evaluate(models,head,reg,predictions)
    historical=read(ROOT/reg["T56_result"])
    hp=arrays(ROOT/reg["T56_predictions"])
    for seed in reg["seeds"]:
        key=f"{seed}_base"
        results[key]=historical["results"][key];legacy[key]=historical["legacy"][key]
        for name,val in hp.items():
            if name.startswith(key+"_"):predictions[name]=val
    comparisons={}
    for seed in reg["seeds"]:
        bk,tk=f"{seed}_base",f"{seed}_mean"
        base=results[bk]["native_audit"]["actual"]; treat=results[tk]["native_audit"]["actual"]
        zero=results[tk]["native_audit"]["zero"]["displacement"]
        gain=bootstrap_gain(base["displacement"]["all"]["episode_mse"],treat["displacement"]["all"]["episode_mse"],seed=5114)
        action=bootstrap_gain(zero["centered"]["episode_mse"],treat["displacement"]["centered"]["episode_mse"],seed=5114)
        y=predictions["native_audit_target"];g=predictions["native_audit_group"]
        persistence=paired_metrics(np.zeros_like(y),y,g,np.ones(len(y),bool))["all"]["episode_macro_rms"]
        centered_gain=bootstrap_gain(base["displacement"]["centered"]["episode_mse"],
            treat["displacement"]["centered"]["episode_mse"],seed=5114)
        checks={"candidate_centered_gain_ge10pct":centered_gain["gain"]>=.1,
            "candidate_centered_interval_positive":centered_gain["bootstrap_95_interval"][0]>0,
            "mse_gain_ge10pct":gain["gain"]>=.1,"gain_interval_positive":gain["bootstrap_95_interval"][0]>0,
            "centered_action_gain_ge10pct":action["gain"]>=.1,"action_interval_positive":action["bootstrap_95_interval"][0]>0,
            "prediction_over_persistence_le08":treat["displacement"]["all"]["episode_macro_rms"]<=.8*persistence}
        guards={"centered_mse_le105pct_control":treat["displacement"]["centered"]["episode_macro_rms"]**2<=1.05*results[f"{seed}_centered"]["native_audit"]["actual"]["displacement"]["centered"]["episode_macro_rms"]**2,
            "absolute_endpoint_rms_le110pct_base":treat["endpoint"]["episode_macro_rms"]<=1.1*base["endpoint"]["episode_macro_rms"],
            "latent_mse_le105pct_base":treat["latent_mse"]<=1.05*base["latent_mse"],
            "legacy_regret_not_worse":legacy[tk]["mean_regret"]<=legacy[bk]["mean_regret"]+1e-8}
        comparisons[str(seed)]={"gain":gain,"candidate_centered_gain":centered_gain,"centered_action_gain":action,"persistence_rms":persistence,
            "utility_checks":checks,"guardrails":guards,"utility_passed":all(checks.values()),
            "adoption_passed":all(checks.values()) and all(guards.values())}
    if module_hash(parent)!=before or module_hash(head)!=head_before: raise ValueError("parent/readout changed")
    mean_comparisons={}
    for seed in reg["seeds"]:
        old=results[f"{seed}_centered"]["native_audit"]["actual"]
        new=results[f"{seed}_mean"]["native_audit"]["actual"]
        mean_comparisons[str(seed)]={
            "displacement_gain":bootstrap_gain(old["displacement"]["all"]["episode_mse"],new["displacement"]["all"]["episode_mse"],seed=5114),
            "endpoint_gain":bootstrap_gain(old["endpoint"]["episode_mse"],new["endpoint"]["episode_mse"],seed=5114),
            "centered_gain":bootstrap_gain(old["displacement"]["centered"]["episode_mse"],new["displacement"]["centered"]["episode_mse"],seed=5114)}
    np.savez_compressed(output/"predictions.npz",**predictions)
    save(output/"training.json",updates)
    result={"schema":"aistheion.mean-controlled-h4-pair.v1","unit":"T57","status":"measured",
        "registration_sha256":reg["_hash"],"qualification_sha256":sha(qualification_path),"qualification":qualification,
         "results":results,"comparisons":comparisons,"legacy":legacy,
        "mean_comparisons":mean_comparisons,"all_samples_match_T56":True,"centered_control_reproduces_T56":True,"base_reference_reused_T56":True,
        "centered_weight_recalibrated":False,
        "control_reproduces_T51":False,"matched_sampling":True,"audit_opened_after_all_endpoints_fixed":True,
        "parent_readout_unchanged":True,"elapsed_seconds":time.time()-started,"torch":str(torch.__version__),
        "device":"CPU FP32","updates_per_arm":reg["updates"],"seeds":reg["seeds"],
        "predictions_sha256":sha(output/"predictions.npz"),"training_sha256":sha(output/"training.json"),
        "t49_gate_retained":False,"scope":"exploratory objective alignment, not main v1 or control success"}
    save(output/"result.json",result)
    print(json.dumps({"phase":"complete","comparisons":comparisons}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("qualify", "pair"), required=True)
    parser.add_argument("--qualification", type=Path)
    args = parser.parse_args()
    reg = read(args.registration)
    if reg["registered_unix"] >= time.time():
        raise ValueError("prior registration required")
    for path, digest in reg["pins"].items():
        if sha(ROOT/path) != digest:
            raise ValueError("pinned input changed: " + path)
    if not read(ROOT/reg["qualification_result"])["readout_gate"]["passed"]:
        raise ValueError("original image-readout qualification required")
    reg["_hash"] = sha(args.registration)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True); torch.manual_seed(5714)
    if args.phase == "qualify":
        qualify(reg, args.output)
    else:
        if args.qualification is None:
            raise ValueError("same-registration qualification required")
        pair(reg, args.output, args.qualification)


if __name__ == "__main__":
    main()

