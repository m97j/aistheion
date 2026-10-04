"""Registered displacement alignment qualification and bounded dynamics experiment."""
from pathlib import Path
from copy import deepcopy
import argparse, io, json, sys, time
import numpy as np
import torch
from safetensors.torch import load_file
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
from run_anchored_dynamics_pair import (read, sha, save, arrays, load_model, assemble, subset,
                                       equal, predict, scores)
from aistheion.control.block_goal import GoalReadout
from aistheion.training.block_dynamics import freeze_coordinates, module_hash
from aistheion.training.cached_h4 import parameter_gradient, core_outputs, frozen_hash
from aistheion.training.displacement_h4 import displacement_loss, components, DisplacementH4Trainer
from aistheion.models.objectives import latent_loss_terms, ObjectiveConfig
from aistheion.diagnostics.paired_utility import paired_metrics
from aistheion.diagnostics.block_support import bootstrap_gain


def setup(reg):
    parent, _ = load_model(ROOT/reg["snapshot"])
    state = load_file(str(ROOT/reg["readout"]))
    head = GoalReadout(state["mean"], state["scale"], "mlp")
    head.load_state_dict(state); head.eval().requires_grad_(False)
    return parent, head


def make_trainer(parent, head, data, reg, weight, seed):
    return DisplacementH4Trainer(deepcopy(parent), head, subset(data["source"], "fit"),
        subset(data["native"], "fit"), seed=seed, weight=weight, identity=reg["_hash"])


def qualify(reg, output):
    started = time.time(); parent, head = setup(reg); before = module_hash(parent)
    data, windows = assemble(reg, parent, head, audit=False)
    cache = arrays(ROOT/reg["qualified_features"])
    readout_metrics = {}; readout_gap = 0.
    # Summarize image-readout bias without looking at fitted audit predictions.
    for domain, d in data.items():
        with torch.no_grad():
            anchor_readout = head(torch.tensor(d["anchor_latent"], dtype=torch.float32)).numpy()
        readout_gap = max(readout_gap, float(np.max(np.abs(anchor_readout-cache[domain+"_anchor_prediction"]))))
        readout_metrics[domain] = {}
        for role in ("fit", "calibration"):
            take = d["role"] == role; groups = d["group"][take]
            error = anchor_readout[take] - d["anchor"][take]
            group_mse = {str(g):float(np.mean(np.sum(error[groups==g]**2, 1))) for g in sorted(set(groups))}
            readout_metrics[domain][role] = {"rows":int(take.sum()),"groups":len(group_mse),
                "anchor_rms":float(np.sqrt(np.mean(list(group_mse.values())))), "anchor_mse_by_group":group_mse,
                "interpretation":"a perfect displacement readout would inherit this absolute endpoint bias"}
    if readout_gap > 1e-4: raise ValueError("observed anchor readout differs from qualified cache")
    model = deepcopy(parent); freeze_coordinates(model)
    full = {k:torch.cat([w[k] for w in windows]) for k in windows[0]}
    config = read(ROOT/reg["snapshot"]/"config.json")
    if config["policy_weight"] != 0: raise ValueError("inactive policy branch required")
    full["policy_loss_mask"][:,2] = True  # Legacy weight-zero diagnostic still needs a selected target.
    base, _, out = latent_loss_terms(model, full, config["prediction_weight"], config["policy_weight"],
                                    ObjectiveConfig(**config["objective"]), return_output=True)
    zhat = out["next_latent"][:,2]
    with torch.no_grad():
        anchor_readout = head(out["embeddings"][:,2].float())
    target_delta = full["block_centroid"][:,6] - full["block_centroid"][:,2]
    explicit = ((head(zhat.float()) - anchor_readout - target_delta)/256).square().mean()
    manual = {"belief":out["belief"][:,2].detach(), "actions":full["actions"][:,2:],
              "latent":out["target_latent"][:,2].detach(),"proprio":full["proprio"][:,6],
              "centroid":full["block_centroid"][:,6],"anchor":full["block_centroid"][:,2],
              "anchor_latent":out["embeddings"][:,2].detach()}
    gb = parameter_gradient(base, model, True); ge = parameter_gradient(explicit, model)
    cb, ce = components(model, head, manual)
    gcb = parameter_gradient(cb, model, True); gce = parameter_gradient(ce, model)
    gradient_gap = {"base":float((gb-gcb).abs().max()),"auxiliary":float((ge-gce).abs().max())}
    if max(gradient_gap.values()) > 2e-5: raise ValueError("full/cached gradient mismatch")
    # Numerical Jacobian check on permitted fit examples; no parameter update.
    z = zhat.detach().clone().requires_grad_(True)
    loss = displacement_loss(head,z,manual["anchor_latent"],manual["centroid"],manual["anchor"])
    direction = torch.autograd.grad(loss,z)[0]
    direction = direction / direction.norm()
    analytic = torch.autograd.grad(displacement_loss(head,z,manual["anchor_latent"],manual["centroid"],manual["anchor"]), z)[0]
    expected = float((analytic*direction).sum())
    eps = .001
    value = lambda v: displacement_loss(head,v,manual["anchor_latent"],manual["centroid"],manual["anchor"]).detach()
    finite_difference = float((value(z.detach()+eps*direction)-value(z.detach()-eps*direction))/(2*eps))
    derivative_error = abs(finite_difference-expected)/max(abs(expected),1e-12)
    if derivative_error > .01: raise ValueError("displacement directional derivative failed")
    trainer = make_trainer(parent,head,data,reg,0.,reg["seeds"][0])
    rows = []; first = None
    for i in range(4):
        batch, indices = trainer.batch()
        if first is None: first = batch
        b,e = components(trainer.model,head,batch)
        g,h = parameter_gradient(b,trainer.model,True),parameter_gradient(e,trainer.model)
        if not torch.isfinite(g).all() or not torch.isfinite(h).all() or min(float(g.norm()),float(h.norm()))<=1e-12:
            raise ValueError("unusable fit-only gradient scale")
        rows.append({"base_norm":float(g.norm()),"auxiliary_norm":float(h.norm()),
                     "ratio":float(g.norm()/h.norm()),"indices":indices})
    weight = float(np.clip(.25*np.median([r["ratio"] for r in rows]),.01,100.))
    b,e = components(trainer.model,head,first); fp = b+weight*e
    fg = parameter_gradient(fp,trainer.model)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        b,e = components(trainer.model,head,first); bf = b+weight*e
    bg = parameter_gradient(bf,trainer.model)
    cosine = float(torch.nn.functional.cosine_similarity(fg,bg,dim=0))
    relative_gap = abs(float((bf-fp).detach()))/max(abs(float(fp.detach())),1e-12)
    if cosine<.98 or relative_gap>.1: raise ValueError("CPU mixed-precision qualification failed")
    recovery = []
    for w in (0.,weight):
        a = make_trainer(parent,head,data,reg,w,reg["seeds"][0]); a.update()
        buffer = io.BytesIO(); torch.save(a.state_dict(),buffer)
        expected_update = a.update(); state = a.state_dict()
        b = make_trainer(parent,head,data,reg,w,reg["seeds"][0]); buffer.seek(0)
        b.load_state_dict(torch.load(buffer,weights_only=False,map_location="cpu"))
        if b.update()!=expected_update or not equal(state,b.state_dict()): raise ValueError("exact RAM recovery failed")
        recovery.append({"weight":w,"exact_update_state_optimizer_sampler_rng":True})
    if module_hash(parent)!=before: raise ValueError("parent changed")
    result = {"schema":"aistheion.displacement-qualification.v1","status":"qualified","passed":True,
        "registration_sha256":reg["_hash"],"fit_calibration_only":True,"model_state_sha256":before,
        "readout_state_sha256":module_hash(head),"anchor_readout_max_gap":readout_gap,
        "readout_bias":readout_metrics,"gradient_equivalence":gradient_gap,
        "directional_derivative":{"analytic":expected,"finite_difference":finite_difference,"relative_error":derivative_error},
        "weight":weight,"gradient_calibration":rows,"cpu_bf16":{"cosine":cosine,"loss_relative_gap":relative_gap},
        "recovery":recovery,"elapsed_seconds":time.time()-started}
    save(output/"qualification.json",result)
    print(json.dumps({"phase":"qualified","weight":weight,"gradient_gap":gradient_gap}),flush=True)


def legacy_evaluate(models, head, reg, predictions):
    cache = arrays(ROOT/reg["legacy_cache"]); cases = read(ROOT/reg["legacy_cases"])["cases"]
    primary = read(ROOT/reg["legacy_receipt"])["evidence"]["cases"]; result = {}
    for key,model in models.items():
        rows=[]
        for i,c in enumerate(cases):
            if not primary[i]["primary"]: continue
            if c["id"]!=primary[i]["id"]: raise ValueError("legacy case identity differs")
            prefix=f"case{i:02d}_"
            with torch.no_grad():
                z,_=core_outputs(model,torch.tensor(cache[prefix+"belief"]).expand(41,-1),
                                 torch.tensor(cache[prefix+"actions"][:41]))
                p=head(z).numpy(); goal=head(torch.tensor(cache[prefix+"goal"])).numpy()
            cost=np.linalg.norm(p-goal,axis=1)/512+.001*np.mean(cache[prefix+"relative"][:41]**2,axis=(1,2))
            pick=int(cost.argmin()); physical=np.array(c["physical_distances"][:41])
            predictions[key+f"_legacy_{i:02d}_endpoint"]=p
            predictions[key+f"_legacy_{i:02d}_cost"]=cost
            rows.append({"id":c["id"],"index":i,"selected":pick,"regret":float(physical[pick]-physical.min()),
                "distance":float(physical[pick]),"endpoint_rms":float(np.sqrt(np.mean(np.sum((p-cache[prefix+"image_xy"][:41])**2,axis=1))))})
        result[key]={"cases":rows,"mean_regret":float(np.mean([r["regret"] for r in rows])),
                     "macro_endpoint_rms":float(np.sqrt(np.mean([r["endpoint_rms"]**2 for r in rows])))}
    return result


def pair(reg, output, qualification_path):
    started=time.time(); qualification=read(qualification_path)
    if qualification["registration_sha256"]!=reg["_hash"] or qualification["passed"] is not True:
        raise ValueError("same-registration qualification required")
    parent,head=setup(reg); before=module_hash(parent); head_before=module_hash(head)
    data,_=assemble(reg,parent,head,audit=False); trained={};updates={}
    prior_training=read(ROOT/reg["prior_training"])
    for seed in reg["seeds"]:
        paired=[]
        for arm,w in (("base",0.),("displacement",qualification["weight"])):
            trainer=make_trainer(parent,head,data,reg,w,seed); frozen_before=frozen_hash(trainer.model)
            trace=[trainer.update() for _ in range(reg["updates"])]
            if frozen_hash(trainer.model)!=frozen_before: raise ValueError("frozen coordinates changed")
            key=f"{seed}_{arm}"; state_hash=module_hash(trainer.model)
            if arm=="base":
                prior=prior_training[key]
                if prior["final_model_sha256"]!=state_hash: raise ValueError("T51 control model did not reproduce")
                for new,old in zip(trace,prior["trace"]):
                    if any(new[k]!=old[k] for k in ("step","base","total","gradient_norm","indices")):
                        raise ValueError("T51 control updates differ")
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
    comparisons={}
    for seed in reg["seeds"]:
        bk,tk=f"{seed}_base",f"{seed}_displacement"
        base=results[bk]["native_audit"]["actual"]; treat=results[tk]["native_audit"]["actual"]
        zero=results[tk]["native_audit"]["zero"]["displacement"]
        gain=bootstrap_gain(base["displacement"]["all"]["episode_mse"],treat["displacement"]["all"]["episode_mse"],seed=5114)
        action=bootstrap_gain(zero["centered"]["episode_mse"],treat["displacement"]["centered"]["episode_mse"],seed=5114)
        y=predictions["native_audit_target"];g=predictions["native_audit_group"]
        persistence=paired_metrics(np.zeros_like(y),y,g,np.ones(len(y),bool))["all"]["episode_macro_rms"]
        checks={"mse_gain_ge10pct":gain["gain"]>=.1,"gain_interval_positive":gain["bootstrap_95_interval"][0]>0,
            "centered_action_gain_ge10pct":action["gain"]>=.1,"action_interval_positive":action["bootstrap_95_interval"][0]>0,
            "prediction_over_persistence_le08":treat["displacement"]["all"]["episode_macro_rms"]<=.8*persistence}
        guards={"absolute_endpoint_rms_le110pct_base":treat["endpoint"]["episode_macro_rms"]<=1.1*base["endpoint"]["episode_macro_rms"],
            "latent_mse_le105pct_base":treat["latent_mse"]<=1.05*base["latent_mse"],
            "legacy_regret_not_worse":legacy[tk]["mean_regret"]<=legacy[bk]["mean_regret"]+1e-8}
        comparisons[str(seed)]={"gain":gain,"centered_action_gain":action,"persistence_rms":persistence,
            "utility_checks":checks,"guardrails":guards,"utility_passed":all(checks.values()),
            "adoption_passed":all(checks.values()) and all(guards.values())}
    # Stored endpoint-arm results are fixed historical references, not retuned.
    reference=read(ROOT/reg["prior_results"])
    if module_hash(parent)!=before or module_hash(head)!=head_before: raise ValueError("parent/readout changed")
    np.savez_compressed(output/"predictions.npz",**predictions)
    save(output/"training.json",updates)
    result={"schema":"aistheion.displacement-h4-pair.v1","unit":"T52","status":"measured",
        "registration_sha256":reg["_hash"],"qualification_sha256":sha(qualification_path),"qualification":qualification,
        "results":results,"comparisons":comparisons,"legacy":legacy,
        "prior_endpoint_reference":{k:v for k,v in reference["results"].items() if k.endswith("_block")},
        "prior_endpoint_legacy":{k:v for k,v in reference["legacy"].items() if k.endswith("_block")},
        "control_reproduces_T51":True,"matched_sampling":True,"audit_opened_after_all_endpoints_fixed":True,
        "parent_readout_unchanged":True,"elapsed_seconds":time.time()-started,"torch":str(torch.__version__),
        "device":"CPU FP32","updates_per_arm":reg["updates"],"seeds":reg["seeds"],
        "predictions_sha256":sha(output/"predictions.npz"),"training_sha256":sha(output/"training.json"),
        "t49_gate_retained":False,"scope":"exploratory objective alignment, not main v1 or control success"}
    save(output/"result.json",result)
    print(json.dumps({"phase":"complete","comparisons":comparisons}),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--phase",choices=("qualify","pair"),required=True);ap.add_argument("--qualification",type=Path)
    a=ap.parse_args();reg=read(a.registration)
    if reg["registered_unix"]>=time.time(): raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h: raise ValueError("pinned input changed: "+p)
    if not read(ROOT/reg["qualification_result"])["readout_gate"]["passed"]:
        raise ValueError("original readout qualification is required")
    reg["_hash"]=sha(a.registration);a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(5214)
    if a.phase=="qualify": qualify(reg,a.output)
    else:
        if a.qualification is None: raise ValueError("qualification receipt required")
        pair(reg,a.output,a.qualification)

if __name__=="__main__": main()
