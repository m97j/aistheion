"""Bounded, registered endpoint-balanced H4 comparison on calibration only."""
from pathlib import Path
from copy import deepcopy
import argparse
import io
import json
import sys
import time
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
from run_anchored_dynamics_pair import read, sha, save, assemble, subset, equal, scores
from run_displacement_dynamics_pair import setup, legacy_evaluate
from review_learning_gates import validate_proposal
from aistheion.training.block_dynamics import freeze_coordinates, module_hash
from aistheion.training.cached_h4 import core_outputs, parameter_gradient, frozen_hash
from aistheion.training.diverse_h4 import DiverseH4Trainer
from aistheion.training.mean_control_h4 import MeanControlledH4Trainer, components
from aistheion.models.objectives import latent_loss_terms, ObjectiveConfig
from aistheion.diagnostics.block_support import bootstrap_gain
from aistheion.diagnostics.paired_utility import paired_metrics


class Budget:
    """Charge attempted updates before execution, including qualification/repeats."""
    def __init__(self, path, identity):
        self.path = Path(path)
        self.state = read(path) if self.path.exists() else dict(identity=identity, qualification=0, pair=0, rows=0, seconds=0., runs=[])
        if self.state["identity"] != identity:
            raise ValueError("budget registration changed")
        self.before = self.state["seconds"]
        self.start = time.monotonic()
    def flush(self):
        self.state["seconds"] = self.before + time.monotonic()-self.start
        temporary = self.path.with_suffix(".pending.json")
        temporary.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        temporary.replace(self.path)
    def check(self):
        if self.before + time.monotonic()-self.start >= 900:
            raise RuntimeError("combined CPU execution budget exhausted")
    def update(self, trainer, kind):
        self.check()
        cap = 24 if kind == "qualification" else 1600
        if kind not in ("qualification", "pair") or self.state[kind] >= cap or self.state["rows"]+81 > 131544:
            raise RuntimeError("optimizer/exposure budget exhausted")
        self.state[kind] += 1
        self.state["rows"] += 81
        self.flush()
        return trainer.update()


def make(parent, head, data, reg, arm, seed):
    args = (deepcopy(parent), head, subset(data["source"], "fit"), subset(data["native"], "fit"))
    if arm == "base":
        return DiverseH4Trainer(*args, weight=0., seed=seed, identity=reg["_hash"])
    if arm != "endpoint":
        raise ValueError("unregistered arm")
    return MeanControlledH4Trainer(*args, mean_weight=100., seed=seed, identity=reg["_hash"])


def qualify(parent, head, data, windows, reg, budget, stored):
    model = deepcopy(parent)
    freeze_coordinates(model)
    full = {k:torch.cat([w[k] for w in windows]) for k in windows[0]}
    full["policy_loss_mask"][:,2] = True
    config = read(ROOT/reg["snapshot"]/"config.json")
    if config["policy_weight"] != 0 or len(windows) != 4:
        raise ValueError("full-window qualification contract changed")
    base, _, out = latent_loss_terms(model, full, config["prediction_weight"], config["policy_weight"], ObjectiveConfig(**config["objective"]), return_output=True)
    native = head(out["next_latent"][2:,2].float())
    direct = ((native-full["block_centroid"][2:,6].detach())/256).square().mean()
    reference = base+100*direct
    gfull = parameter_gradient(reference, model, True)
    active_base = (out["next_latent"][:,2]-out["target_latent"][:,2].detach()).square().mean() + (out["next_proprio"][:,2]-full["proprio"][:,6]).square().mean()
    frozen_gradient = parameter_gradient(base-active_base, model)
    if float(frozen_gradient.abs().max()) > 2e-5:
        raise ValueError("omitted full-objective terms have active gradients")
    active_reference = active_base+100*direct
    manual = dict(belief=out["belief"][:,2].detach(), actions=full["actions"][:,2:], latent=out["target_latent"][:,2].detach(), proprio=full["proprio"][:,6], centroid=full["block_centroid"][:,6], source_count=2, native_group=torch.zeros(2,dtype=torch.long), native_valid=torch.ones(2,dtype=torch.bool), native_population=torch.tensor([49]))
    b,c,m = components(model,head,manual)
    joint = b+100*c+100*m
    gjoint = parameter_gradient(joint,model)
    full_gap = float((gfull-gjoint).abs().max())
    full_total_value_gap = float((reference-joint).detach())
    active_value_gap = abs(float((active_reference-joint).detach()))
    if full_gap > 2e-5 or abs(float(active_reference.detach()-joint.detach())) > 2e-5:
        raise ValueError("full-window beta100 gradient/value mismatch")
    altered = {k:v.clone() if torch.is_tensor(v) else v for k,v in full.items()}
    altered["rgb"][:,3:] = torch.flip(altered["rgb"][:,3:],dims=[1])+.17
    altered["proprio"][:,3:] += 13.
    with torch.no_grad():
        _,_,changed = latent_loss_terms(model,altered,config["prediction_weight"],config["policy_weight"],ObjectiveConfig(**config["objective"]),return_output=True)
    future_gap = float((out["belief"][:,2]-changed["belief"][:,2]).abs().max())
    if future_gap != 0: raise ValueError("future observation leaked into selected belief")
    trainer = make(parent,head,data,reg,"endpoint",5114)
    batch, indices = trainer.batch()
    b,c,m = components(trainer.model,head,batch)
    joint = b+100*c+100*m
    g = parameter_gradient(joint,trainer.model,True)
    ga = parameter_gradient(c+m,trainer.model)
    z, prop = core_outputs(trainer.model,batch["belief"],batch["actions"])
    direct_aux = ((head(z[32:].float())-batch["centroid"][32:].detach())/256).square().mean()
    direct_base = sum(.5*((z[sl]-batch["latent"][sl].detach()).square().mean()+(prop[sl]-batch["proprio"][sl].detach()).square().mean()) for sl in (slice(0,32),slice(32,None)))
    direct_loss = direct_base+100*direct_aux
    gd = parameter_gradient(direct_loss,trainer.model)
    direct_gap = float((g-gd).abs().max())
    if direct_gap > 2e-5 or abs(float((joint-direct_loss).detach())) > 2e-5:
        raise ValueError("direct endpoint objective mismatch")
    with torch.autocast("cpu",dtype=torch.bfloat16):
        bb,cc,mm = components(trainer.model,head,batch)
        bf = bb+100*cc+100*mm
    bg = parameter_gradient(bf,trainer.model,True)
    ba = parameter_gradient(cc+mm,trainer.model)
    precision = dict(total_cosine=float(torch.nn.functional.cosine_similarity(g,bg,dim=0)), auxiliary_cosine=float(torch.nn.functional.cosine_similarity(ga,ba,dim=0)), loss_relative_gap=abs(float((bf-joint).detach()))/abs(float(joint.detach())), auxiliary_gradient_relative_gap=float((ba-ga).norm()/ga.norm()))
    if min(precision["total_cosine"],precision["auxiliary_cosine"]) < .98 or max(precision["loss_relative_gap"],precision["auxiliary_gradient_relative_gap"]) > .1:
        raise ValueError("beta100 CPU BF16 qualification failed: "+str(precision))
    for k,v in dict(omitted_gradient=frozen_gradient,full_gradient=gfull,cached_gradient=gjoint,joint_gradient=g,direct_gradient=gd,fp_auxiliary_gradient=ga,bf_gradient=bg,bf_auxiliary_gradient=ba).items():
        stored["qualification_"+k] = v.numpy()
    recovery = []
    for arm in ("base","endpoint"):
        a = make(parent,head,data,reg,arm,5114)
        frozen = frozen_hash(a.model)
        budget.update(a,"qualification")
        snapshot = a.state_dict()
        snapshot_copy = deepcopy(snapshot)
        stream = io.BytesIO(); torch.save(snapshot,stream)
        expected = budget.update(a,"qualification"); final = a.state_dict()
        b = make(parent,head,data,reg,arm,5114)
        stream.seek(0); b.load_state_dict(deepcopy(torch.load(stream,weights_only=False,map_location="cpu")))
        actual = budget.update(b,"qualification")
        if expected != actual or not equal(final,b.state_dict()) or not equal(snapshot,snapshot_copy):
            raise ValueError("complete-state RAM recovery or snapshot isolation failed")
        if frozen_hash(a.model) != frozen or frozen_hash(b.model) != frozen:
            raise ValueError("frozen model changed in qualification")
        recovery.append(dict(arm=arm,exact=True,snapshot_immutable=True))
    return dict(passed=True,full_total_minus_cached_value=full_total_value_gap,active_full_cached_value_gap=active_value_gap,omitted_gradient_max=float(frozen_gradient.abs().max()),full_cached_gradient_max_gap=full_gap,direct_joint_gradient_max_gap=direct_gap,future_observation_effect=future_gap,cpu_bf16=precision,recovery=recovery,qualification_updates=6,first_fit_indices=indices)


def measure(model, head, data, mode):
    if set(data["role"]) != {"calibration"}:
        raise ValueError("endpoint measurement requires calibration-only rows")
    predictions, latents, props = [], [], []
    with torch.no_grad():
        for start in range(0,len(data["belief"]),256):
            sl = slice(start,start+256)
            a = torch.tensor(data["actions"][sl],dtype=torch.float32)
            if mode == "zero": a = torch.zeros_like(a)
            elif mode != "actual": raise ValueError("unregistered action mode")
            z,prop = core_outputs(model,torch.tensor(data["belief"][sl],dtype=torch.float32),a)
            predictions.append(head(z).numpy());latents.append(z.numpy());props.append(prop.numpy())
        anchor = head(torch.tensor(data["anchor_latent"],dtype=torch.float32)).numpy()
    p,z,prop = map(np.concatenate,(predictions,latents,props))
    result = scores(p,z,anchor,data)
    result["proprio_mse"] = float(np.mean((prop-data["proprio"])**2))
    return result, dict(endpoint=p,latent=z,proprio=prop,anchor_prediction=anchor,displacement=p-anchor)


def compare(results, legacy, targets):
    comparisons = {}
    for seed in (5114,5115):
        bk,tk = f"{seed}_base",f"{seed}_endpoint"
        b = results[bk]["native_calibration"]["actual"]
        t = results[tk]["native_calibration"]["actual"]
        z = results[tk]["native_calibration"]["zero"]
        changes = {}
        for key,base,target in (("displacement",b["displacement"]["all"],t["displacement"]["all"]),("centered",b["displacement"]["centered"],t["displacement"]["centered"]),("action",z["displacement"]["centered"],t["displacement"]["centered"])):
            changes[key] = bootstrap_gain(base["episode_mse"],target["episode_mse"],seed=5114)
        y,g = targets["native_calibration_target"],targets["native_calibration_group"]
        persistence = paired_metrics(np.zeros_like(y),y,g,np.ones(len(y),bool))["all"]["episode_macro_rms"]
        checks = {key+"_gain":value["gain"] >= .1 for key,value in changes.items()}
        checks.update({key+"_interval":value["bootstrap_95_interval"][0] > 0 for key,value in changes.items()})
        checks["persistence"] = t["displacement"]["all"]["episode_macro_rms"] <= .8*persistence
        for domain in ("source","native"):
            bb,tt = (results[k][domain+"_calibration"]["actual"] for k in (bk,tk))
            checks[domain+"_endpoint"] = tt["endpoint"]["episode_macro_rms"] <= 1.10*bb["endpoint"]["episode_macro_rms"]
            for metric in ("latent_mse","proprio_mse"):
                checks[domain+"_"+metric] = tt[metric] <= 1.05*bb[metric]
        checks["legacy_regret"] = legacy[tk]["mean_regret"] <= legacy[bk]["mean_regret"]+1e-8
        comparisons[str(seed)] = dict(changes=changes,persistence_rms=persistence,checks=checks,developer_passed=all(checks.values()))
    return comparisons


def execute(reg, output, budget):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(6614)
    parent,head = setup(reg)
    parent_hash,head_hash = module_hash(parent),module_hash(head)
    if sum(p.numel() for p in parent.parameters()) != 13121209 or sum(p.numel() for p in head.parameters()) != 115714:
        raise ValueError("owned/readout parameter counts changed")
    data,windows = assemble(reg,parent,head,audit=False)
    for domain,expected in (("source",100),("native",48)):
        fit,cal = subset(data[domain],"fit"),subset(data[domain],"calibration")
        if len(set(fit["group"])) != expected or set(fit["group"]) & set(cal["group"]):
            raise ValueError("fit/calibration partition invalid")
        if set(data[domain]["role"]) != {"fit","calibration"}:raise ValueError("unexpected role")
    if len(subset(data["source"],"fit")["belief"]) != 3005 or len(subset(data["native"],"fit")["belief"]) != 2351:
        raise ValueError("fit population changed")
    predictions = {}
    qualification = qualify(parent,head,data,windows,reg,budget,predictions)
    save(output/"qualification.json",qualification)
    print(json.dumps(dict(phase="qualified",**qualification)),flush=True)
    old = read(ROOT/reg["T56_training"])
    models,training = {},{}
    for seed in (5114,5115):
        samples=[]
        for arm in ("base","endpoint"):
            trainer = make(parent,head,data,reg,arm,seed)
            frozen = frozen_hash(trainer.model)
            if sum(p.numel() for p in trainer.model.parameters() if p.requires_grad) != 446208:
                raise ValueError("trainable count changed")
            trace=[]
            for _ in range(200):trace.append(budget.update(trainer,"pair"))
            if frozen_hash(trainer.model) != frozen:raise ValueError("frozen state changed")
            key=f"{seed}_{arm}";digest=module_hash(trainer.model)
            if arm == "base" and (digest != old[key]["final_model_sha256"] or trace != old[key]["trace"]):
                raise ValueError("T56 base did not reproduce exactly")
            samples.append([r["indices"] for r in trace])
            if samples[-1] != [r["indices"] for r in old[f"{seed}_base"]["trace"]]:
                raise ValueError("paired historical sampling mismatch")
            training[key]=dict(trace=trace,final_model_sha256=digest,contract=trainer.contract)
            models[key]=trainer.model
            save(output/(key+"_training.json"),training[key])
            print(json.dumps(dict(phase="trained",arm=key,updates=200)),flush=True)
        if samples[0] != samples[1]:raise ValueError("unmatched arms")
    # No selection or optimizer calls follow access to endpoint calibration scores.
    save(output/"endpoints_locked.json",{k:v["final_model_sha256"] for k,v in training.items()})
    results={}
    for domain in ("source","native"):
        name=domain+"_calibration";d=subset(data[domain],"calibration")
        expected_groups=22 if domain=="source" else 12
        if len(set(d["group"])) != expected_groups:raise ValueError("calibration groups changed")
        if domain=="native" and len(d["group"]) != 588:raise ValueError("calibration rows changed")
        for key,value in dict(target=d["centroid"]-d["anchor"],endpoint_target=d["centroid"],latent_target=d["latent"],proprio_target=d["proprio"],group=d["group"]).items():
            predictions[name+"_"+key]=value
        for key,model in models.items():
            results.setdefault(key,{})[name]={}
            for mode in ("actual","zero"):
                budget.check()
                score,values=measure(model,head,d,mode)
                results[key][name][mode]=score
                for suffix,value in values.items():predictions[key+"_"+name+"_"+mode+"_"+suffix]=value
    budget.check()
    legacy=legacy_evaluate(models,head,reg,predictions)
    if any(len(v["cases"]) != 12 for v in legacy.values()):raise ValueError("legacy case contract changed")
    for key,values in legacy.items():
        for case in values["cases"]:
            costs=predictions[key+f"_legacy_{case['index']:02d}_cost"]
            ordered=np.sort(costs)
            case["cost_margin"]=float(ordered[1]-ordered[0])
    comparisons=compare(results,legacy,predictions)
    if module_hash(parent) != parent_hash or module_hash(head) != head_hash:raise ValueError("parent/readout mutated")
    if any(module_hash(models[k]) != v["final_model_sha256"] for k,v in training.items()):raise ValueError("endpoint mutated during evaluation")
    np.savez_compressed(output/"predictions.npz",**predictions)
    save(output/"training.json",training)
    result=dict(schema="aistheion.endpoint-balance.v1",unit="T66",status="executed",registration_sha256=reg["_hash"],qualification=qualification,results=results,legacy=legacy,comparisons=comparisons,developer_passed=all(c["developer_passed"] for c in comparisons.values()),scientific_adoption=False,base_exact_T56=True,matched_samples=True,parent_readout_unchanged=True,audit_prediction_access=False,endpoint_calibration_after_all_models_locked=True,compute=dict(pair_updates=800,qualification_updates=6,row_presentations=806*81),protocol="sensorimotor-v1 draft-2026-09-11.8 unchanged")
    save(output/"result.json",result)
    print(json.dumps(dict(phase="complete",comparisons=comparisons)),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--ledger",type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration)
    if reg["unit"] != "T66" or reg["registered_unix"] >= time.time():raise ValueError("prior T66 registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p) != h:raise ValueError("pinned input changed: "+p)
    validate_proposal(read(ROOT/reg["proposal"]))
    if not read(ROOT/reg["qualification_result"])["readout_gate"]["passed"]:raise ValueError("readout qualification missing")
    reg["_hash"]=sha(args.registration)
    args.output.mkdir(parents=True,exist_ok=False)
    budget=Budget(args.ledger,reg["_hash"])
    budget.state["runs"].append(dict(output=args.output.name,status="started"));budget.flush()
    try:
        execute(reg,args.output,budget)
        budget.check();budget.state["runs"][-1]["status"]="complete"
    except Exception as exc:
        budget.state["runs"][-1]["status"]="failed"
        save(args.output/"failure.json",dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        budget.flush()


if __name__ == "__main__":main()
