"""Registered strict common-descent qualification under an AdamW norm budget."""
from pathlib import Path
from copy import deepcopy
import argparse,json,sys,time,io
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from run_anchored_dynamics_pair import read,sha,save,assemble,subset,equal
from run_displacement_dynamics_pair import setup
from run_mean_control_pair import make_trainer
from aistheion.training.block_dynamics import module_hash
from aistheion.training.cached_h4 import core_outputs,parameter_gradient,frozen_hash
from aistheion.diagnostics.mean_target import mean_decomposition,restore_probe_state
from aistheion.training.projected_step import (
 parameter_vector,set_parameter_vector,propose,fit_acceptance)
from aistheion.training.common_descent import common_direction,common_trial


def full_metrics(model,head,data):
    """Return equal-group full-bank metrics and independently checkable row errors."""
    metrics={};raw={}
    for domain,d in data.items():
        xy=[];le=[];pe=[]
        with torch.no_grad():
            for start in range(0,len(d["belief"]),128):
                sl=slice(start,start+128)
                z,p=core_outputs(model,torch.tensor(d["belief"][sl],dtype=torch.float32),
                                 torch.tensor(d["actions"][sl],dtype=torch.float32))
                if domain=="native":xy.append(head(z).numpy())
                le.extend(np.mean((z.numpy().astype(float)-d["latent"][sl])**2,axis=1))
                pe.extend(np.mean((p.numpy().astype(float)-d["proprio"][sl])**2,axis=1))
        le,pe=np.array(le),np.array(pe);g=d["group"]
        metrics[domain]={"latent_mse":float(np.mean([le[g==k].mean() for k in sorted(set(g))])),
                         "proprio_mse":float(np.mean([pe[g==k].mean() for k in sorted(set(g))]))}
        raw[domain+"_latent_errors"]=le;raw[domain+"_proprio_errors"]=pe
        if domain=="native":
            xy=np.concatenate(xy)
            metrics[domain].update(mean_decomposition(xy,d["centroid"],d["anchor_prediction"],d["anchor"],g)["summary"])
            raw["native_xy"]=xy
    return metrics,raw


def objective_gradients(model,head,d):
    rows=[];values=np.zeros(3);keys=sorted(set(d["group"]))
    accumulated=None
    for key in keys:
        ix=d["group"]==key
        z,_=core_outputs(model,torch.tensor(d["belief"][ix],dtype=torch.float32),torch.tensor(d["actions"][ix],dtype=torch.float32))
        e=(head(z)-torch.tensor(d["centroid"][ix],dtype=torch.float32))/256
        off=torch.tensor((d["anchor_prediction"][ix]-d["anchor"][ix])/256,dtype=torch.float32)
        losses=(e.mean(0).square().mean(),(e-off).mean(0).square().mean(),(e-e.mean(0)).square().mean())
        gradients=np.stack([parameter_gradient(loss,model,j<2).numpy() for j,loss in enumerate(losses)]).astype(float)
        accumulated=gradients/len(keys) if accumulated is None else accumulated+gradients/len(keys)
        values+=np.array([float(x.detach()) for x in losses])/len(keys)
    return accumulated,values


def cal_checks(before,after):
    checks={}
    for k in ("endpoint_mean_mse","displacement_mean_mse","centered_mse"):
        checks[k]=after["native"][k]<=1.01*before["native"][k]+1e-8
    for domain in ("source","native"):
        for k in ("latent_mse","proprio_mse"):
            checks[domain+"_"+k]=after[domain][k]<=1.01*before[domain][k]+1e-8
    return checks


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned input changed: "+p)
    args.output.mkdir(parents=True,exist_ok=False);start=time.time()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(6014)
    prior=read(ROOT/reg["T57_registration"]);prior["_hash"]=sha(ROOT/reg["T57_registration"])
    beta=read(ROOT/reg["T57_qualification"])["mean_weight"]
    parent,head=setup(prior);ph,hh=module_hash(parent),module_hash(head)
    data,_=assemble(prior,parent,head,audit=False)
    banks={role:{domain:subset(d,role) for domain,d in data.items()} for role in ("fit","calibration")}
    artifacts={};measurements={};counter=0
    for role,bank in banks.items():
        for domain,d in bank.items():
            if set(d["role"])!={role}:raise ValueError("role mismatch")
            artifacts[role+"_"+domain+"_group"]=d["group"]
        d=bank["native"]
        with torch.no_grad():d["anchor_prediction"]=head(torch.tensor(d["anchor_latent"],dtype=torch.float32)).numpy()
        for key in ("centroid","anchor","anchor_prediction"):artifacts[role+"_native_"+key]=d[key]
    traces=read(ROOT/reg["T57_training"]);results={};gradient_checks={}
    for seed in reg["seeds"]:
        arm=f"{seed}_mean";trainer=make_trainer(parent,head,data,prior,beta,seed)
        replay=[trainer.update() for _ in range(200)]
        if replay!=traces[arm]["trace"] or module_hash(trainer.model)!=traces[arm]["final_model_sha256"]:
            raise ValueError("historical replay mismatch")
        original=trainer.state_dict();origin_vector=parameter_vector(trainer.model);frozen=frozen_hash(trainer.model)
        def measure(role,tag):
            nonlocal counter
            value,raw=full_metrics(trainer.model,head,banks[role])
            key=f"m{counter:04d}";counter+=1
            measurements[key]={"role":role,"tag":tag,"metrics":value}
            for k,a in raw.items():artifacts[key+"_"+k]=a
            return value,key
        fit0,fit_key=measure("fit",arm+"_origin");cal0,cal_key=measure("calibration",arm+"_origin")
        gradients,values=objective_gradients(trainer.model,head,banks["fit"]["native"])
        numerical=[]
        for j,key in enumerate(("endpoint_mean_mse","displacement_mean_mse","centered_mse")):
            norm=np.linalg.norm(gradients[j])
            if norm<=1e-12:raise ValueError("degenerate full-fit mean gradient")
            direction=torch.tensor(gradients[j]/norm,dtype=origin_vector.dtype);vals=[]
            for sign in (1,-1):
                set_parameter_vector(trainer.model,origin_vector+sign*.001*direction)
                x,_=measure("fit",arm+f"_finite_difference_{j}_{sign}")
                vals.append(x["native"][key]/(2*256**2))
            set_parameter_vector(trainer.model,origin_vector)
            derivative=(vals[0]-vals[1])/.002
            relative=abs(derivative-norm)/norm
            if relative>.02:raise ValueError("full-bank gradient finite difference failed")
            numerical.append({"norm":float(norm),"finite_difference":derivative,"relative_error":relative})
        np.testing.assert_allclose(values,[fit0["native"][k]/(2*256**2) for k in ("endpoint_mean_mse","displacement_mean_mse","centered_mse")],rtol=2e-5,atol=1e-8)
        gradient_checks[arm]={"full_bank_values":values.tolist(),"finite_difference":numerical}
        rows=[]
        for batch_id in range(reg["probe_batches"]):
            before,proposal,raw,trace=propose(trainer);guard=deepcopy(before)
            if not equal(trainer.state_dict(),before):raise ValueError("raw proposal did not restore")
            unit,certificate=common_direction(gradients,reg["contract"]["margin"])
            radius=float(raw.norm());direction=radius*unit
            certificate["radius"]=radius
            # Score the unmodified trial as an explicit control, never as scale selection input.
            restore_probe_state(trainer,proposal)
            raw_fit,raw_fit_key=measure("fit",arm+f"_raw_{batch_id}")
            raw_cal,raw_cal_key=measure("calibration",arm+f"_raw_{batch_id}")
            restore_probe_state(trainer,before)
            selected_measurements=[]
            def measure_fit():
                value,key=measure("fit",arm+f"_common_{batch_id}")
                selected_measurements.append(key)
                return value
            if certificate["feasible"] and radius>0:
                trial=common_trial(trainer,before,proposal,torch.tensor(direction),radius,
                                   reg["contract"]["scales"],measure_fit)
            else:
                trial={"accepted":False,"alpha":None,"trace":[],"before":fit0,"reason":"linear_margin_or_radius"}
            final=trainer.state_dict()
            if not equal(before,guard):raise ValueError("origin snapshot mutated")
            if trial["accepted"]:
                for k in ("optimizer","step","generators","torch_rng","contract"):
                    if not equal(final[k],proposal[k]):raise ValueError("accepted state semantics mismatch")
                buffer=io.BytesIO();torch.save(final,buffer);buffer.seek(0)
                restored=torch.load(buffer,weights_only=False,map_location="cpu")
                restore_probe_state(trainer,restored)
                if not equal(trainer.state_dict(),final):raise ValueError("accepted RAM state roundtrip failed")
                cal,key=measure("calibration",arm+f"_accepted_{batch_id}")
                checks=cal_checks(cal0,cal)
            else:
                if not equal(final,before):raise ValueError("rejected state changed")
                cal,key,checks=None,None,None
            rows.append({"batch":batch_id,"indices":trace["indices"],"proposal_trace":trace,
               "common_direction":certificate,"raw_fit":raw_fit,"raw_calibration":raw_cal,
               "raw_fit_measurement":raw_fit_key,"raw_calibration_measurement":raw_cal_key,
               "raw_fit_checks":fit_acceptance(fit0,raw_fit,float(raw.norm()),float(raw.norm())),
               "fit_trial":trial,"fit_measurements":selected_measurements,
               "calibration":cal,"calibration_measurement":key,"calibration_checks":checks,
               "state_semantics_checked":True,"accepted_ram_roundtrip":True if trial["accepted"] else None})
            restore_probe_state(trainer,before)
            # Move only to the next independent batch; model and moments stay at step 200.
            for gen,state in zip(trainer.generators,proposal["generators"]):gen.set_state(state)
            print(json.dumps({"phase":"probe","arm":arm,"batch":batch_id,"accepted":trial["accepted"],"alpha":trial["alpha"]}),flush=True)
        restore_probe_state(trainer,original)
        if not equal(trainer.state_dict(),original) or frozen_hash(trainer.model)!=frozen:raise ValueError("endpoint restore failed")
        accepted=[x for x in rows if x["fit_trial"]["accepted"]]
        results[arm]={"replay_sha256":module_hash(trainer.model),"exact_replay":True,
          "before_fit":fit0,"before_calibration":cal0,"origin_fit_measurement":fit_key,"origin_calibration_measurement":cal_key,
          "probes":rows,"accepted_count":len(accepted),
          "route_passed":len(accepted)>=2 and all(all(x["calibration_checks"].values()) for x in accepted)}
    if module_hash(parent)!=ph or module_hash(head)!=hh:raise ValueError("parent/head changed")
    np.savez_compressed(args.output/"arrays.npz",**artifacts)
    result={"schema":"aistheion.common-descent.v1","unit":"T60","status":"qualification measured",
      "registration_sha256":sha(args.registration),"results":results,"gradient_checks":gradient_checks,
      "measurements":measurements,"route_passed":all(x["route_passed"] for x in results.values()),
      "replayed_updates":400,"raw_adamw_proposals":8,"new_training_endpoints":0,
      "audit_prediction_arrays_decoded":0,"legacy_cases_scored":0,"parent_head_unchanged":True,
      "arrays_sha256":sha(args.output/"arrays.npz"),"elapsed_seconds":time.time()-start}
    save(args.output/"result.json",result)
    print(json.dumps({"phase":"complete","seconds":result["elapsed_seconds"],"route_passed":result["route_passed"],
                      "counts":{k:v["accepted_count"] for k,v in results.items()},"arrays":len(artifacts)}),flush=True)
if __name__=="__main__":main()

