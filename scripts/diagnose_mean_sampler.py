"""Registered fit/calibration diagnostics at fixed, hash-reproduced endpoints."""
from pathlib import Path
from copy import deepcopy
import argparse, json, sys, time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from run_anchored_dynamics_pair import read,sha,save,assemble,subset
from run_displacement_dynamics_pair import setup
from run_candidate_centered_dynamics import make_trainer
from aistheion.training.cached_h4 import core_outputs,parameter_gradient,frozen_hash
from aistheion.training.block_dynamics import freeze_coordinates,module_hash
from aistheion.diagnostics.mean_residual import (
    position_terms,subset_correction,error_decomposition,vector_summary,routing)


def calibration(reg, output_arrays):
    results={}
    for unit in ("T52","T54"):
        with np.load(ROOT/reg["prediction_files"][unit],allow_pickle=False) as z:
            allowed=[k for k in z.files if "native_calibration" in k]
            for k in allowed:
                if "audit" in k:raise ValueError("audit key prohibited")
                output_arrays[unit+"_"+k]=z[k].copy()
        a={k[len(unit)+1:]:v for k,v in output_arrays.items() if k.startswith(unit+"_")}
        target=a["native_calibration_target"];end=a["native_calibration_endpoint_target"]
        groups=a["native_calibration_group"]
        names=["parent"]+[str(s)+"_"+arm for s in (5114,5115)
                          for arm in (("base","displacement") if unit=="T52" else ("base","centered"))]
        results[unit]={}
        for arm in names:
            key=arm+"_native_calibration_actual"
            results[unit][arm]={"displacement":error_decomposition(a[key],target,groups),
                               "endpoint":error_decomposition(a[key+"_endpoint"],end,groups)}
    for suffix in ("target","endpoint_target","group"):
        np.testing.assert_array_equal(output_arrays["T52_native_calibration_"+suffix],
                                      output_arrays["T54_native_calibration_"+suffix])
    return results


def tensor_rows(data, indices):
    return {k:torch.as_tensor(data[k][indices],dtype=torch.float32)
            for k in ("belief","actions","latent","proprio","centroid")}


def base_loss(z,prop,data):
    return (z-data["latent"]).square().mean()+(prop-data["proprio"]).square().mean()


def source_population_gradient(model,data):
    groups=data["group"]
    weights=np.array([1/(len(set(groups))*np.sum(groups==g)) for g in groups],dtype=np.float32)
    total=None
    for start in range(0,len(groups),128):
        sl=slice(start,start+128);d=tensor_rows(data,sl)
        z,prop=core_outputs(model,d["belief"],d["actions"])
        rows=(z-d["latent"]).square().mean(1)+(prop-d["proprio"]).square().mean(1)
        g=parameter_gradient((rows*torch.tensor(weights[sl])).sum(),model)
        total=g if total is None else total+g
    return total


def group_gradients(model,head,native,source,out,key):
    source_grad=source_population_gradient(model,source)
    total=None;gram_rows=[];losses=[];max_gap=0.
    group_ids=sorted(set(native["group"]))
    for group in group_ids:
        ids=np.flatnonzero(native["group"]==group)
        d=tensor_rows(native,ids);z,prop=core_outputs(model,d["belief"],d["actions"])
        terms=position_terms(head(z),d["centroid"])
        terms={"base":base_loss(z,prop,d),**terms}
        order=("base","mean","centered","endpoint")
        vectors=torch.stack([parameter_gradient(terms[k],model,retain=k!="endpoint") for k in order])
        gap=float((vectors[3]-vectors[1]-vectors[2]).abs().max())
        max_gap=max(max_gap,gap)
        if gap>2e-5:raise ValueError("endpoint gradient decomposition failed")
        dv=vectors.double()
        total=dv.clone() if total is None else total+dv
        gram_rows.append((dv@dv.T).numpy())
        losses.append([float(terms[k].detach()) for k in order])
    population=total/len(group_ids)
    # Include the unchanged source-domain contribution in total-base diagnostics.
    mixed=.5*(population[0]+source_grad)
    global_vectors=torch.stack([mixed,population[1],population[2],population[3],source_grad])
    gram=(global_vectors.double()@global_vectors.double().T).numpy()
    group_gram=np.stack(gram_rows)
    out[key+"_population_gram"]=gram
    out[key+"_group_gram"]=group_gram
    out[key+"_group_losses"]=np.asarray(losses)
    out[key+"_group_ids"]=np.asarray(group_ids)
    norms=np.sqrt(np.maximum(np.diag(gram),0))
    cos=np.divide(gram,np.outer(norms,norms),out=np.zeros_like(gram),where=np.outer(norms,norms)>0)
    # Exact finite-population variance of a single complete native group.
    native_variance=float(group_gram[:,0,0].mean()-population[0].square().sum())
    result={"gradient_order":["mixed_base","mean","centered","endpoint","source_base"],
      "group_gradient_order":["native_base","mean","centered","endpoint"],
      "population_gram":gram.tolist(),"population_cosine":cos.tolist(),
      "group_count":len(group_ids),"gradient_decomposition_max_gap":max_gap,
      "mean_centered_cosine":float(cos[1,2]),
      "base_centered_cosine":float(cos[0,2]),
      "negative_centered_SGD_direction_mean_loss_derivative":float(-gram[1,2]),
      "population_losses":dict(zip(("native_base","mean","centered","endpoint"),np.mean(losses,axis=0).tolist())),
      "single_group_native_base_gradient_variance_exact":native_variance}
    return result,population[[0,2]].clone()


def draw_banks(native,reg):
    rng=np.random.default_rng(reg["sampler_seed"])
    groups=sorted(set(native["group"]))
    ids=[np.flatnonzero(native["group"]==g) for g in groups]
    result={}
    for mode in ("full_group","independent32","independent49","diverse7x7"):
        draws=[]
        for _ in range(reg["sampler_draws"]):
            if mode=="full_group":
                g=int(rng.integers(len(groups)));chunks=[ids[g].tolist()];populations=[len(ids[g])]
            elif mode=="diverse7x7":
                choices=rng.integers(len(groups),size=7)
                chunks=[rng.choice(ids[g],size=7,replace=False).tolist() for g in choices]
                populations=[len(ids[g]) for g in choices]
            else:
                choices=rng.integers(len(groups),size=int(mode.removeprefix("independent")))
                chunks=[[int(rng.choice(ids[g])) for g in choices]];populations=[]
            draws.append({"chunks":chunks,"populations":populations})
        result[mode]=draws
    return result


def sampler_diagnosis(model,head,native,population,reg,out):
    banks=draw_banks(native,reg);result={}
    for mode,draws in banks.items():
        bg=[];cg=[];counts=[];distinct=[]
        for draw in draws:
            flat=sum(draw["chunks"],[])
            d=tensor_rows(native,flat);z,prop=core_outputs(model,d["belief"],d["actions"])
            base=base_loss(z,prop,d)
            centered=None
            if draw["populations"]:
                xy=head(z);pieces=[];offset=0
                for ids,n in zip(draw["chunks"],draw["populations"]):
                    m=len(ids);sl=slice(offset,offset+m);offset+=m
                    pieces.append(subset_correction(n,m)*position_terms(xy[sl],d["centroid"][sl])["centered"])
                centered=torch.stack(pieces).mean()
            bg.append(parameter_gradient(base,model,retain=centered is not None))
            if centered is not None:cg.append(parameter_gradient(centered,model))
            counts.append(len(flat));distinct.append(len(set(native["group"][flat])))
        values={"native_rows":counts,"distinct_prefixes":distinct}
        for name,vec,target in (("base",bg,population[0]),("centered",cg,population[1])):
            if not vec:continue
            x=torch.stack(vec).double().numpy();t=target.double().numpy()
            summary=vector_summary(x,t)
            out[mode+"_"+name+"_squared_errors"]=np.sum((x-t)**2,1)
            out[mode+"_"+name+"_squared_norms"]=np.sum(x*x,1)
            out[mode+"_"+name+"_dot_population"]=x@t
            out[mode+"_"+name+"_mean_squared_norm"]=np.asarray(np.sum(x.mean(0)**2))
            out[mode+"_"+name+"_population_squared_norm"]=np.asarray(t@t)
            values[name]=summary
        result[mode]=values
        print(json.dumps({"phase":"sampler","mode":mode,"base_error":values["base"]["mean_squared_error"]}),flush=True)
    return result,banks


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();reg=read(a.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned input changed: "+p)
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(5414)
    start=time.time();saved={};cal=calibration(reg,saved)
    oldpath=ROOT/reg["T54_registration"];old=read(oldpath);old["_hash"]=sha(oldpath)
    parent,head=setup(old);before=module_hash(parent);head_before=module_hash(head)
    data,_=assemble(old,parent,head,audit=False)
    source,native=subset(data["source"],"fit"),subset(data["native"],"fit")
    freeze_coordinates(parent)
    gradients={};replay={}
    gradients["parent"],population=group_gradients(parent,head,native,source,saved,"parent")
    sampler,banks=sampler_diagnosis(parent,head,native,population,reg,saved)
    expected=read(ROOT/reg["T54_training"])
    for seed in (5114,5115):
        for arm,w in (("base",0.),("centered",100.)):
            key=f"{seed}_{arm}"
            trainer=make_trainer(parent,head,data,old,w,seed)
            before_frozen=frozen_hash(trainer.model)
            for target in expected[key]["trace"]:
                if trainer.update()!=target:raise ValueError("fixed endpoint replay differs: "+key)
            digest=module_hash(trainer.model)
            if digest!=expected[key]["final_model_sha256"]:raise ValueError("fixed checkpoint hash differs")
            if frozen_hash(trainer.model)!=before_frozen:raise ValueError("frozen representation changed")
            gradients[key],_=group_gradients(trainer.model,head,native,source,saved,key)
            if module_hash(trainer.model)!=digest:raise ValueError("gradient diagnostic mutated checkpoint")
            replay[key]={"sha256":digest,"updates":200,"exact_trace":True}
            print(json.dumps({"phase":"fixed_endpoint","arm":key,"mean_centered_cosine":gradients[key]["mean_centered_cosine"]}),flush=True)
            del trainer
    if module_hash(parent)!=before or module_hash(head)!=head_before:raise ValueError("parent/readout changed")
    decision=routing(sampler,{k:v["displacement"] for k,v in cal["T54"].items()},
                      {k:v["mean_centered_cosine"] for k,v in gradients.items()})
    np.savez_compressed(a.output/"diagnostics.npz",**saved)
    save(a.output/"sampling_receipt.json",banks)
    result={"schema":"aistheion.mean-sampler-diagnostic.v1","unit":"T55","status":"measured",
       "registration_sha256":sha(a.registration),"calibration":cal,"gradients":gradients,
       "sampler":sampler,"routing":decision,"replayed_fixed_checkpoints":replay,
       "new_treatment_updates":0,"historical_replay_updates":800,"audit_scored":0,
       "new_weight_files":0,"GPU":False,"data_roles":"gradients: fit only; predictions: native calibration only",
       "precision":"CPU FP32 autograd, FP64 diagnostic reductions",
       "gradient_interpretation":"local raw gradient/SGD directions, not Adam trajectory attribution",
       "sampler_interpretation":"native contribution only at common parent; not a causal endpoint intervention",
       "diagnostics_sha256":sha(a.output/"diagnostics.npz"),"sampling_sha256":sha(a.output/"sampling_receipt.json"),
       "elapsed_seconds":time.time()-start}
    save(a.output/"result.json",result)
    print(json.dumps({"phase":"complete","routing":decision,"elapsed_seconds":result["elapsed_seconds"]}),flush=True)


if __name__=="__main__":main()

