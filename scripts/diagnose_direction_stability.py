"""Registered group sensitivity of fixed-endpoint common descent, without training."""
from pathlib import Path
from copy import deepcopy
import argparse,json,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from qualify_common_descent import (
 read,sha,save,assemble,subset,equal,setup,make_trainer,module_hash,frozen_hash,
 parameter_vector,set_parameter_vector,propose,restore_probe_state,
 full_metrics,objective_gradients,cal_checks,common_direction,common_trial)
from aistheion.diagnostics.direction_stability import fixed_folds,select_groups,slope_summary

TERMS=("endpoint_mean_mse","displacement_mean_mse","centered_mse")
FACTOR=2*256**2


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration);c=reg["contract"]
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned input changed: "+p)
    args.output.mkdir(parents=True,exist_ok=False);start=time.time()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(6114)
    prior=read(ROOT/reg["T57_registration"]);prior["_hash"]=sha(ROOT/reg["T57_registration"])
    beta=read(ROOT/reg["T57_qualification"])["mean_weight"]
    parent,head=setup(prior);ph,hh=module_hash(parent),module_hash(head)
    data,_=assemble(prior,parent,head,audit=False)
    banks={role:{dom:subset(d,role) for dom,d in data.items()} for role in ("fit","calibration")}
    for bank in banks.values():
        d=bank["native"]
        with torch.no_grad():d["anchor_prediction"]=head(torch.tensor(d["anchor_latent"],dtype=torch.float32)).numpy()
    folds=fixed_folds(banks["fit"]["native"]["group"])
    if folds!=c["folds"]:raise ValueError("fold identity mismatch")
    fitkeys=sorted(set(banks["fit"]["native"]["group"]))
    if len(fitkeys)!=48:raise ValueError("wrong native fit bank")
    for i,omitted in enumerate(folds):
        for role,keys in (("construction",sorted(set(fitkeys)-set(omitted))),("omitted",omitted)):
            banks[f"{role}{i}"]={"source":banks["fit"]["source"],
                                "native":select_groups(banks["fit"]["native"],keys)}
    artifacts={};measurements={};counter=0
    for role,bank in banks.items():
        for dom,d in bank.items():artifacts[role+"_"+dom+"_group"]=d["group"]
        for k in ("centroid","anchor","anchor_prediction"):artifacts[role+"_native_"+k]=bank["native"][k]
    historical=read(ROOT/reg["T57_training"]);t60=read(ROOT/reg["T60_result"]);results={}
    for seed in reg["seeds"]:
        arm=f"{seed}_mean";trainer=make_trainer(parent,head,data,prior,beta,seed)
        trace=[trainer.update() for _ in range(200)]
        if trace!=historical[arm]["trace"] or module_hash(trainer.model)!=historical[arm]["final_model_sha256"]:
            raise ValueError("historical replay mismatch")
        original=trainer.state_dict();origin=parameter_vector(trainer.model);frozen=frozen_hash(trainer.model)
        before,proposal,raw,rawtrace=propose(trainer);guard=deepcopy(before);radius=float(raw.norm())
        reference=t60["results"][arm]["probes"][0]
        if rawtrace["indices"]!=reference["indices"] or radius!=reference["common_direction"]["radius"]:
            raise ValueError("T60 proposal identity/radius mismatch")
        def measure(role,tag):
            nonlocal counter
            value,arrays=full_metrics(trainer.model,head,banks[role]);key=f"m{counter:04d}";counter+=1
            measurements[key]={"role":role,"tag":tag,"metrics":value}
            for k,a in arrays.items():artifacts[key+"_"+k]=a
            return value,key
        baselines={}
        for role in banks:baselines[role]=measure(role,arm+"_origin")
        gradient_sets={};directions={};certificates={}
        for name,role in [("full","fit")]+[(f"fold{i}",f"construction{i}") for i in range(4)]:
            g,val=objective_gradients(trainer.model,head,banks[role]["native"])
            np.testing.assert_allclose(val,[baselines[role][0]["native"][k]/FACTOR for k in TERMS],rtol=2e-5,atol=1e-8)
            directions[name],certificates[name]=common_direction(g,c["margin"])
            gradient_sets[name]=g
        rows={}
        for name,role in [("full","fit")]+[(f"fold{i}",f"construction{i}") for i in range(4)]:
            restore_probe_state(trainer,before);keys=[]
            def fit_measure():
                value,key=measure(role,arm+"_"+name+"_trial");keys.append(key);return value
            if certificates[name]["feasible"]:
                trial=common_trial(trainer,before,proposal,torch.tensor(radius*directions[name]),radius,c["scales"],fit_measure)
            else:trial={"accepted":False,"alpha":None,"trace":[],"before":baselines[role][0],"reason":"linear_margin"}
            final=trainer.state_dict()
            if trial["accepted"]:
                for k in ("optimizer","step","generators","torch_rng","contract"):
                    if not equal(final[k],proposal[k]):raise ValueError("accepted optimizer semantics mismatch")
            elif not equal(final,before):raise ValueError("rejected state mismatch")
            outcomes={}
            if trial["accepted"]:
                roles=["fit","calibration"]+([] if name=="full" else ["omitted"+name[-1]])
                for target in roles:
                    val,key=measure(target,arm+"_"+name+"_accepted")
                    outcomes[target]={"measurement":key,"checks":cal_checks(baselines[target][0],val)}
            rows[name]={"construction_role":role,"certificate":certificates[name],
                        "cosine_to_full":float(directions[name]@directions["full"]),
                        "trial":trial,"fit_measurements":keys,"outcomes":outcomes,"state_checked":True}
            if name=="full":
                if trial["alpha"]!=reference["fit_trial"]["alpha"] or trial["accepted"]!=reference["fit_trial"]["accepted"]:
                    raise ValueError("T60 full reference acceptance mismatch")
                for target,expected in (("fit",reference["fit_trial"]["trace"][-1]["metrics"]),("calibration",reference["calibration"])):
                    actual=measurements[outcomes[target]["measurement"]]["metrics"]
                    if actual!=expected:raise ValueError("T60 full reference metric mismatch")
            restore_probe_state(trainer,before)
            if not equal(trainer.state_dict(),before) or not equal(before,guard):raise ValueError("transaction restore failed")
            print(json.dumps({"phase":"fold","arm":arm,"name":name,"accepted":trial["accepted"],"alpha":trial["alpha"]}),flush=True)
        # All finite-step choices are now frozen. Gradients on other groups are descriptive only.
        group_stats={}
        names=list(directions)
        for bankrole in ("fit","calibration"):
            d=banks[bankrole]["native"];groupkeys=sorted(set(d["group"]));slopes=[];norms=[];vals=[]
            for group in groupkeys:
                ix=d["group"]==group;one={k:v[ix] for k,v in d.items()}
                g,value=objective_gradients(trainer.model,head,one)
                slopes.append(np.stack([g@directions[name] for name in names]))
                norms.append(np.linalg.norm(g,axis=1));vals.append(value)
            slopes=np.array(slopes);norms=np.array(norms);vals=np.array(vals)
            artifacts[arm+"_"+bankrole+"_slopes"]=slopes
            artifacts[arm+"_"+bankrole+"_gradient_norms"]=norms
            artifacts[arm+"_"+bankrole+"_objective_values"]=vals
            artifacts[arm+"_"+bankrole+"_gradient_groups"]=np.array(groupkeys)
            group_stats[bankrole]=(groupkeys,slopes,norms)
        finite=[]
        for name in names:
            if name=="full":continue
            i=int(name[-1]);j=names.index(name);unit=directions[name]
            roles=(f"construction{i}",f"omitted{i}","calibration")
            fdmeasure={}
            for sign in (1,-1):
                set_parameter_vector(trainer.model,origin+sign*c["finite_difference"]["epsilon"]*torch.tensor(unit,dtype=origin.dtype))
                for role in roles:fdmeasure[(sign,role)]=measure(role,arm+"_"+name+f"_fd{sign}")
            set_parameter_vector(trainer.model,origin)
            summaries={}
            for role in roles:
                domain="calibration" if role=="calibration" else "fit"
                groupkeys,slopes,norms=group_stats[domain]
                selected=set(banks[role]["native"]["group"]);mask=np.array([g in selected for g in groupkeys])
                analytic=slopes[mask,j].mean(0)
                actual=(np.array([fdmeasure[(1,role)][0]["native"][k] for k in TERMS])-
                        np.array([fdmeasure[(-1,role)][0]["native"][k] for k in TERMS]))/(2*c["finite_difference"]["epsilon"]*FACTOR)
                tol=c["finite_difference"]["absolute_tolerance"]+c["finite_difference"]["relative_tolerance"]*np.abs(analytic)
                if np.any(np.abs(actual-analytic)>tol):raise ValueError("directional finite difference failed")
                normalized=slopes[mask,j]/np.maximum(norms[mask],1e-30)
                summaries[role]={**slope_summary(slopes[mask,j]*FACTOR),
                    "mean_group_normalized_slopes":normalized.mean(0).tolist()}
                finite.append({"name":name,"role":role,"plus":fdmeasure[(1,role)][1],"minus":fdmeasure[(-1,role)][1],
                               "analytic":analytic.tolist(),"finite_difference":actual.tolist(),"passed":True})
            rows[name]["group_summaries"]=summaries
        restore_probe_state(trainer,original)
        if not equal(trainer.state_dict(),original) or frozen_hash(trainer.model)!=frozen:raise ValueError("endpoint restore failed")
        results[arm]={"replay_sha256":module_hash(trainer.model),"exact_replay":True,"radius":radius,
                      "raw_proposal_indices":rawtrace["indices"],"baselines":{k:key for k,(_,key) in baselines.items()},
                      "direction_names":names,"directions":rows,"finite_difference":finite,"state_restored":True}
    if module_hash(parent)!=ph or module_hash(head)!=hh:raise ValueError("frozen parent/head changed")
    np.savez_compressed(args.output/"arrays.npz",**artifacts)
    save(args.output/"result.json",{"schema":"aistheion.direction-stability.v1","unit":"T61",
        "registration_sha256":sha(args.registration),"results":results,"measurements":measurements,
        "replayed_updates":400,"raw_proposals":2,"new_training_endpoints":0,
        "audit_prediction_arrays_decoded":0,"legacy_cases_scored":0,
        "arrays_sha256":sha(args.output/"arrays.npz"),"elapsed_seconds":time.time()-start})
    print(json.dumps({"phase":"complete","arrays":len(artifacts),"measurements":len(measurements),"seconds":time.time()-start}),flush=True)
if __name__=="__main__":main()
