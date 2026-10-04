"""Qualification of one common direction across twelve fixed block objectives."""
from pathlib import Path
from copy import deepcopy
import argparse,io,json,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from qualify_common_descent import (
 read,sha,save,assemble,subset,equal,setup,make_trainer,module_hash,frozen_hash,
 parameter_vector,set_parameter_vector,propose,restore_probe_state,
 full_metrics,objective_gradients,cal_checks,common_direction,common_trial)
from aistheion.diagnostics.direction_stability import fixed_folds,select_groups
from aistheion.training.block_common_descent import block_direction,block_trial,block_acceptance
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
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(6214)
    prior=read(ROOT/reg["T57_registration"]);prior["_hash"]=sha(ROOT/reg["T57_registration"])
    beta=read(ROOT/reg["T57_qualification"])["mean_weight"]
    parent,head=setup(prior);ph,hh=module_hash(parent),module_hash(head)
    data,_=assemble(prior,parent,head,audit=False)
    banks={role:{dom:subset(d,role) for dom,d in data.items()} for role in ("fit","calibration")}
    for bank in banks.values():
        d=bank["native"]
        with torch.no_grad():d["anchor_prediction"]=head(torch.tensor(d["anchor_latent"],dtype=torch.float32)).numpy()
    if fixed_folds(banks["fit"]["native"]["group"])!=c["folds"]:raise ValueError("partition changed")
    for i,keys in enumerate(c["folds"]):
        banks[f"block{i}"]={"source":banks["fit"]["source"],"native":select_groups(banks["fit"]["native"],keys)}
    fitroles=["fit"]+[f"block{i}" for i in range(4)]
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
        baselines={role:measure(role,arm+"_origin") for role in banks}
        blockg=[];blockvalues=[]
        for i in range(4):
            role=f"block{i}";g,val=objective_gradients(trainer.model,head,banks[role]["native"])
            np.testing.assert_allclose(val,[baselines[role][0]["native"][k]/FACTOR for k in TERMS],rtol=2e-5,atol=1e-8)
            blockg.append(g);blockvalues.append(val)
        twelve=np.concatenate(blockg);unit,cert=block_direction(twelve,c["margin"])
        fullg,_=objective_gradients(trainer.model,head,banks["fit"]["native"])
        np.testing.assert_allclose(np.mean(blockg,axis=0),fullg,rtol=2e-5,atol=1e-9)
        fullunit,fullcert=common_direction(fullg,c["margin"])
        artifacts[arm+"_block_objective_values"]=np.array(blockvalues)
        artifacts[arm+"_block_direction_slopes"]=twelve@unit
        artifacts[arm+"_reference_direction_slopes"]=twelve@fullunit
        rows={}
        for name,direction,certificate in (("reference",fullunit,fullcert),("block",unit,cert)):
            restore_probe_state(trainer,before);ids=[]
            def fit_measure():
                if name=="reference":
                    value,key=measure("fit",arm+"_reference_trial");ids.append({"fit":key});return value
                measured={role:measure(role,arm+"_block_trial") for role in fitroles}
                ids.append({role:key for role,(_,key) in measured.items()})
                return {role:value for role,(value,_) in measured.items()}
            if certificate["feasible"]:
                fn=common_trial if name=="reference" else block_trial
                trial=fn(trainer,before,proposal,torch.tensor(radius*direction),radius,c["scales"],fit_measure)
            else:
                base=baselines["fit"][0] if name=="reference" else {role:baselines[role][0] for role in fitroles}
                trial={"accepted":False,"alpha":None,"trace":[],"before":base,"reason":"linear_margin"}
            final=trainer.state_dict();outcomes={};roundtrip=None
            if trial["accepted"]:
                for k in ("optimizer","step","generators","torch_rng","contract"):
                    if not equal(final[k],proposal[k]):raise ValueError("accepted optimizer semantics mismatch")
                stream=io.BytesIO();torch.save(final,stream);stream.seek(0)
                restore_probe_state(trainer,torch.load(stream,weights_only=False,map_location="cpu"))
                if not equal(trainer.state_dict(),final):raise ValueError("accepted RAM roundtrip failed")
                roundtrip=True
                for role in banks:
                    value,key=measure(role,arm+"_"+name+"_accepted")
                    outcomes[role]={"measurement":key,"checks":cal_checks(baselines[role][0],value)}
            elif not equal(final,before):raise ValueError("rejected state changed")
            rows[name]={"certificate":certificate,"trial":trial,"fit_measurements":ids,
                        "outcomes":outcomes,"accepted_ram_roundtrip":roundtrip,"state_checked":True}
            if name=="reference":
                if trial!=reference["fit_trial"]:raise ValueError("full T60 reference trial mismatch")
                if measurements[outcomes["calibration"]["measurement"]]["metrics"]!=reference["calibration"]:
                    raise ValueError("T60 calibration mismatch")
            restore_probe_state(trainer,before)
            if not equal(trainer.state_dict(),before) or not equal(before,guard):raise ValueError("transaction restore failed")
            print(json.dumps({"phase":"trial","arm":arm,"name":name,"margin":certificate.get("margin_lower",certificate.get("optimal_unit_margin")),"accepted":trial["accepted"],"alpha":trial["alpha"]}),flush=True)
        # Direction and all finite-step choices are frozen before this diagnostic.
        fd=[]
        if cert["unit_norm"]>0:
            fdmeasure={}
            for sign in (1,-1):
                set_parameter_vector(trainer.model,origin+sign*c["finite_difference"]["epsilon"]*torch.tensor(unit,dtype=origin.dtype))
                for i in range(4):fdmeasure[(sign,i)]=measure(f"block{i}",arm+f"_fd_{sign}_{i}")
            set_parameter_vector(trainer.model,origin)
            for i in range(4):
                analytic=blockg[i]@unit
                actual=(np.array([fdmeasure[(1,i)][0]["native"][k] for k in TERMS])-
                        np.array([fdmeasure[(-1,i)][0]["native"][k] for k in TERMS]))/(2*c["finite_difference"]["epsilon"]*FACTOR)
                tol=c["finite_difference"]["absolute_tolerance"]+c["finite_difference"]["relative_tolerance"]*np.abs(analytic)
                if np.any(abs(actual-analytic)>tol):raise ValueError("block directional finite difference failed")
                fd.append({"block":i,"plus":fdmeasure[(1,i)][1],"minus":fdmeasure[(-1,i)][1],
                           "analytic":analytic.tolist(),"finite_difference":actual.tolist(),"passed":True})
        restore_probe_state(trainer,original)
        if not equal(trainer.state_dict(),original) or frozen_hash(trainer.model)!=frozen:raise ValueError("endpoint restore failed")
        treatment=rows["block"]
        passed=treatment["trial"]["accepted"] and all(treatment["outcomes"]["calibration"]["checks"].values())
        results[arm]={"replay_sha256":module_hash(trainer.model),"exact_replay":True,"radius":radius,
                     "raw_proposal_indices":rawtrace["indices"],"baselines":{k:key for k,(_,key) in baselines.items()},
                     "trials":rows,"cosine_to_full":float(unit@fullunit),"finite_difference":fd,
                     "state_restored":True,"route_passed":bool(passed)}
    if module_hash(parent)!=ph or module_hash(head)!=hh:raise ValueError("frozen parent/head changed")
    np.savez_compressed(args.output/"arrays.npz",**artifacts)
    result={"schema":"aistheion.block-common-descent.v1","unit":"T62","registration_sha256":sha(args.registration),
        "results":results,"measurements":measurements,"replayed_updates":400,"raw_proposals":2,
        "new_training_endpoints":0,"audit_prediction_arrays_decoded":0,"legacy_cases_scored":0,
        "route_passed":all(x["route_passed"] for x in results.values()),
        "arrays_sha256":sha(args.output/"arrays.npz"),"elapsed_seconds":time.time()-start}
    save(args.output/"result.json",result)
    print(json.dumps({"phase":"complete","arrays":len(artifacts),"measurements":len(measurements),"route_passed":result["route_passed"],"seconds":result["elapsed_seconds"]}),flush=True)
if __name__=="__main__":main()
