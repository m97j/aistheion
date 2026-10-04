"""One preregistered midpoint trial plus an unchanged accepted reference."""
from pathlib import Path
from copy import deepcopy
import argparse,io,json,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from qualify_common_descent import (
 read,sha,save,assemble,subset,equal,setup,make_trainer,module_hash,frozen_hash,
 parameter_vector,propose,restore_probe_state,full_metrics,objective_gradients,cal_checks)
from aistheion.diagnostics.direction_stability import fixed_folds,select_groups
from aistheion.diagnostics.contract_resolution import constraint_slacks
from aistheion.training.block_common_descent import block_direction,block_trial
TERMS=("endpoint_mean_mse","displacement_mean_mse","centered_mse")
FACTOR=2*256**2


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration);c=reg["contract"]
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned input changed: "+p)
    t63=read(ROOT/reg["T63_result"]);v63=read(ROOT/reg["T63_verification"])
    gap=v63["secant_intervals"]["5114_mean"][0]["interval"]
    expected=[{"seed":5114,"kind":"single_new_candidate","alpha":sum(gap)/2},
              {"seed":5115,"kind":"accepted_reference","alpha":.25}]
    if c["case_plan"]!=expected or reg["seeds"]!=[5114,5115] or c["midpoint_source_interval"]!=gap:
        raise ValueError("single-candidate registration drift")
    args.output.mkdir(parents=True,exist_ok=False);start=time.time()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(6414)
    prior=read(ROOT/reg["T57_registration"]);prior["_hash"]=sha(ROOT/reg["T57_registration"])
    beta=read(ROOT/reg["T57_qualification"])["mean_weight"]
    parent,head=setup(prior);ph,hh=module_hash(parent),module_hash(head)
    data,_=assemble(prior,parent,head,audit=False)
    banks={role:{dom:subset(d,role) for dom,d in data.items()} for role in ("fit","calibration")}
    for bank in banks.values():
        d=bank["native"]
        with torch.no_grad():d["anchor_prediction"]=head(torch.tensor(d["anchor_latent"],dtype=torch.float32)).numpy()
    r62=read(ROOT/reg["T62_registration"]);folds=r62["contract"]["folds"]
    if fixed_folds(banks["fit"]["native"]["group"])!=folds:raise ValueError("partition changed")
    for i,keys in enumerate(folds):
        banks[f"block{i}"]={"source":banks["fit"]["source"],"native":select_groups(banks["fit"]["native"],keys)}
    fitroles=["fit"]+[f"block{i}" for i in range(4)]
    artifacts={};measurements={};counter=0
    for role,bank in banks.items():
        for dom,d in bank.items():artifacts[role+"_"+dom+"_group"]=d["group"]
        for k in ("centroid","anchor","anchor_prediction"):artifacts[role+"_native_"+k]=bank["native"][k]
    historical=read(ROOT/reg["T57_training"]);t62=read(ROOT/reg["T62_result"]);results={}
    for plan in c["case_plan"]:
        seed=plan["seed"];arm=f"{seed}_mean";old=t62["results"][arm]
        trainer=make_trainer(parent,head,data,prior,beta,seed)
        trace=[trainer.update() for _ in range(200)]
        if trace!=historical[arm]["trace"] or module_hash(trainer.model)!=historical[arm]["final_model_sha256"]:
            raise ValueError("historical replay mismatch")
        original=trainer.state_dict();frozen=frozen_hash(trainer.model)
        before,proposal,raw,rawtrace=propose(trainer);guard=deepcopy(before);radius=float(raw.norm())
        if rawtrace["indices"]!=old["raw_proposal_indices"] or radius!=old["radius"]:
            raise ValueError("raw proposal changed")
        def measure(role,tag):
            nonlocal counter
            value,arrays=full_metrics(trainer.model,head,banks[role]);key=f"m{counter:04d}";counter+=1
            measurements[key]={"role":role,"tag":tag,"metrics":value}
            for k,a in arrays.items():artifacts[key+"_"+k]=a
            return value,key
        baselines={role:measure(role,arm+"_origin") for role in fitroles}
        for role,(m,_) in baselines.items():
            if m!=t62["measurements"][old["baselines"][role]]["metrics"]:raise ValueError("T62 baseline changed")
        gradients=[];values=[]
        for i in range(4):
            g,val=objective_gradients(trainer.model,head,banks[f"block{i}"]["native"])
            np.testing.assert_allclose(val,[baselines[f"block{i}"][0]["native"][k]/FACTOR for k in TERMS],rtol=2e-5,atol=1e-8)
            gradients.append(g);values.append(val)
        unit,certificate=block_direction(np.concatenate(gradients),r62["contract"]["margin"])
        if certificate!=old["trials"]["block"]["certificate"]:raise ValueError("T62 direction certificate changed")
        if not certificate["feasible"]:raise ValueError("registered direction unexpectedly infeasible")
        artifacts[arm+"_block_objective_values"]=np.array(values)
        artifacts[arm+"_block_direction_slopes"]=np.concatenate(gradients)@unit
        ids=[]
        def fit_measure():
            measured={role:measure(role,arm+"_single_trial") for role in fitroles}
            ids.append({role:key for role,(_,key) in measured.items()})
            return {role:value for role,(value,_) in measured.items()}
        trial=block_trial(trainer,before,proposal,torch.tensor(radius*unit),radius,[plan["alpha"]],fit_measure)
        if len(trial["trace"])!=1:raise ValueError("exactly one finite step required")
        step=trial["trace"][0]
        slacks={role:constraint_slacks(trial["before"][role],m,step["norm"],radius) for role,m in step["metrics"].items()}
        for role,s in slacks.items():
            if {k:v>=0 for k,v in s.items()}!=step["checks"][role]:raise ValueError("constraint/slack mismatch")
        predicted={}
        if seed==5114:
            recorded={x["alpha"]:x["slacks"] for x in t63["search"][arm]["recorded_scales"]}
            lo,hi=.0625,.125;fraction=(plan["alpha"]-lo)/(hi-lo)
            for role,s in slacks.items():
                predicted[role]={}
                for key,value in s.items():
                    name=role+"/"+key
                    guess=recorded[lo][name]+fraction*(recorded[hi][name]-recorded[lo][name])
                    predicted[role][key]={"predicted_slack":guess,"actual_slack":value,"difference":value-guess}
        final=trainer.state_dict();roundtrip=None;calibration=None
        if trial["accepted"]:
            for k in ("optimizer","step","generators","torch_rng","contract"):
                if not equal(final[k],proposal[k]):raise ValueError("accepted optimizer semantics mismatch")
            stream=io.BytesIO();torch.save(final,stream);stream.seek(0)
            restore_probe_state(trainer,torch.load(stream,weights_only=False,map_location="cpu"))
            if not equal(trainer.state_dict(),final):raise ValueError("accepted RAM roundtrip failed")
            roundtrip=True
            # No calibration prediction is made before fit-only acceptance.
            restore_probe_state(trainer,before);cb,cbkey=measure("calibration",arm+"_calibration_origin")
            if cb!=t62["measurements"][old["baselines"]["calibration"]]["metrics"]:raise ValueError("calibration origin mismatch")
            restore_probe_state(trainer,final);ca,cakey=measure("calibration",arm+"_accepted")
            calibration={"before":cbkey,"after":cakey,"checks":cal_checks(cb,ca)}
        elif not equal(final,before):raise ValueError("rejected state changed")
        if seed==5115:
            expected=old["trials"]["block"]
            if not trial["accepted"] or step!=expected["trial"]["trace"][-1]:raise ValueError("accepted T62 reference changed")
            if measurements[calibration["after"]]["metrics"]!=t62["measurements"][expected["outcomes"]["calibration"]["measurement"]]["metrics"]:
                raise ValueError("reference calibration changed")
        restore_probe_state(trainer,original)
        if not equal(trainer.state_dict(),original) or not equal(before,guard) or frozen_hash(trainer.model)!=frozen:
            raise ValueError("endpoint restore failed")
        passed=trial["accepted"] and all(calibration["checks"].values())
        results[arm]={"kind":plan["kind"],"alpha":plan["alpha"],"replay_sha256":module_hash(trainer.model),
            "exact_replay":True,"radius":radius,"raw_proposal_indices":rawtrace["indices"],
            "baselines":{role:key for role,(_,key) in baselines.items()},"certificate":certificate,
            "trial":trial,"fit_measurements":ids,"signed_slacks":slacks,"secant_comparison":predicted,
            "calibration":calibration,"accepted_ram_roundtrip":roundtrip,"state_restored":True,"route_passed":bool(passed)}
        print(json.dumps({"phase":"single_trial","arm":arm,"alpha":plan["alpha"],"accepted":trial["accepted"],"calibration":None if calibration is None else all(calibration["checks"].values())}),flush=True)
    if module_hash(parent)!=ph or module_hash(head)!=hh:raise ValueError("frozen parent/head changed")
    np.savez_compressed(args.output/"arrays.npz",**artifacts)
    result={"schema":"aistheion.single-candidate.v1","unit":"T64","registration_sha256":sha(args.registration),
       "results":results,"measurements":measurements,"replayed_updates":400,"raw_proposals":2,"new_scale_candidates":1,
       "finite_steps":2,"new_training_endpoints":0,"audit_prediction_arrays_decoded":0,"legacy_cases_scored":0,
       "route_passed":all(x["route_passed"] for x in results.values()),"arrays_sha256":sha(args.output/"arrays.npz"),
       "elapsed_seconds":time.time()-start}
    save(args.output/"result.json",result)
    print(json.dumps({"phase":"complete","arrays":len(artifacts),"measurements":len(measurements),"route_passed":result["route_passed"],"seconds":result["elapsed_seconds"]}),flush=True)
if __name__=="__main__":main()
