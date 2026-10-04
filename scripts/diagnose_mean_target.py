"""Registered mean-target and actual-optimizer diagnostics; no new treatment selection."""
from pathlib import Path
from copy import deepcopy
import argparse,json,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from run_anchored_dynamics_pair import read,sha,save,assemble,subset,predict,equal
from run_displacement_dynamics_pair import setup
from run_mean_control_pair import make_trainer
from aistheion.training.block_dynamics import module_hash
from aistheion.training.cached_h4 import core_outputs,frozen_hash
from aistheion.training.diverse_h4 import corrected_slot_loss
from aistheion.training.mean_control_h4 import slot_mean_loss
from aistheion.diagnostics.mean_target import mean_decomposition,adamw_reference,restore_probe_state
from aistheion.diagnostics.candidate_response import cost_summary


def terms(trainer,batch,offset):
    z,prop=core_outputs(trainer.model,batch["belief"],batch["actions"])
    n=batch["source_count"];base=z.new_zeros(())
    for sl in (slice(0,n),slice(n,None)):
        base=base+.5*((z[sl]-batch["latent"][sl]).square().mean()+(prop[sl]-batch["proprio"][sl]).square().mean())
    xy=trainer.head(z[n:]);labels=batch["centroid"][n:]
    args=(batch["native_group"],batch["native_population"],batch["native_valid"])
    return (base,corrected_slot_loss(xy,labels,*args),slot_mean_loss(xy,labels,*args),
            slot_mean_loss(xy,labels+offset.detach(),*args))


def vector(params):return torch.cat([p.detach().flatten() for p in params])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();reg=read(args.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned input changed: "+p)
    args.output.mkdir(parents=True,exist_ok=False);started=time.time()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(5814)
    prior=read(ROOT/reg["T57_registration"]);prior["_hash"]=sha(ROOT/reg["T57_registration"])
    q=read(ROOT/reg["T57_qualification"]);beta=q["mean_weight"]
    parent,head=setup(prior);ph,hh=module_hash(parent),module_hash(head)
    data,_=assemble(prior,parent,head,audit=False)
    native={role:subset(data["native"],role) for role in ("fit","calibration")}
    artifacts={};opened=[];decomp={};probes={};replay={};legacy={}
    def project(z):
        with torch.no_grad():return head(torch.as_tensor(z,dtype=torch.float32)).numpy()
    for role,d in native.items():
        if set(d["role"])!={role}:raise ValueError("role mismatch")
        for k in ("group","centroid","anchor","anchor_latent"):artifacts[role+"_"+k]=d[k]
        artifacts[role+"_anchor_prediction"]=project(d["anchor_latent"])
    def evaluate(model,arm,store=True):
        result={}
        for role,d in native.items():
            p,_,a=predict(model,head,d,"actual")
            result[role]=mean_decomposition(p,d["centroid"],a,d["anchor"],d["group"])
            if store:artifacts[arm+"_"+role+"_prediction"]=p
        return result
    decomp["parent"]=evaluate(parent,"parent")
    trace=read(ROOT/reg["T57_training"])
    with np.load(ROOT/reg["T57_predictions"],allow_pickle=False) as cache:
        def take(k):
            if "_audit" in k:raise ValueError("audit array access forbidden")
            opened.append(k);return cache[k].copy()
        # Base references require no replay, and only calibration arrays are decoded.
        for seed in reg["seeds"]:
            arm=f"{seed}_base";d=native["calibration"];p=take(arm+"_native_calibration_actual_endpoint")
            decomp[arm]={"calibration":mean_decomposition(p,d["centroid"],artifacts["calibration_anchor_prediction"],d["anchor"],d["group"])}
            artifacts[arm+"_calibration_prediction"]=p
        for seed in reg["seeds"]:
            for label,weight in (("centered",0.),("mean",beta)):
                arm=f"{seed}_{label}";trainer=make_trainer(parent,head,data,prior,weight,seed)
                frozen=frozen_hash(trainer.model)
                history=[trainer.update() for _ in range(200)]
                if history!=trace[arm]["trace"] or module_hash(trainer.model)!=trace[arm]["final_model_sha256"]:
                    raise ValueError("historical endpoint replay failed")
                decomp[arm]=evaluate(trainer.model,arm)
                np.testing.assert_array_equal(artifacts[arm+"_calibration_prediction"],take(arm+"_native_calibration_actual_endpoint"))
                replay[arm]={"final_model_sha256":module_hash(trainer.model),"exact_trace":True,"updates":200}
                batches=[trainer.batch() for _ in range(reg["probe_batches"])]
                snapshot=trainer.state_dict();snapshot_guard=deepcopy(snapshot);params=[p for p in trainer.model.parameters() if p.requires_grad]
                probes[arm]=[]
                for batch_id,(batch,indices) in enumerate(batches):
                    offset=torch.tensor(artifacts["fit_anchor_prediction"][indices[1]]-native["fit"]["anchor"][indices[1]],dtype=torch.float32)
                    for variant in ("historical","absolute","displacement","momentum_only"):
                        restore_probe_state(trainer,snapshot);trainer.optimizer.zero_grad(set_to_none=True)
                        losses=terms(trainer,batch,offset);before=[float(x.detach()) for x in losses]
                        grads=[torch.cat([g.detach().flatten() for g in torch.autograd.grad(loss,params,retain_graph=True)]) for loss in losses]
                        if variant=="momentum_only":
                            for p in params:p.grad=torch.zeros_like(p)
                        else:
                            total=losses[0]+100*losses[1]
                            if variant=="historical":
                                if weight:total=total+weight*losses[2]
                            else:total=total+beta*losses[2 if variant=="absolute" else 3]
                            total.backward()
                        norm=float(torch.nn.utils.clip_grad_norm_(params,1.))
                        old=vector(params)
                        expected=[adamw_reference(p,p.grad,trainer.optimizer.state[p],trainer.optimizer.param_groups[0]) for p in params]
                        trainer.optimizer.step()
                        if not equal(snapshot,snapshot_guard):raise ValueError("reference optimizer state mutated")
                        gap=max(float((p.detach().double()-e).abs().max()) for p,e in zip(params,expected))
                        if gap>1e-6:raise ValueError("independent AdamW update mismatch")
                        update=vector(params)-old
                        with torch.no_grad():after=[float(x) for x in terms(trainer,batch,offset)]
                        eval_after=evaluate(trainer.model,arm,store=False)
                        entry={"batch":batch_id,"variant":variant,"indices":indices,"before_terms":before,"after_terms":after,
                          "term_names":["base","centered","absolute_mean","displacement_mean"],
                          "gradient_norm_before_clip":norm,"update_norm":float(update.norm()),"adamw_reference_gap":gap,
                          "gradient_dot_update":[float(g@update) for g in grads],
                          "mean_gradient_cosine":float(torch.nn.functional.cosine_similarity(grads[2],grads[3],dim=0)),
                          "after_full_banks":{role:value["summary"] for role,value in eval_after.items()}}
                        probes[arm].append(entry)
                        # Raw post-probe positions allow an independent full-bank metric calculation.
                        for role,d in native.items():
                            p,_,_=predict(trainer.model,head,d,"actual")
                            artifacts[f"{arm}_probe{batch_id}_{variant}_{role}"]=p
                    print(json.dumps({"phase":"probe","arm":arm,"batch":batch_id}),flush=True)
                restore_probe_state(trainer,snapshot)
                if not equal(trainer.state_dict(),snapshot) or frozen_hash(trainer.model)!=frozen:
                    raise ValueError("diagnostic probe did not restore state")
                if module_hash(trainer.model)!=trace[arm]["final_model_sha256"]:raise ValueError("endpoint mutated")
        # Reused legacy evaluation is descriptive only, never used to pick beta or a policy.
        lc=read(ROOT/prior["legacy_cases"])["cases"];receipt=read(ROOT/prior["legacy_receipt"])["evidence"]["cases"]
        with np.load(ROOT/prior["legacy_cache"],allow_pickle=False) as old, np.load(ROOT/reg["legacy_image_features"],allow_pickle=False) as images:
            for arm in ("parent","5114_base","5115_base","5114_centered","5115_centered","5114_mean","5115_mean"):
                legacy[arm]=[]
                for i,c in enumerate(lc):
                    if not receipt[i]["primary"]:continue
                    if receipt[i]["id"]!=c["id"]:raise ValueError("legacy identity changed")
                    k=f"case{i:02d}_";p=take(arm+f"_legacy_{i:02d}_endpoint");stored=take(arm+f"_legacy_{i:02d}_cost")
                    goal=project(old[k+"goal"])[0];target=old[k+"image_xy"][:41];relative=old[k+"relative"][:41]
                    physical=np.array(c["physical_distances"][:41]);penalty=.001*np.mean(relative**2,axis=(1,2))
                    actual=project(old[k+"actual"][:41]);image_goal=images[k+"goal"]
                    variants={"original":(p,goal,penalty),"zero_penalty_diagnostic":(p,goal,np.zeros_like(penalty)),
                      "oracle_mean":(p-p.mean(0)+target.mean(0),goal,penalty),
                      "oracle_residual":(p.mean(0)+target-target.mean(0),goal,penalty),
                      "observed_future_readout":(actual,goal,penalty),"oracle_goal":(p,image_goal,penalty)}
                    outcomes={}
                    for label,(xy,gg,pp) in variants.items():
                        cost=np.linalg.norm(xy-gg,axis=1)/512+pp
                        if label=="original":
                            np.testing.assert_allclose(cost,stored,atol=1e-7,rtol=1e-6);cost=stored
                        outcomes[label]=cost_summary(cost,physical)
                        artifacts[f"{arm}_legacy{i}_{label}_cost"]=cost
                    artifacts[f"legacy{i}_physical"]=physical;artifacts[f"legacy{i}_target"]=target
                    artifacts[f"legacy{i}_goal"]=goal;artifacts[f"legacy{i}_image_goal"]=image_goal
                    artifacts[f"legacy{i}_relative"]=relative;artifacts[f"legacy{i}_actual"]=actual
                    artifacts[f"{arm}_legacy{i}_prediction"]=p
                    legacy[arm].append({"index":i,"id":c["id"],"outcomes":outcomes})
    if module_hash(parent)!=ph or module_hash(head)!=hh:raise ValueError("parent/head changed")
    np.savez_compressed(args.output/"arrays.npz",**artifacts)
    result={"schema":"aistheion.target-optimizer.v1","unit":"T58","status":"measured diagnostic",
       "registration_sha256":sha(args.registration),"decomposition":decomp,"probes":probes,"legacy":legacy,
       "replay":replay,"mean_weight":beta,"accessed_prediction_keys":opened,"audit_arrays_scored":0,
       "replayed_updates":800,"diagnostic_adamw_steps":64,"new_treatment_endpoints":0,
       "parent_head_unchanged":True,"arrays_sha256":sha(args.output/"arrays.npz"),"elapsed_seconds":time.time()-started,
       "scope":"fit/calibration diagnosis and separately disclosed reused legacy evaluation; all adoption failures retained"}
    save(args.output/"result.json",result)
    print(json.dumps({"phase":"complete","seconds":result["elapsed_seconds"],"arrays":len(artifacts)}),flush=True)
if __name__=="__main__":main()

