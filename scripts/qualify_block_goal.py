"""Registered train-only block-goal readout qualification; no model fine-tuning.

The main scratch model is frozen. Numeric native state is used only to verify
replay and score outcomes. Readout fitting uses image targets from train episodes.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"scripts"))
from diagnose_control_costs import read,save,sha,load_model,encode_frames
from evaluate_contact_dynamics import replay_anchor,observe_prefix
from aistheion.control.latent_mpc import imagine_latent
from aistheion.control.cost_diagnostics import target_coordinates,command_to_absolute_target,rank_correlation
from aistheion.control.block_goal import qualified_target,frame_indices,GoalReadout,block_goal_cost,rms
from aistheion.environments.pusht import make_pusht,array_hash


def model_hash(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def score(cost,physical):
    c=np.asarray(cost)[:41];p=np.asarray(physical)[:41];i=int(c.argmin())
    return {"correlation":rank_correlation(c,p),"chosen_index":i,"regret":float(p[i]-p.min()),"distance":float(p[i])}


def train_readout(z,y,roles,reg):
    x=torch.tensor(z,dtype=torch.float32);target=torch.tensor(y,dtype=torch.float32)
    fit=np.flatnonzero(np.array(roles)=="fit");cal=np.flatnonzero(np.array(roles)=="calibration");audit=np.flatnonzero(np.array(roles)=="audit")
    if min(len(fit),len(cal),len(audit))<100:raise ValueError("insufficient qualified labels per registered partition")
    mean=x[fit].mean(0);scale=x[fit].std(0).clamp_min(1e-4)
    normalized=(x-mean)/scale
    design=torch.cat((normalized[fit].double(),torch.ones(len(fit),1,dtype=torch.float64)),1)
    targets=(target[fit].double()/256-1)
    candidates=[];best=None;best_score=float("inf");selection=[]
    for strength in reg["readout"]["ridge"]:
        penalty=torch.eye(design.shape[1],dtype=torch.float64)*strength*len(fit);penalty[-1,-1]=0
        solution=torch.linalg.solve(design.T@design+penalty,design.T@targets)
        net=GoalReadout(mean,scale,"linear")
        with torch.no_grad():
            net.network.weight.copy_(solution[:-1].T);net.network.bias.copy_(solution[-1])
        candidates.append(("ridge_"+str(strength),net))
    torch.manual_seed(reg["seed"]);net=GoalReadout(mean,scale,"mlp")
    optimizer=torch.optim.AdamW(net.network.parameters(),lr=.001,weight_decay=.0001)
    rng=torch.Generator().manual_seed(reg["seed"])
    for step in range(1,1001):
        index=torch.tensor(fit)[torch.randint(len(fit),(128,),generator=rng)]
        optimizer.zero_grad(set_to_none=True)
        loss=((net(x[index])-target[index])/256).square().mean()
        if not torch.isfinite(loss):raise FloatingPointError("nonfinite readout loss")
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in net.parameters()):raise FloatingPointError("invalid readout gradient")
        optimizer.step()
        if step%200==0:
            copy=GoalReadout(mean,scale,"mlp");copy.load_state_dict(net.state_dict())
            candidates.append(("mlp_"+str(step),copy))
    for name,net in candidates:
        net.eval().requires_grad_(False)
        with torch.no_grad():error=rms(net(x[cal]).numpy(),y[cal])
        selection.append({"candidate":name,"calibration_rms":error})
        if error<best_score:best_score=error;best=(name,net)
    name,net=best
    with torch.no_grad():pred=net(x).numpy()
    avg=y[fit].mean(0);metrics={}
    for role,indices in (("fit",fit),("calibration",cal),("audit",audit)):
        error=rms(pred[indices],y[indices]);base=rms(np.repeat(avg[None],len(indices),axis=0),y[indices])
        metrics[role]={"frames":len(indices),"rms":error,"mean_baseline_rms":base,"ratio":error/base}
    return net,{"selected":name,"candidates":selection,"metrics":metrics,"state_sha256":model_hash(net),
                "fit_target_mean":avg.tolist(),"parameters":sum(p.numel() for p in net.parameters()),
                "normalization_fit_only":True,"prediction":pred.tolist()}


def summarize(rows,fit_reports,source_rate):
    result={"models":{}}
    for label in ("T35","T36"):
        stats={}
        for kind in ("original_realized","original_predicted","readout_realized","readout_predicted","image_metric"):
            vals=[r["models"][label]["scores"][kind] for r in rows]
            stats[kind]={"median_correlation":float(np.median([v["correlation"] for v in vals if v["correlation"] is not None])),
                         "mean_regret":float(np.mean([v["regret"] for v in vals])),
                         "mean_selected_distance":float(np.mean([v["distance"] for v in vals]))}
        actual=np.concatenate([r["models"][label]["actual_xy"][:41] for r in rows])
        predicted=np.concatenate([r["models"][label]["predicted_xy"][:41] for r in rows])
        truth=np.concatenate([r["image_xy"][:41] for r in rows])
        persistence=np.concatenate([np.repeat(np.array(r["models"][label]["anchor_xy"])[None],41,axis=0) for r in rows])
        actual_rms=rms(actual,truth);pred_rms=rms(predicted,truth);persist_rms=rms(persistence,truth)
        fit=fit_reports[label]["metrics"]["audit"]
        label_errors=np.array([e for r in rows for e in r["native_label_errors"]])
        native_label_rms=float(np.sqrt(np.mean(label_errors**2)))
        conditions={"source_target_acceptance":source_rate>=.95,"native_label_rms":native_label_rms<=8.,
            "readout_audit_rms":fit["rms"]<=15.,"readout_audit_over_mean":fit["ratio"]<=.7,
            "native_actual_readout_rms":actual_rms<=15.,
            "realized_rank_gain":stats["readout_realized"]["median_correlation"]>=stats["original_realized"]["median_correlation"]+.05,
            "realized_regret":stats["readout_realized"]["mean_regret"]<=stats["original_realized"]["mean_regret"],
            "predicted_readout_rms":pred_rms<=20.,
            "prediction_over_persistence":pred_rms<=.8*persist_rms,
            "predicted_regret_improvement":stats["readout_predicted"]["mean_regret"]<=.9*stats["original_predicted"]["mean_regret"]}
        result["models"][label]={"scores":stats,"actual_image_readout_rms":actual_rms,"predicted_image_readout_rms":pred_rms,
            "persistence_readout_rms":persist_rms,"predicted_over_persistence":pred_rms/persist_rms,
            "native_label_rms":native_label_rms,"qualification_checks":conditions,
            "qualified_for_closed_loop":all(conditions.values())}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();reg=read(args.registration);unit=args.output.parent
    if args.output.exists() or (unit/"train_features.npz").exists() or reg["registered_unix"]>=time.time():
        raise ValueError("prior registration and unused output path required")
    for group in ("source_sha256","input_sha256"):
        for p,h in reg[group].items():
            if sha(ROOT/p)!=h:raise ValueError("registered identity mismatch: "+p)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    report={"status":"running","registration_sha256":sha(args.registration),"started_unix":time.time(),"torch":torch.__version__,
            "source_labels":[],"files_opened":[],"fit":{},"rows":[]}
    adapter=None
    try:
        manifest=read(ROOT/reg["manifest"]);train=[r for r in manifest["episodes"] if r["split"]=="train"]
        role_map={e:role for role,ids in reg["partitions"].items() for e in ids}
        if set(role_map)!={r["episode_id"] for r in train}:raise ValueError("partition does not match train episodes")
        models={label:load_model(ROOT/p)[0] for label,p in reg["snapshots"].items()}
        initial_hash={k:model_hash(m) for k,m in models.items()}
        frames=[];ys=[];roles=[];sample_ids=[]
        for record in train:
            path=(ROOT/reg["manifest"]).parent/record["path"]
            if sha(path)!=record["sha256"]:raise ValueError("train episode changed")
            with np.load(path,allow_pickle=False) as data:rgb=data["rgb"]
            report["files_opened"].append(record["path"])
            for index in frame_indices(record["length"]):
                label=qualified_target(rgb[index]);meta={"episode_id":record["episode_id"],"index":index,"role":role_map[record["episode_id"]],**label}
                report["source_labels"].append(meta)
                if label["accepted"]:
                    frames.append(rgb[index].copy());ys.append(label["centroid"]);roles.append(meta["role"]);sample_ids.append([record["episode_id"],index])
        source_rate=len(frames)/len(report["source_labels"]);report["source_target_acceptance"]=source_rate
        print(json.dumps({"phase":"targets","sampled":len(report["source_labels"]),"accepted":len(frames),"fraction":source_rate}),flush=True)
        if source_rate<.95:
            report["status"]="target_qualification_failed";return
        y=np.array(ys);features={}
        if reg.get("feature_cache"):
            cache_path=ROOT/reg["feature_cache"]
            if sha(cache_path)!=reg["feature_cache_sha256"]:raise ValueError("cache identity changed")
            with np.load(cache_path,allow_pickle=False) as cache:
                if not np.array_equal(cache["targets"],y) or not np.array_equal(cache["roles"],roles) or not np.array_equal(cache["sample_ids"],np.array(sample_ids,dtype=str)):
                    raise ValueError("cache labels or sample identities changed")
                features={label:cache[label].copy() for label in models}
        else:
            with torch.no_grad():
                for label,model in models.items():
                    features[label]=torch.cat([encode_frames(model,frames[i:i+64]) for i in range(0,len(frames),64)]).numpy()
        np.savez_compressed(unit/"train_features.npz",T35=features["T35"],T36=features["T36"],targets=y,roles=np.array(roles),sample_ids=np.array(sample_ids,dtype=str))
        report["feature_cache_sha256"]=sha(unit/"train_features.npz")
        readouts={}
        for label in models:
            readouts[label],report["fit"][label]=train_readout(features[label],y,roles,reg)
            print(json.dumps({"phase":"readout_fitted","model":label,"selected":report["fit"][label]["selected"],"metrics":report["fit"][label]["metrics"]}),flush=True)
        if reg.get("prior_readout_selection"):
            prior=read(ROOT/reg["prior_readout_selection"])["fit"]
            for label in models:
                if prior[label]!=report["fit"][label]:raise ValueError("readout recovery differs from original selection")
        save(unit/"readout_selection.json",{"registered_sha256":sha(args.registration),"frozen_before_native":time.time(),"fit":report["fit"]})
        raw=read(ROOT/reg["prior_contact_report"]);adapter=make_pusht(horizon=32,resolution=96,action_mode="reject")
        report["native_source"]=adapter.source_evidence
        for row in raw["cases"]:
            case=row["case"];candidates=row["diagnostic"]["candidates"];expected={"commands":row["anchor"]["prefix_commands"],"trace":row["anchor"]["prefix_trace"],"state":np.array(row["anchor"]["state"]),"rgb_sha256":row["anchor"]["rgb_sha256"]}
            anchor=replay_anchor(adapter,case,case["id"]+"-readout-anchor",expected)
            goal_frame=np.array(anchor["goal"].rgb);goal_label=qualified_target(goal_frame)
            if not goal_label["accepted"]:raise ValueError("native goal label failed qualification")
            native_frames=[];image_xy=[];label_errors=[];label_accept=[];native_hashes=[]
            relative=np.array([c["relative"] for c in candidates],dtype=np.float32)
            targets,requested=target_coordinates(anchor["actor"].proprio[:2],relative)
            with torch.no_grad():
                beliefs={k:observe_prefix(m,anchor["observations"],anchor["actions"])[0] for k,m in models.items()}
            for i,candidate in enumerate(candidates):
                actor=replay_anchor(adapter,case,case["id"]+"-readout-"+str(i),expected)["actor"]
                for target,step in zip(targets[i],candidate["trace"]):
                    out=adapter.step(command_to_absolute_target(target,actor.proprio[:2]));actor=out.actor
                    if not np.array_equal(out.evaluator["state"],step["state"]) or array_hash(actor.rgb)!=step["rgb_sha256"]:raise ValueError("native outcome changed")
                frame=np.array(actor.rgb,copy=True);q=qualified_target(frame)
                if q["centroid"] is None:raise ValueError("missing native image target")
                native_frames.append(frame);image_xy.append(q["centroid"]);label_accept.append(q["accepted"]);native_hashes.append(array_hash(frame))
                body=adapter.env.block
                centers=np.array([tuple(body.local_to_world(s.center_of_gravity)) for s in body.shapes])
                areas=np.array([s.area for s in body.shapes]);truth=(centers*areas[:,None]).sum(0)/areas.sum()
                label_errors.append(float(np.linalg.norm(np.array(q["centroid"])-truth)))
            distances=np.array([x["distance"] for x in candidates]);penalty=.001*np.mean(relative**2,(1,2))
            visual=np.linalg.norm(np.array(image_xy)-goal_label["centroid"],axis=1)/512+penalty
            entry={"id":case["id"],"mode":case["mode"],"physical_distances":distances.tolist(),"image_xy":image_xy,"goal_image_xy":goal_label["centroid"],"native_label_errors":label_errors,"native_label_accepted":label_accept,"native_rgb_sha256":native_hashes,"models":{}}
            with torch.no_grad():
                for label,model in models.items():
                    actual=encode_frames(model,native_frames);goal=encode_frames(model,[goal_frame])
                    predicted=imagine_latent(model,beliefs[label].expand(43,-1),requested)["latent"][:,-1]
                    head=readouts[label];actual_xy=head(actual).numpy();pred_xy=head(predicted).numpy()
                    anchor_xy=head(encode_frames(model,[anchor["actor"].rgb])).numpy()[0]
                    original_realized=(actual-goal).square().mean(-1).numpy()+penalty
                    original_predicted=(predicted-goal).square().mean(-1).numpy()+penalty
                    for key,values in (("realized_cost",original_realized),("predicted_cost",original_predicted)):
                        if np.max(abs(values-row["diagnostic"]["scores"][label][key]))>1e-5:raise ValueError("original cost reconstruction failed")
                    new_realized=block_goal_cost(head,actual,goal,torch.from_numpy(relative)).numpy()
                    new_predicted=block_goal_cost(head,predicted,goal,torch.from_numpy(relative)).numpy()
                    costs={"original_realized":original_realized,"original_predicted":original_predicted,"readout_realized":new_realized,"readout_predicted":new_predicted,"image_metric":visual}
                    entry["models"][label]={"actual_xy":actual_xy.tolist(),"predicted_xy":pred_xy.tolist(),"anchor_xy":anchor_xy.tolist(),"goal_xy":head(goal).numpy()[0].tolist(),"costs":{k:v.tolist() for k,v in costs.items()},"scores":{k:score(v,distances) for k,v in costs.items()}}
            report["rows"].append(entry)
            serialized=json.dumps(entry,allow_nan=False)
            with (unit/"native_progress.jsonl").open("a",encoding="utf-8") as f:f.write(serialized+"\n")
            print(json.dumps({"phase":"native","cases":len(report["rows"]),"elapsed":round(time.time()-report["started_unix"],1)}),flush=True)
        report["main_model_hashes"]={k:{"before":initial_hash[k],"after":model_hash(m)} for k,m in models.items()}
        if any(v["before"]!=v["after"] for v in report["main_model_hashes"].values()):raise ValueError("frozen model changed")
        report["summary"]=summarize(report["rows"],report["fit"],source_rate)
        report["native_all_labels_accepted"]=all(all(r["native_label_accepted"]) for r in report["rows"])
        # A failed target-quality check blocks promotion regardless of readout scores.
        for model in report["summary"]["models"].values():
            model["qualification_checks"]["native_all_targets_accepted"]=report["native_all_labels_accepted"]
            model["qualified_for_closed_loop"]=all(model["qualification_checks"].values())
        report["status"]="measured"
    except Exception as exc:
        report["status"]="failed";report["error"]={"type":type(exc).__name__,"message":str(exc)};raise
    finally:
        if adapter is not None:adapter.close()
        report["elapsed_seconds"]=time.time()-report["started_unix"];save(args.output,report)


if __name__=="__main__":main()
