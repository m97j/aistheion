"""Registered evaluator-only goal-factorial diagnosis on immutable native outcomes."""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"scripts"))
from diagnose_control_costs import read,save,sha,load_model,encode_frames,restore
from evaluate_contact_dynamics import replay_anchor
from aistheion.control.cost_diagnostics import target_coordinates,command_to_absolute_target
from aistheion.environments.pusht import make_pusht,array_hash
from aistheion.control.cost_diagnostics import rank_correlation
from aistheion.diagnostics.goal_cost import StaticStateRenderer,factorial_states,factor_costs
from aistheion.diagnostics.visual_contact import visual_statistics,interval_proxies


def score(cost,physical,indices):
    if len(indices)<2:return None
    c=np.asarray(cost)[indices];p=np.asarray(physical)[indices]
    return {"n":len(indices),"physical_spearman":rank_correlation(c,p),
            "chosen_index":int(indices[int(c.argmin())]),
            "regret":float(p[int(c.argmin())]-p.min()),
            "selected_distance":float(p[int(c.argmin())])}


def aggregate(rows):
    summary={}
    for mode in ("all","near_reset","approach_prefix"):
        group=[r for r in rows if mode=="all" or r["mode"]==mode]
        models={}
        for label in ("T35","T36"):
            models[label]={}
            for variant in ("original_goal","render_only","agent_matched_goal","agent_fixed_scene"):
                items=[r["models"][label]["scores"][variant]["all"] for r in group]
                values=[v["physical_spearman"] for v in items if v and v["physical_spearman"] is not None]
                models[label][variant]={"cases":len(items),
                    "median_physical_spearman":float(np.median(values)) if values else None,
                    "mean_regret":float(np.mean([v["regret"] for v in items if v])),
                    "mean_selected_distance":float(np.mean([v["selected_distance"] for v in items if v]))}
        summary[mode]={"cases":len(group),"models":models,
            "render_overlap_candidates":sum(sum(r["overlap"]) for r in group)}
    confusion={}
    for threshold in ("20","25","35"):
        counts={target:{"tp":0,"fp":0,"tn":0,"fn":0} for target in ("contact","contact_and_body_translation5")}
        for row in rows:
            for item in row["native_proxies"]:
                proxy=item["thresholds"][threshold]
                for target,prediction in (("contact",proxy["near"]),
                    ("contact_and_body_translation5",proxy["near_and_motion"])):
                    truth=item[target]
                    key="tp" if prediction and truth else "fp" if prediction else "fn" if truth else "tn"
                    counts[target][key]+=1
        confusion[threshold]=counts
    return {"goal_cost":summary,"native_proxy_confusion":confusion}


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--progress",type=Path,required=True)
    args=parser.parse_args();reg=read(args.registration)
    if args.output.exists() or args.progress.exists() or reg["registered_unix"]>=time.time():
        raise ValueError("prior registration and new outputs required")
    if reg["schema"]!="aistheion.goal-contact-audit.v1":raise ValueError("unsupported registration")
    for group in ("source_sha256","goal_input_sha256"):
        for p,h in reg[group].items():
            if sha(ROOT/p)!=h:raise ValueError("pinned identity changed: "+p)
    torch.set_num_threads(reg["threads"]);torch.manual_seed(4217)
    raw=read(ROOT/reg["prior_contact_report"])
    models={label:load_model(ROOT/path)[0] for label,path in reg["snapshots"].items()}
    adapter=make_pusht(horizon=32,resolution=96,action_mode="reject")
    renderer=StaticStateRenderer(adapter)
    physical_adapter=make_pusht(horizon=32,resolution=96,action_mode="reject")
    report={"status":"running","registration_sha256":sha(args.registration),"started_unix":time.time(),
            "torch":torch.__version__,"native_source":adapter.source_evidence,"rows":[]}
    try:
        for row in raw["cases"]:
            case=row["case"];pair=case["pair"];goal_state=np.array(pair["goal_state"])
            _,goal,_,_=restore(adapter,pair,case["id"]+"-static")
            goal_image,_=renderer.render(goal_state)
            if array_hash(goal_image)!=array_hash(goal.rgb):raise ValueError("static goal differs from original goal render")
            anchor_image,_=renderer.render(row["anchor"]["state"])
            if array_hash(anchor_image)!=row["anchor"]["rgb_sha256"]:raise ValueError("static anchor differs from recorded image")
            anchor_features=visual_statistics(anchor_image,np.array(row["anchor"]["state"])[:2])
            actual_frames=[];static_frames=[];matched_frames=[];fixed_frames=[];overlap=[];native=[];state_hashes=[];fidelity=[]
            candidates=row["diagnostic"]["candidates"]
            expected={"commands":row["anchor"]["prefix_commands"],"trace":row["anchor"]["prefix_trace"],
                      "state":np.array(row["anchor"]["state"]),"rgb_sha256":row["anchor"]["rgb_sha256"]}
            for candidate_index,candidate in enumerate(candidates):
                current=replay_anchor(physical_adapter,case,f"{case['id']}-T40-{candidate_index}",expected)
                actor=current["actor"];features=[visual_statistics(actor.rgb,actor.proprio[:2])]
                targets,_=target_coordinates(actor.proprio[:2],np.array(candidate["relative"]))
                for target,step in zip(targets,candidate["trace"]):
                    out=physical_adapter.step(command_to_absolute_target(target,actor.proprio[:2]));actor=out.actor
                    frame=np.array(actor.rgb,copy=True)
                    if array_hash(frame)!=step["rgb_sha256"] or not np.array_equal(out.evaluator["state"],step["state"]):
                        raise ValueError("native replay differs from original candidate outcome")
                    features.append(visual_statistics(frame,np.array(step["state"])[:2]))
                static,_=renderer.render(candidate["state"]);static_frames.append(static)
                difference=static.astype(np.float64)-frame.astype(np.float64)
                fidelity.append({"changed_pixels":int(np.any(difference!=0,axis=0).sum()),
                                 "rgb_rmse":float(np.sqrt(np.mean(difference**2))),
                                 "native_rgb_sha256":array_hash(frame),"static_rgb_sha256":array_hash(static)})
                actual_frames.append(frame.copy())
                matched,fixed=factorial_states(candidate["state"],goal_state)
                g,gmeta=renderer.render(matched);x,xmeta=renderer.render(fixed)
                matched_frames.append(g);fixed_frames.append(x)
                overlap.append(gmeta["penetration_gt1"] or xmeta["penetration_gt1"])
                native.append({"contact":candidate["contacts"]>0,
                  "contact_and_body_translation5":candidate["contacts"]>0 and candidate["block_displacement"]>=5,
                  "thresholds":{t:interval_proxies([f[t] for f in features])[0] for t in ("20","25","35")}})
                state_hashes.append({"matched_goal_rgb":array_hash(g),"fixed_agent_rgb":array_hash(x),
                    "matched_goal_geometry":gmeta,"fixed_agent_geometry":xmeta})
            n=len(candidates);common=list(range(41));clear=[i for i in common if not overlap[i]]
            physical=[c["distance"] for c in candidates]
            penalty=.001*np.array([np.mean(np.array(c["relative"],dtype=np.float32)**2) for c in candidates])
            entry={"id":case["id"],"mode":case["mode"],"physical_distances":physical,
                "overlap":overlap,"clear_common_indices":clear,"render_hashes":state_hashes,
                "native_proxies":native,"render_fidelity":fidelity,"models":{}}
            for label,model in models.items():
                # Encode each group at the original batch shape to minimize numerical differences.
                a=encode_frames(model,np.stack(actual_frames));x=encode_frames(model,np.stack(fixed_frames))
                g=encode_frames(model,np.stack(matched_frames));g0=encode_frames(model,[goal_image])
                values=factor_costs(a,x,g,g0)
                static_z=encode_frames(model,np.stack(static_frames))
                values["render_only"]=(static_z-g0).square().mean(-1)
                values["render_feature_discrepancy"]=(static_z-a).square().mean(-1)
                costs={k:v.numpy().tolist() for k,v in values.items()}
                errors=np.array(costs["original_goal"])+penalty-np.array(row["diagnostic"]["scores"][label]["realized_cost"])
                if np.max(abs(errors))>1e-5:raise ValueError("original goal-cost reconstruction failed")
                scores={}
                for variant in ("original_goal","render_only","agent_matched_goal","agent_fixed_scene"):
                    total=np.array(costs[variant])+penalty
                    scores[variant]={"all":score(total,physical,common),
                                     "nonoverlap":score(total,physical,clear)}
                entry["models"][label]={"goal_costs_without_action_penalty":costs,
                   "action_penalty":penalty.tolist(),"scores":scores,
                   "original_cost_max_error":float(np.max(abs(errors)))}
            report["rows"].append(entry)
            with args.progress.open("a",encoding="utf-8") as f:json.dump(entry,f,allow_nan=False);f.write("\n")
            print(json.dumps({"case":case["id"],"completed":len(report["rows"]),
                              "elapsed_seconds":round(time.time()-report["started_unix"],1)}),flush=True)
        report["summary"]=aggregate(report["rows"]);report["status"]="measured"
    except Exception as exc:
        report["status"]="failed";report["error"]={"type":type(exc).__name__,"message":str(exc)};raise
    finally:
        adapter.close();physical_adapter.close();report["elapsed_seconds"]=time.time()-report["started_unix"]
        save(args.output,report)


if __name__=="__main__":main()
