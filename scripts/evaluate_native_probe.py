"""Source-bound native transfer of fixed T45 probes, without main-model updates."""
from pathlib import Path
import argparse,json,hashlib,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from diagnose_control_costs import load_model
from evaluate_contact_dynamics import replay_anchor,observe_prefix
from aistheion.environments.pusht import make_pusht,array_hash
from aistheion.control.cost_diagnostics import target_coordinates,command_to_absolute_target
from aistheion.control.block_goal import qualified_target
from aistheion.training.block_dynamics import module_hash
from aistheion.diagnostics.belief_support import matched_arms
from aistheion.diagnostics.block_support import select_probe
from aistheion.diagnostics.native_probe import history_features,probe_inputs,score_case

def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    with Path(p).open("x",encoding="utf-8") as f:json.dump(x,f,indent=2,allow_nan=False)
def label(rgb):
    v=qualified_target(np.asarray(rgb))
    if not v["accepted"]:raise ValueError("registered image label unsupported")
    return np.array(v["centroid"],dtype=np.float64)

def collect(reg):
    raw=read(ROOT/reg["contact_report"]);sealed=read(ROOT/reg["sealed_cases"])
    model,_=load_model(ROOT/reg["snapshot"]);before=module_hash(model)
    rows=[];arrays={};adapter=make_pusht(horizon=32,resolution=96,action_mode="reject")
    try:
        with np.load(ROOT/reg["sealed_features"],allow_pickle=False) as old,torch.no_grad():
            for i,row in enumerate(raw["cases"]):
                case=row["case"];cs=row["diagnostic"]["candidates"];prefix=row["anchor"]
                expected={"commands":prefix["prefix_commands"],"trace":prefix["prefix_trace"],
                          "state":np.array(prefix["state"]),"rgb_sha256":prefix["rgb_sha256"]}
                anchor=replay_anchor(adapter,case,case["id"]+"-t46",expected)
                belief,_,streamgap=observe_prefix(model,anchor["observations"],anchor["actions"])
                gap=float(np.max(abs(belief.numpy()-old[f"case{i:02d}_belief"])))
                if gap>1e-5:raise ValueError("sealed belief differs")
                if len(anchor["observations"]) not in (1,3):raise ValueError("history contract changed")
                xy=label(anchor["actor"].rgb);goal=label(anchor["goal"].rgb)
                hist=None
                if len(anchor["observations"])==3:
                    hist=history_features([label(o.rgb) for o in anchor["observations"]],
                        [np.asarray(o.proprio[:2],dtype=np.float32)/256-1 for o in anchor["observations"]],
                        anchor["actions"])
                relative=np.array([c["relative"] for c in cs],dtype=np.float32)
                targets,requested=target_coordinates(anchor["actor"].proprio[:2],relative)
                np.testing.assert_array_equal(requested.numpy(),old[f"case{i:02d}_actions"])
                endpoints=[];distances=[];maxaction=0.
                for k,c in enumerate(cs):
                    actor=replay_anchor(adapter,case,case["id"]+"-t46-"+str(k),expected)["actor"]
                    if len(c["trace"])!=4:raise ValueError("incomplete candidate")
                    for target,step in zip(targets[k],c["trace"]):
                        out=adapter.step(command_to_absolute_target(target,actor.proprio[:2]));actor=out.actor
                        if not np.array_equal(out.evaluator["state"],step["state"]) or array_hash(actor.rgb)!=step["rgb_sha256"]:
                            raise ValueError("native candidate replay changed")
                        applied=np.asarray(out.trace["PD_target_canvas_xy"],dtype=np.float32)/256-1
                        maxaction=max(maxaction,float(np.max(abs(applied-np.array(step["action"])))))
                    endpoints.append(label(actor.rgb))
                    state=np.asarray(out.evaluator["state"])
                    distances.append(float(np.linalg.norm(state[2:4]-np.array(case["pair"]["goal_state"])[2:4])))
                    if not np.isclose(distances[-1],c["distance"],rtol=0,atol=1e-10):raise ValueError("physical score differs")
                if maxaction>2e-6:raise ValueError("executed action mismatch")
                np.testing.assert_array_equal(endpoints,sealed["cases"][i]["image_xy"])
                np.testing.assert_array_equal(np.asarray(endpoints,dtype=np.float32),old[f"case{i:02d}_image_xy"])
                if sealed["cases"][i]["id"]!=case["id"]:raise ValueError("case order changed")
                inputs=probe_inputs(belief.numpy(),requested.numpy(),hist)
                for name,x in inputs.items():arrays[f"case{i:02d}_{name}"]=x
                arrays[f"case{i:02d}_actual"]=np.array(endpoints)-xy
                arrays[f"case{i:02d}_relative"]=relative
                arrays[f"case{i:02d}_anchor"]=xy
                arrays[f"case{i:02d}_goal"]=goal
                rows.append({"id":case["id"],"family":case["family"],"mode":case["mode"],
                    "primary":case["prefix_ticks"]==2,"observations":len(anchor["observations"]),
                    "physical_distances":distances,"belief_sealed_gap":gap,"stream_gap":streamgap,
                    "max_action_error":maxaction,"anchor_rgb_sha256":array_hash(anchor["actor"].rgb),
                    "goal_rgb_sha256":array_hash(anchor["goal"].rgb),"candidate_names":[c["name"] for c in cs]})
                print(json.dumps({"phase":"native_replay","cases":len(rows)}),flush=True)
    finally:adapter.close()
    if module_hash(model)!=before:raise ValueError("frozen model mutated")
    return arrays,{"cases":rows,"parent_state_sha256":before,"frozen_unchanged":True,
                   "native_source":adapter.source_evidence,"replayed_trajectories":len(rows)*43}

def aggregate(rows):
    def mean(xs):return float(np.mean(xs))
    return {"cases":len(rows),"rms":float(np.sqrt(mean([x["mse"] for x in rows]))),
        "centered_rms":float(np.sqrt(mean([x["centered_mse"] for x in rows]))),
        "moving5_rms":float(np.sqrt(mean([x["moving5_mse"] for x in rows if x["moving5_mse"] is not None]))) if any(x["moving5_mse"] is not None for x in rows) else None,
        "selected_distance":mean([x["ranking"]["physical_distance"]["predicted_choice"] for x in rows]),
        "selected_regret":mean([x["ranking"]["physical_regret"]["predicted_choice"] for x in rows]),
        "hold_distance":mean([x["hold_distance"] for x in rows]),
        "uniform_bank_distance":mean([x["uniform_bank_distance"] for x in rows]),
        "rank_median":float(np.median([x["ranking"]["prediction_to_physical_distance_spearman"] for x in rows if x["ranking"]["prediction_to_physical_distance_spearman"] is not None])) if any(x["ranking"]["prediction_to_physical_distance_spearman"] is not None for x in rows) else None}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--native-cache",type=Path)
    a=ap.parse_args();reg=read(a.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned input changed: "+p)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);start=time.time()
    a.output.mkdir(parents=True,exist_ok=False)
    if a.native_cache:
        receipt=read(a.native_cache.parent/"native_receipt.json")
        if receipt["registration_sha256"]!=sha(a.registration) or receipt["sha256"]!=sha(a.native_cache):raise ValueError("cache binding differs")
        with np.load(a.native_cache,allow_pickle=False) as c:native={k:c[k].copy() for k in c.files}
        evidence=receipt["evidence"]
    else:
        native,evidence=collect(reg);np.savez_compressed(a.output/"native_features.npz",**native)
        save(a.output/"native_receipt.json",{"sha256":sha(a.output/"native_features.npz"),"registration_sha256":sha(a.registration),"evidence":evidence})
    with np.load(ROOT/reg["train_features"],allow_pickle=False) as c:d={k:c[k].copy() for k in c.files}
    prior=read(ROOT/reg["t45_results"])
    arms=matched_arms(d["belief"],d["history"],d["future"]);preds={};results={}
    with np.load(ROOT/reg["t45_predictions"],allow_pickle=False) as old:
        for seed in reg["seeds"]:
            results[str(seed)]={}
            for arm,x in arms.items():
                qs={f"case{i:02d}":native[f"case{i:02d}_{arm}"] for i in range(len(evidence["cases"])) if f"case{i:02d}_{arm}" in native}
                selected,_=select_probe(x,d["target"],d["role"],d["episode"],seed,queries=qs)
                item=selected["mlp"];previous=prior["seeds"][str(seed)][arm]["mlp"]
                if item["selected"]!=previous["selected"] or item["candidates"]!=previous["candidates"]:raise ValueError("T45 selection not recovered")
                np.testing.assert_array_equal(item["prediction"],old[f"{seed}_{arm}_mlp"])
                preds[f"{seed}_{arm}_corpus"]=item["prediction"]
                rows=[]
                for i,case in enumerate(evidence["cases"]):
                    key=f"case{i:02d}"
                    if key not in item["queries"]:continue
                    pred=item["queries"][key];preds[f"{seed}_{arm}_{key}"]=pred
                    rows.append({"index":i,"id":case["id"],"family":case["family"],"primary":case["primary"],
                        **score_case(pred,native[key+"_actual"],native[key+"_anchor"],native[key+"_goal"],
                                     native[key+"_relative"],case["physical_distances"])})
                primary=[r for r in rows if r["primary"]];secondary=[r for r in rows if not r["primary"]]
                results[str(seed)][arm]={"selected":item["selected"],"exact_T45_refit":True,"rows":rows,
                    "primary":aggregate(primary),"short_history":aggregate(secondary) if secondary else None}
                print(json.dumps({"seed":seed,"arm":arm,"complete":True}),flush=True)
            qs={f"case{i:02d}":native[f"case{i:02d}_belief_history"][:1] for i in range(len(evidence["cases"]))}
            selected,_=select_probe(arms["belief_history"],d["block"],d["role"],d["episode"],seed,queries=qs)
            item=selected["mlp"];prev=prior["seeds"][str(seed)]["current_centroid"]["mlp"]
            if item["selected"]!=prev["selected"] or item["candidates"]!=prev["candidates"]:raise ValueError("centroid recovery differs")
            np.testing.assert_array_equal(item["prediction"],old[f"{seed}_current_centroid_mlp"])
            pred=np.concatenate([item["queries"][f"case{i:02d}"] for i in range(len(evidence["cases"]))])
            true=np.stack([native[f"case{i:02d}_anchor"] for i in range(len(evidence["cases"]))])
            preds[f"{seed}_current_centroid"]=pred
            mask=np.array([c["primary"] for c in evidence["cases"]])
            results[str(seed)]["current_centroid"]={name:float(np.sqrt(np.mean(np.sum((pred[m]-true[m])**2,axis=1))))
                for name,m in (("primary_rms",mask),("short_history_rms",~mask))}
    persist=[]
    for i,c in enumerate(evidence["cases"]):
        key=f"case{i:02d}"
        persist.append({"id":c["id"],"primary":c["primary"],**score_case(np.zeros((43,2)),native[key+"_actual"],native[key+"_anchor"],native[key+"_goal"],native[key+"_relative"],c["physical_distances"])})
    persistence={mode:aggregate([r for r in persist if r["primary"]==flag]) for mode,flag in (("primary",True),("short_history",False))}
    criteria={}
    for seed,rows in results.items():
        b=rows["belief_history"]["primary"];f=rows["belief_future"]["primary"];p=persistence["primary"]
        criteria[seed]={"prediction_over_persistence_le_0p8":f["rms"]<=.8*p["rms"],
            "mse_gain_over_history_ge_5pct":1-(f["rms"]/b["rms"])**2>=.05,
            "selected_distance_better_than_hold":f["selected_distance"]<f["hold_distance"],
            "selected_distance_better_than_uniform_bank":f["selected_distance"]<f["uniform_bank_distance"]}
    save(a.output/"result.json",{"status":"measured","registration_sha256":sha(a.registration),"evidence":evidence,
        "seeds":results,"persistence":persistence,"persistence_rows":persist,"criteria":criteria,
        "seconds":time.time()-start,"scope":"fixed-bank H4 native diagnostic; not closed-loop control"})
    np.savez_compressed(a.output/"predictions.npz",**preds)
if __name__=="__main__":main()
