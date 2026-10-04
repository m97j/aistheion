"""Registered contact-containing developer diagnostics and permitted-input controls.

No fitting, remote access or benchmark gate. Model controls receive only rendered
observations, proprioception, executed action history and a goal image.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from diagnose_control_costs import read, save, sha, load_model, encode_frames, restore
from aistheion.control.cost_diagnostics import (
    candidate_bank, target_coordinates, command_to_absolute_target,
    relative_cem_plan, ranking_diagnostic, AgentBlockContacts,
)
from aistheion.control.visual_push import visual_push_command
from aistheion.control.latent_mpc import imagine_latent
from aistheion.environments.pusht import make_pusht, array_hash


def tensor_observation(actor):
    rgb = torch.from_numpy(np.array(actor.rgb, copy=True)).float()[None, None] / 255
    prop = torch.tensor(np.array(actor.proprio[:2]), dtype=torch.float32)[None, None] / 256 - 1
    return rgb, prop


@torch.no_grad()
def observe_prefix(model, observations, applied):
    if len(applied) != len(observations) - 1 or not observations:
        raise ValueError("complete reset-origin observation/action prefix required")
    episode = observations[0].episode_id
    if any(a.step_id != i or a.episode_id != episode for i,a in enumerate(observations)):
        raise ValueError("prefix cannot omit ticks or cross episodes")
    previous = np.concatenate((np.zeros((1,2), dtype=np.float32),
                               np.asarray(applied, dtype=np.float32).reshape(-1,2)))
    if not np.isfinite(previous).all() or np.any(abs(previous) > 1):
        raise ValueError("invalid executed model-space action")
    rgb = torch.cat([tensor_observation(a)[0] for a in observations], dim=1)
    prop = torch.cat([tensor_observation(a)[1] for a in observations], dim=1)
    past = torch.from_numpy(previous)[None]
    belief, _, cache = model.observe(rgb, prop, past)
    stream_cache = None
    for i in range(len(observations)):
        stream, _, stream_cache = model.observe(rgb[:,i:i+1],prop[:,i:i+1],
                                                past[:,i:i+1],stream_cache)
    difference = float((stream[:,-1]-belief[:,-1]).abs().max())
    if difference > 1e-5:
        raise ValueError("full-prefix and streamed belief disagree")
    return belief[:,-1], cache, difference


def reset_and_prefix(adapter, case, identity, commands=None):
    actor, goal, state, deviation = restore(adapter, case["pair"], identity)
    observations = [actor]; actions = []; chosen = []; trace = []
    counter = AgentBlockContacts(adapter.env)
    for tick in range(case["prefix_ticks"]):
        if adapter.ended:
            raise ValueError("registered prefix ended before the decision boundary")
        command = (visual_push_command(actor.rgb,actor.proprio,goal.rgb)[0]
                   if commands is None else np.array(commands[tick]))
        out = adapter.step(command)
        applied = np.asarray(out.trace["PD_target_canvas_xy"],dtype=np.float32)/256-1
        actor = out.actor
        chosen.append(np.asarray(command).tolist())
        actions.append(applied); observations.append(actor)
        trace.append({"applied":applied.tolist(),"state":out.evaluator["state"],
                      "rgb_sha256":array_hash(actor.rgb),"ended":adapter.ended})
    anchor = np.array(adapter.env._get_obs())
    return {"actor":actor,"goal":goal,"observations":observations,"actions":actions,
            "commands":chosen,"trace":trace,"reset_deviation":deviation,"state":anchor,
            "prefix_contacts":counter.count,"rgb_sha256":array_hash(actor.rgb)}


def replay_anchor(adapter,case,identity,expected):
    current = reset_and_prefix(adapter,case,identity,expected["commands"])
    if (current["trace"] != expected["trace"]
        or current["rgb_sha256"] != expected["rgb_sha256"]
        or not np.array_equal(current["state"],expected["state"])):
        raise ValueError("replayed prefix does not reproduce the registered decision state")
    return current


def angle_error(a,b):
    return float(abs((a-b+np.pi)%(2*np.pi)-np.pi))


@torch.no_grad()
def candidate_diagnostic(adapter,case,models,anchor,reg):
    recipe=reg["recipe"]; h=recipe["horizon"]
    beliefs={}; gaps={}
    for label,model in models.items():
        beliefs[label],_,gaps[label]=observe_prefix(model,anchor["observations"],anchor["actions"])
    goals={label:encode_frames(model,[anchor["goal"].rgb]) for label,model in models.items()}
    names, relative = candidate_bank(seed=recipe["candidate_seed"]+case["index"],
                                    horizon=h,random_count=32)
    common_count=len(names)
    plans={}
    for label,model in models.items():
        plan=relative_cem_plan(model,beliefs[label],goals[label],anchor["actor"].proprio[:2],
                               seed=recipe["policy_seed"]+case["index"]*1000,**recipe["cem"])
        names.append("cem_"+label);relative=np.concatenate((relative,plan["relative"][None]))
        plans[label]=plan
    targets, requested=target_coordinates(anchor["actor"].proprio[:2],relative)
    outcomes=[];frames=[];max_error=0.
    desired=np.array(case["pair"]["goal_state"])
    for index,sequence in enumerate(targets):
        current=replay_anchor(adapter,case,f"{case['id']}-candidate-{index}",anchor)
        actor=current["actor"];counter=AgentBlockContacts(adapter.env);trace=[]
        for tick,target in enumerate(sequence):
            if adapter.ended:break
            out=adapter.step(command_to_absolute_target(target,actor.proprio[:2]))
            actor=out.actor
            applied=np.asarray(out.trace["PD_target_canvas_xy"],dtype=np.float32)/256-1
            error=float(np.max(abs(applied-requested[index,tick].numpy())))
            max_error=max(max_error,error)
            if error>2e-6:raise ValueError("candidate executed a different model-space target")
            trace.append({"action":applied.tolist(),"state":out.evaluator["state"],
                          "rgb_sha256":array_hash(actor.rgb),"terminated":out.trace["terminated"],
                          "truncated":out.trace["truncated"]})
        state=np.array(adapter.env._get_obs())
        frames.append(np.array(actor.rgb,copy=True))
        outcomes.append({"name":names[index],"relative":relative[index].tolist(),
                         "completed_horizon":len(trace)==h,"trace":trace,
                         "state":state.tolist(),"contacts":counter.count,
                         "distance":float(np.linalg.norm(state[2:4]-desired[2:4])),
                         "block_displacement":float(np.linalg.norm(state[2:4]-anchor["state"][2:4])),
                         "angle_error":angle_error(state[4],desired[4])})
    complete=[i for i in range(common_count) if outcomes[i]["completed_horizon"]]
    scores={}
    penalty=recipe["cem"]["action_penalty"]*np.mean(relative**2,axis=(1,2))
    distances=np.array([o["distance"] for o in outcomes])
    for label,model in models.items():
        predictions=imagine_latent(model,beliefs[label].expand(len(names),-1),requested)["latent"][:,-1]
        realized=encode_frames(model,np.stack(frames))
        pc=(predictions-goals[label]).square().mean(-1).numpy()+penalty
        rc=(realized-goals[label]).square().mean(-1).numpy()+penalty
        scores[label]={"predicted_cost":pc.tolist(),"realized_cost":rc.tolist(),
                       "common_complete_indices":complete,
                       "ranking":ranking_diagnostic(pc[complete],rc[complete],distances[complete]) if len(complete)>1 else None,
                       "streaming_max_error":gaps[label]}
    spread=float(np.ptp(distances[complete])) if complete else 0.
    covered=any(o["contacts"]>0 for o in outcomes[:common_count]) and spread>=5.
    return {"candidates":outcomes,"scores":scores,"common_count":common_count,
            "contact_and_distance_range_ge5":bool(covered),"distance_range":spread,
            "max_action_error":max_error}


@torch.no_grad()
def control_rollout(adapter,case,anchor,arm,model,reg):
    current=replay_anchor(adapter,case,f"{case['id']}-control-{arm}",anchor)
    actor,goal=current["actor"],current["goal"]
    counter=AgentBlockContacts(adapter.env);trace=[]
    cache=None;belief=None;gap=None
    if model is not None:
        belief,cache,gap=observe_prefix(model,current["observations"],current["actions"])
        goal_z=encode_frames(model,[goal.rgb])
    rng=np.random.default_rng(reg["recipe"]["policy_seed"]+case["index"]*1000)
    desired=np.array(case["pair"]["goal_state"])
    for tick in range(reg["recipe"]["control_ticks"]):
        if adapter.ended:break
        info={}
        if arm=="hold":command=np.zeros(2)
        elif arm=="random":command=np.clip(rng.normal(size=2),-1,1)*.4
        elif arm=="visual":command,info=visual_push_command(actor.rgb,actor.proprio,goal.rgb)
        else:
            plan=relative_cem_plan(model,belief,goal_z,actor.proprio[:2],
                 seed=reg["recipe"]["policy_seed"]+case["index"]*1000+tick,**reg["recipe"]["cem"])
            target,_=target_coordinates(actor.proprio[:2],plan["relative"])
            command=command_to_absolute_target(target[0],actor.proprio[:2])
            info={"predicted_cost":plan["total_cost"]}
        out=adapter.step(command);actor=out.actor
        applied=np.asarray(out.trace["PD_target_canvas_xy"],dtype=np.float32)/256-1
        if model is not None:
            rgb,prop=tensor_observation(actor)
            next_belief,_,cache=model.observe(rgb,prop,torch.from_numpy(applied)[None,None],cache)
            belief=next_belief[:,-1]
        state=np.array(out.evaluator["state"])
        trace.append({"tick":tick+1,"state":state.tolist(),"action":applied.tolist(),
                      "distance":float(np.linalg.norm(state[2:4]-desired[2:4])),
                      "angle_error":angle_error(state[4],desired[4]),"contacts":counter.count,
                      "rgb_sha256":array_hash(actor.rgb),"policy_diagnostic":info,
                      "terminated":out.trace["terminated"],"truncated":out.trace["truncated"]})
    state=np.array(adapter.env._get_obs())
    distance=float(np.linalg.norm(state[2:4]-desired[2:4]))
    angle=angle_error(state[4],desired[4])
    return {"arm":arm,"final_distance":distance,"within20":distance<20,
            "angle_error":angle,"within20_and_angle20deg":distance<20 and angle<np.pi/9,
            "contacts":counter.count,"trace":trace,"prefix_streaming_error":gap}


def stat(values):
    values=[float(v) for v in values if v is not None]
    return {"n":len(values),"mean":float(np.mean(values)) if values else None,
            "median":float(np.median(values)) if values else None}


def summarize(cases):
    result={}
    for mode in ("all","near_reset","approach_prefix"):
        rows=[r for r in cases if mode=="all" or r["case"]["mode"]==mode]
        summary={"cases":len(rows),
            "covered_cases":sum(r["diagnostic"]["contact_and_distance_range_ge5"] for r in rows),
            "candidates":sum(len(r["diagnostic"]["candidates"]) for r in rows),
            "early_terminated_candidates":sum(not x["completed_horizon"] for r in rows for x in r["diagnostic"]["candidates"]),
            "models":{},"controls":{}}
        for label in ("T35","T36"):
            ranks=[r["diagnostic"]["scores"][label]["ranking"] for r in rows]
            summary["models"][label]={k:stat([v[k] for v in ranks if v is not None]) for k in (
                "prediction_to_realized_cost_spearman","realized_cost_to_physical_distance_spearman",
                "prediction_to_physical_distance_spearman")}
            summary["models"][label]["physical_regret"]={k:stat([v["physical_regret"][k] for v in ranks if v is not None]) for k in ("predicted_choice","realized_metric_choice")}
        for arm in ("hold","random","visual","T35","T36"):
            arms=[r["controls"][arm] for r in rows]
            summary["controls"][arm]={"distance":stat([r["final_distance"] for r in arms]),
                "within20":sum(r["within20"] for r in arms),
                "within20_and_angle20deg":sum(r["within20_and_angle20deg"] for r in arms),
                "contacts_cases":sum(r["contacts"]>0 for r in arms)}
        # Descriptive contrasts; competency thresholds were registered, not fit here.
        visual=summary["controls"]["visual"]
        summary["visual_competency"]=(
            visual["within20_and_angle20deg"] >= .75*len(rows)
            and all(summary["controls"][a]["distance"]["mean"]-visual["distance"]["mean"]>=10 for a in ("hold","random")))
        result[mode]=summary
    return result


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--progress",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() or args.progress.exists():raise ValueError("new output paths required")
    reg=read(args.registration)
    if reg["schema"]!="aistheion.contact-evaluation.v1" or reg["registered_unix"]>=time.time():
        raise ValueError("prior registration required")
    for group in ("source_sha256","input_sha256"):
        for path,expected in reg[group].items():
            if sha(ROOT/path)!=expected:raise ValueError("identity mismatch: "+path)
    torch.set_num_threads(reg["threads"]);torch.manual_seed(reg["torch_seed"])
    models={label:load_model(ROOT/path)[0] for label,path in reg["snapshots"].items()}
    cases=read(ROOT/reg["case_manifest"])["cases"]
    adapter=make_pusht(horizon=32,resolution=96,action_mode="reject")
    report={"status":"running","registration_sha256":sha(args.registration),
            "started_unix":time.time(),"torch":torch.__version__,
            "native_source":adapter.source_evidence,"cases":[]}
    try:
        for case in cases:
            anchor=reset_and_prefix(adapter,case,case["id"]+"-initial")
            if anchor["reset_deviation"]>1:
                raise ValueError("registered reset failed geometry tolerance; retain failed run")
            result={"case":case,"anchor":{"state":anchor["state"].tolist(),
                "rgb_sha256":anchor["rgb_sha256"],"prefix_commands":anchor["commands"],
                "prefix_trace":anchor["trace"],"prefix_contacts":anchor["prefix_contacts"],
                "reset_deviation":anchor["reset_deviation"],
                "block_goal_distance":float(np.linalg.norm(anchor["state"][2:4]-np.array(case["pair"]["goal_state"])[2:4]))}}
            result["diagnostic"]=candidate_diagnostic(adapter,case,models,anchor,reg)
            result["controls"]={arm:control_rollout(adapter,case,anchor,arm,models.get(arm),reg)
                                for arm in ("hold","random","visual","T35","T36")}
            report["cases"].append(result)
            with args.progress.open("a",encoding="utf-8") as f:json.dump(result,f,allow_nan=False);f.write("\n")
            print(json.dumps({"case":case["id"],"completed":len(report["cases"]),
                "covered":result["diagnostic"]["contact_and_distance_range_ge5"],
                "distance":{a:round(r["final_distance"],2) for a,r in result["controls"].items()},
                "elapsed_seconds":round(time.time()-report["started_unix"],1)}),flush=True)
        report["summary"]=summarize(report["cases"]);report["status"]="measured"
    except Exception as exc:
        report["status"]="failed";report["error"]={"type":type(exc).__name__,"message":str(exc)}
        raise
    finally:
        adapter.close();report["finished_unix"]=time.time()
        report["elapsed_seconds"]=report["finished_unix"]-report["started_unix"]
        save(args.output,report)


if __name__=="__main__":main()
