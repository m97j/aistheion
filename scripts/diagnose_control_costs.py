"""Preregistered CPU diagnostics of goal costs, action ranking and contact coverage.

Consumes a source-bound registration and developer case manifest. All privileged
state use is confined to native replay, rendered counterfactuals and feasibility
references. Learned CEM sees only image goal, RGB/proprioception and action history.
No training, online logging, weight download or automatic scientific gate.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from aistheion.control.cost_diagnostics import (
    candidate_bank, target_coordinates, command_to_absolute_target,
    relative_cem_plan, ranking_diagnostic, rank_correlation, AgentBlockContacts,
)
from aistheion.control.latent_mpc import encode_goal, imagine_latent
from aistheion.environments.pusht import make_pusht, array_hash
from aistheion.models import ModelConfig, AistheionModel
from aistheion.training.checkpoints import verify_snapshot, load_weights


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as handle:
        json.dump(value,handle,indent=2,allow_nan=False)
        handle.write("\n")


def load_model(path):
    verified=verify_snapshot(path)
    config=read(Path(path)/"config.json")
    model=AistheionModel(ModelConfig(**config["model"]))
    load_weights(path,model)
    if model.config.image_size!=96 or model.config.prediction_horizon!=4 or model.config.target_mode!="online":
        raise ValueError("diagnostic requires the registered RGB96, horizon4 online-target contract")
    return model.float().eval().requires_grad_(False),verified


@torch.no_grad()
def encode_frames(model,frames):
    rgb=torch.from_numpy(np.array(frames,copy=True)).float().div(255)[:,None]
    return model.latent_projector(model.vision(rgb))[:,0]


@torch.no_grad()
def reset_belief(model,actor):
    rgb=torch.from_numpy(np.array(actor.rgb,copy=True)).float().div(255)[None,None]
    prop=torch.from_numpy(np.array(actor.proprio[:2],dtype=np.float32)/256.0-1.0)[None,None]
    belief,_,_=model.observe(rgb,prop,torch.zeros(1,1,2),None)
    return belief[:,-1]


def restore(adapter,pair,episode_id, *, state=None):
    actor,goal=adapter.reset(seed=pair["seed"],episode_id=episode_id,
        options={"state":np.array(pair["start_state"] if state is None else state,dtype=np.float64),
                 "goal_state":np.array(pair["goal_state"],dtype=np.float64)})
    actual=np.asarray(adapter.env._get_obs(),dtype=np.float64).copy()
    requested=np.array(pair["start_state"] if state is None else state,dtype=np.float64)
    return actor,goal,actual,float(np.abs(actual[:5]-requested[:5]).max())


def replay_sequence(adapter,pair,targets,episode_id,expected_start, *, instrument=True):
    actor,goal,initial,deviation=restore(adapter,pair,episode_id)
    if array_hash(actor.rgb)!=expected_start["rgb_sha256"] or not np.array_equal(initial,expected_start["state"]):
        raise ValueError("candidate reset differs from its registered comparison start")
    contacts=AgentBlockContacts(adapter.env) if instrument else None
    executed=[]; traces=[]
    for target in targets:
        if adapter.ended:
            break
        command=command_to_absolute_target(target,actor.proprio[:2])
        out=adapter.step(command)
        applied=np.array(out.trace["PD_target_canvas_xy"],dtype=np.float32)/256-1
        executed.append(applied)
        actor=out.actor
        traces.append({"applied":out.trace["applied_command"],
                       "state":out.evaluator["state"],"rgb_sha256":array_hash(actor.rgb),
                       "terminated":out.trace["terminated"],"truncated":out.trace["truncated"]})
    state=np.array(adapter.env._get_obs(),dtype=np.float64)
    return {"frame":np.array(actor.rgb,copy=True),"state":state,
            "steps":len(executed),"contacts":contacts.count if contacts else None,
            "ended":adapter.ended,"actions":np.asarray(executed,dtype=np.float32),
            "trace":traces,"reset_deviation":deviation}


@torch.no_grad()
def geometry_probe(adapter,pair,models,identity):
    """Evaluator-only 2x2 render interventions, not physically executed motions."""
    start=np.array(pair["start_state"],dtype=np.float64)
    goal=np.array(pair["goal_state"],dtype=np.float64)
    away=start[:2]-start[2:4]
    away=away/max(np.linalg.norm(away),1e-12)
    displaced=np.clip(start[:2]+40*away,20,492)
    states={"S":start.copy(),"B":goal.copy(),"A":start.copy(),"AB":goal.copy()}
    states["A"][:2]=displaced
    states["AB"][:2]=displaced
    frames=[]; metadata_rows={}
    for key,state in states.items():
        actor,_,actual,deviation=restore(adapter,pair,f"{identity}-geometry-{key}",state=state)
        frames.append(np.array(actor.rgb,copy=True))
        metadata_rows[key]={"requested_state":state.tolist(),"actual_state":actual.tolist(),
                           "reset_deviation":deviation,"rgb_sha256":array_hash(actor.rgb)}
    valid=all(v["reset_deviation"]<=1 for v in metadata_rows.values())
    results={}
    for label,model in models.items():
        z=encode_frames(model,frames)
        mse=lambda a,b:float((z[a]-z[b]).square().mean())
        block=mse(0,1); nuisance=mse(3,1); both=mse(2,1)
        results[label]={"block_only_cost":block,"agent_only_cost_at_goal_block":nuisance,
                       "agent_displaced_block_not_at_goal_cost":both,
                       "block_improvement_at_displaced_agent":both-nuisance,
                       "agent_nuisance_over_block_only":None if block<=1e-12 else nuisance/block}
    return {"valid_reset_geometry":valid,"state_order":["S","B","A","AB"],
            "motion":"agent moved 40 canvas units away from initial block, clipped to [20,492]; counterfactual rendering only",
            "renders":metadata_rows,"models":results}


def feasibility_probe(adapter,pair,identity,checkpoints):
    """Privileged block-directed contact witnesses; no learned-policy score."""
    result={}
    for mode in ("anchored","recentered"):
        actor,_,state,_=restore(adapter,pair,f"{identity}-contact-{mode}")
        contacts=AgentBlockContacts(adapter.env)
        start=state.copy()
        delta=start[2:4]-start[:2]
        anchor=np.clip(start[:2]+40*delta/max(np.max(np.abs(delta)),1e-12),0,512)
        first_contact=None; rows={}
        for tick in range(1,max(checkpoints)+1):
            if adapter.ended:
                break
            if mode=="anchored":
                target=anchor
            else:
                actual=np.array(adapter.env._get_obs())
                delta=actual[2:4]-actual[:2]
                target=np.clip(actual[:2]+40*delta/max(np.max(np.abs(delta)),1e-12),0,512)
            out=adapter.step(command_to_absolute_target(target,actor.proprio[:2]))
            actor=out.actor
            if contacts.count and first_contact is None:
                first_contact=tick
            if tick in checkpoints or adapter.ended:
                end=np.array(out.evaluator["state"])
                rows[str(tick)]={"agent_block_center_distance":float(np.linalg.norm(end[:2]-end[2:4])),
                                "block_displacement":float(np.linalg.norm(end[2:4]-start[2:4])),
                                "agent_displacement":float(np.linalg.norm(end[:2]-start[:2])),
                                "contact_points":contacts.count,"ended":adapter.ended}
        result[mode]={"first_agent_block_contact_tick":first_contact,"records":rows,
                      "privileged":True,"steps":tick if not adapter.ended else actor.step_id}
    return result


@torch.no_grad()
def diagnose_case(adapter,case,models,recipe):
    pair=case["pair"]; task=case["task"]; identity=f"{task}-{pair['index']}"
    actor,goal,actual,deviation=restore(adapter,pair,identity+"-initial")
    if deviation>1:
        raise ValueError("initial reset exceeds one-unit registration tolerance")
    start={"rgb_sha256":array_hash(actor.rgb),"state":actual}
    beliefs={k:reset_belief(m,actor) for k,m in models.items()}
    goals={k:encode_goal(m,goal.rgb) for k,m in models.items()}
    names,relative=candidate_bank(seed=recipe["candidate_seed"]+(10000 if task=="block" else 0)+pair["index"],
                                  horizon=4,random_count=recipe["random_candidates"])
    common_count=len(names)
    plans={}
    for label,model in models.items():
        plan=relative_cem_plan(model,beliefs[label],goals[label],actor.proprio[:2],
            seed=case["policy_seed"]+pair["index"]*1000,**recipe["cem"])
        plans[label]={"total_cost":plan["total_cost"],"goal_cost":plan["goal_cost"],
                      "evaluated_sequences":plan["evaluated_sequences"],"bank_index":len(names)}
        names.append("cem_"+label)
        relative=np.concatenate((relative,plan["relative"][None]),axis=0)
    targets,requested_actions=target_coordinates(actor.proprio[:2],relative,recipe["cem"]["radius"])
    outcomes=[]
    max_action_error=0
    for index,target in enumerate(targets):
        outcome=replay_sequence(adapter,pair,target,f"{identity}-candidate-{index}",start)
        count=outcome["steps"]
        error=float(np.max(np.abs(outcome["actions"]-requested_actions[index,:count].numpy())))
        max_action_error=max(max_action_error,error)
        if error>2e-6:
            raise ValueError("native replay used a different absolute-target sequence")
        outcomes.append(outcome)
    # Replay hold in every case in a separate reset with no instrumentation.
    held=replay_sequence(adapter,pair,targets[0],identity+"-uninstrumented-hold",start,instrument=False)
    if held["trace"]!=outcomes[0]["trace"]:
        raise ValueError("contact instrumentation changed the native trajectory")
    frames=np.stack([o["frame"] for o in outcomes])
    valid=np.array([o["steps"]==4 for o in outcomes])
    end=np.stack([o["state"] for o in outcomes])
    part=slice(2,4) if task=="block" else slice(0,2)
    desired=np.array(pair["goal_state"])[part]
    physical=np.linalg.norm(end[:,part]-desired,axis=1)
    goal_state=np.array(pair["goal_state"])
    penalty=recipe["cem"]["action_penalty"]*np.mean(relative**2,axis=(1,2))
    rows=[]
    for i,outcome in enumerate(outcomes):
        rows.append({"name":names[i],"relative_sequence":relative[i].tolist(),
                     "target_canvas":targets[i].tolist(),"executed_normalized_actions":outcome["actions"].tolist(),
                     "steps":outcome["steps"],"completed_horizon":bool(valid[i]),
                     "final_state":outcome["state"].tolist(),"rgb_sha256":array_hash(outcome["frame"]),
                     "agent_block_contact_points":outcome["contacts"],
                     "physical_distance":float(physical[i]),
                     "agent_distance_to_goal":float(np.linalg.norm(end[i,:2]-goal_state[:2])),
                     "block_distance_to_goal":float(np.linalg.norm(end[i,2:4]-goal_state[2:4])),
                     "block_displacement":float(np.linalg.norm(end[i,2:4]-actual[2:4])),
                     "trace_sha256":hashlib.sha256(json.dumps(outcome["trace"],sort_keys=True).encode()).hexdigest()})
    scores={}
    for label,model in models.items():
        rollout=imagine_latent(model,beliefs[label].expand(len(names),-1),requested_actions)
        predicted=rollout["latent"][:,-1]
        # Privileged diagnostic only: numeric goal coordinates never enter CEM.
        predicted_xy=(model.proprio_head(rollout["belief"][:,-1]).numpy()+1)*256
        proprio_errors=np.linalg.norm(predicted_xy-end[:,:2],axis=1)
        predicted_agent_distance=np.linalg.norm(predicted_xy-goal_state[:2],axis=1)
        actual_agent_distance=np.linalg.norm(end[:,:2]-goal_state[:2],axis=1)
        realized=encode_frames(model,frames)
        pred_cost=(predicted-goals[label]).square().mean(-1).numpy()
        real_cost=(realized-goals[label]).square().mean(-1).numpy()
        feature_mse=(predicted-realized).square().mean(-1).numpy()
        idx=plans[label]["bank_index"]
        common=np.flatnonzero(valid[:common_count])
        complete=np.flatnonzero(valid)
        rank=lambda indices:None if len(indices)<2 else {
            "candidate_indices":indices.tolist(),
            **ranking_diagnostic(pred_cost[indices]+penalty[indices],
                                 real_cost[indices]+penalty[indices],physical[indices])}
        scores[label]={
            "predicted_goal_cost":pred_cost.tolist(),"realized_goal_cost":real_cost.tolist(),
            "prediction_embedding_mse":feature_mse.tolist(),
            "common_bank_ranking":rank(common),"augmented_bank_ranking":rank(complete),
            "proprio_diagnostic":{"privileged_numeric_goal_used_for_scoring_only":True,
                "predicted_agent_canvas":predicted_xy.tolist(),
                "prediction_rms_canvas_complete_horizon":float(np.sqrt(np.mean(proprio_errors[complete]**2))) if len(complete) else None,
                "agent_goal_distance_rank_common_bank":rank_correlation(predicted_agent_distance[common],actual_agent_distance[common]) if len(common)>1 else None},
            "own_cem":{"index":idx,"completed_horizon":bool(valid[idx]),
                       "predicted_cost":float(pred_cost[idx]+penalty[idx]),
                       "search_recorded_cost":plans[label]["total_cost"],
                       "realized_cost":float(real_cost[idx]+penalty[idx]),
                       "physical_distance":float(physical[idx]),"hold_distance":float(physical[0])},
        }
        if abs(scores[label]["own_cem"]["predicted_cost"]-plans[label]["total_cost"])>1e-5:
            raise ValueError("CEM replay scoring differs from its search cost")
    result={"task":task,"index":pair["index"],"seed":pair["seed"],
            "start_state":actual.tolist(),"start_rgb_sha256":start["rgb_sha256"],
            "goal_rgb_sha256":array_hash(goal.rgb),"initial_reset_deviation":deviation,
            "training_history":"reset-origin observation only; previous action zero",
            "t37_outcomes":case["t37_outcomes"],"common_candidate_count":common_count,
            "max_action_replay_error":max_action_error,"hold_instrumentation_replay_exact":True,
            "candidates":rows,"scores":scores}
    if task=="block":
        result["goal_geometry"]=geometry_probe(adapter,pair,models,identity)
        result["contact_feasibility"]=feasibility_probe(adapter,pair,identity,recipe["contact_checkpoints"])
    return result


def summarize(cases,labels):
    output={}
    for task in ("position","block"):
        rows=[r for r in cases if r["task"]==task]
        group={"cases":len(rows),"candidate_contacts_cases":sum(any(c["agent_block_contact_points"]>0 for c in r["candidates"]) for r in rows),
               "early_terminal_candidates":sum(not c["completed_horizon"] for r in rows for c in r["candidates"]),"models":{}}
        for label in labels:
            items=[r["scores"][label] for r in rows]
            ranks=[x["common_bank_ranking"] for x in items if x["common_bank_ranking"] is not None]
            def stat(values):
                valid=[float(x) for x in values if x is not None]
                return {"n":len(valid),"mean":float(np.mean(valid)) if valid else None,
                        "median":float(np.median(valid)) if valid else None}
            model={
              "predicted_to_realized_rank":stat([x["prediction_to_realized_cost_spearman"] for x in ranks]),
              "realized_to_physical_rank":stat([x["realized_cost_to_physical_distance_spearman"] for x in ranks]),
              "predicted_to_physical_rank":stat([x["prediction_to_physical_distance_spearman"] for x in ranks]),
              "predicted_choice_physical_regret":stat([x["physical_regret"]["predicted_choice"] for x in ranks]),
              "realized_metric_choice_physical_regret":stat([x["physical_regret"]["realized_metric_choice"] for x in ranks]),
              "own_cem_minus_hold_distance":stat([x["own_cem"]["physical_distance"]-x["own_cem"]["hold_distance"] for x in items]),
              "proprio_prediction_rms_canvas":stat([x["proprio_diagnostic"]["prediction_rms_canvas_complete_horizon"] for x in items]),
              "proprio_agent_goal_distance_rank":stat([x["proprio_diagnostic"]["agent_goal_distance_rank_common_bank"] for x in items]),
            }
            if task=="position":
                model["prior_t37_within20_strata"]={}
                for key,succeeded in (("within20",True),("outside20",False)):
                    sub=[r for r in rows if r["t37_outcomes"][label]["within20"]==succeeded]
                    model["prior_t37_within20_strata"][key]={
                        "cases":len(sub),
                        "predicted_to_realized_rank":stat([r["scores"][label]["common_bank_ranking"]["prediction_to_realized_cost_spearman"] for r in sub if r["scores"][label]["common_bank_ranking"]]),
                        "realized_to_physical_rank":stat([r["scores"][label]["common_bank_ranking"]["realized_cost_to_physical_distance_spearman"] for r in sub if r["scores"][label]["common_bank_ranking"]]),
                        "own_cem_minus_hold_distance":stat([r["scores"][label]["own_cem"]["physical_distance"]-r["scores"][label]["own_cem"]["hold_distance"] for r in sub])}
            else:
                geometry=[r["goal_geometry"]["models"][label] for r in rows if r["goal_geometry"]["valid_reset_geometry"]]
                model["goal_geometry"]={"valid_cases":len(geometry),
                    "agent_nuisance_over_block_only":stat([v["agent_nuisance_over_block_only"] for v in geometry]),
                    "agent_nuisance_exceeds_block_only_count":sum(v["agent_only_cost_at_goal_block"]>v["block_only_cost"] for v in geometry),
                    "block_improvement_at_displaced_agent":stat([v["block_improvement_at_displaced_agent"] for v in geometry])}
            group["models"][label]=model
        if task=="block":
            group["contact_feasibility"]={mode:{str(h):sum(r["contact_feasibility"][mode]["first_agent_block_contact_tick"] is not None and r["contact_feasibility"][mode]["first_agent_block_contact_tick"]<=h for r in rows) for h in (4,16,32)} for mode in ("anchored","recentered")}
        output[task]=group
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--progress",required=True,type=Path)
    args=parser.parse_args()
    if args.output.exists() or args.progress.exists():
        raise ValueError("choose new output and progress paths")
    reg=read(args.registration)
    if reg["schema"]!="aistheion.control-cost-diagnostic.v1" or reg["registered_unix"]>=time.time():
        raise ValueError("registration must precede execution")
    for name,expected in reg["source_sha256"].items():
        if sha(ROOT/name)!=expected:
            raise ValueError("source identity mismatch: "+name)
    for name,expected in reg["input_sha256"].items():
        if sha(ROOT/name)!=expected:
            raise ValueError("input identity mismatch: "+name)
    torch.manual_seed(reg["torch_seed"]);torch.set_num_threads(reg["threads"])
    models={};snapshots={}
    for label,path in reg["snapshots"].items():
        model,verified=load_model(ROOT/path)
        models[label]=model
        snapshots[label]={"model_safetensors_sha256":verified["files"]["model.safetensors"]["sha256"],"step":verified["step"]}
    manifest=read(ROOT/reg["case_manifest"])
    report={"status":"running","registration_sha256":sha(args.registration),
        "source_sha256":reg["source_sha256"],"started_unix":time.time(),
        "runtime":{"python":sys.version,"torch":torch.__version__,**{k:metadata.version(k) for k in ("numpy","stable-worldmodel","pymunk","pygame","opencv-python")}},
        "snapshots":snapshots,"cases":[]}
    adapter=make_pusht(horizon=32,resolution=96,action_mode="reject")
    report["native_source"]=adapter.source_evidence
    try:
        for case in manifest["cases"]:
            result=diagnose_case(adapter,case,models,reg["recipe"])
            report["cases"].append(result)
            with args.progress.open("a",encoding="utf-8") as stream:
                json.dump(result,stream,allow_nan=False);stream.write("\n")
            print(json.dumps({"task":case["task"],"case":case["pair"]["index"],"completed":len(report["cases"]),
                              "elapsed_seconds":round(time.time()-report["started_unix"],2)}),flush=True)
        report["summary"]=summarize(report["cases"],list(models))
        report["status"]="measured"
    except Exception as exc:
        report["status"]="failed";report["error"]={"type":type(exc).__name__,"message":str(exc)}
        raise
    finally:
        adapter.close()
        report["finished_unix"]=time.time()
        report["elapsed_seconds"]=report["finished_unix"]-report["started_unix"]
        save(args.output,report)


if __name__=="__main__":
    main()
