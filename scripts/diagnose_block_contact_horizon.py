"""Preregistered CPU diagnostic of the block-goal planner's reach, contact coverage and cost ranking.

For every registered block-goal case, a common candidate bank (hold, eight compass targets, seeded random
sequences) is built under each registered configuration (imagination horizon x target parameterization:
anchored, the registered form whose reach is the radius; chained, cumulative targets whose reach is radius x H),
extended with the planner's own best sequence under the head-space block cost and under the whole-latent cost for
each checkpoint, and every sequence is replayed natively from the identical reset. The diagnostic records, per
candidate, agent-block contact, block displacement and block distance to the goal, and per checkpoint the predicted
head-space block cost (the rolled block head on the imagined terminal belief against the embedding block head on the
goal embedding) and the realized head-space block cost (the embedding block head on the encoded actual terminal
frame), with rank correlations on the full common bank and on its moving subset. Privileged state is confined to
native replay and scoring; learned CEM sees only the goal image, RGB / proprioception and action history. No
training, no GPU, no scientific gate.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aistheion.control.cost_diagnostics import candidate_bank, command_to_absolute_target, rank_correlation, relative_cem_plan, target_coordinates, AgentBlockContacts  # noqa: E402
from aistheion.control.latent_mpc import encode_goal, head_space_errors, head_space_goal, imagine_latent  # noqa: E402
from aistheion.environments.pusht import array_hash, make_pusht  # noqa: E402

_spec = importlib.util.spec_from_file_location("diagnose_control_costs", ROOT / "scripts/diagnose_control_costs.py")
_dcc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_dcc)
sha, read, save, load_model, encode_frames, reset_belief, restore = _dcc.sha, _dcc.read, _dcc.save, _dcc.load_model, _dcc.encode_frames, _dcc.reset_belief, _dcc.restore
MOVING_CANVAS_UNITS = 5.0


def replay(adapter, pair, targets, episode_id, expected_start):
    """Execute frozen absolute targets natively; a target outside the action contract marks the candidate infeasible
    (recorded, not raised) and stops its execution there."""
    actor, goal, initial, deviation = restore(adapter, pair, episode_id)
    if array_hash(actor.rgb) != expected_start["rgb_sha256"] or not np.array_equal(initial, expected_start["state"]):
        raise ValueError("candidate reset differs from its registered comparison start")
    contacts = AgentBlockContacts(adapter.env)
    executed, infeasible = [], False
    for target in targets:
        if adapter.ended:
            break
        try:
            command = command_to_absolute_target(target, actor.proprio[:2])
        except ValueError:
            infeasible = True
            break
        out = adapter.step(command)
        executed.append(np.array(out.trace["PD_target_canvas_xy"], dtype=np.float32) / 256 - 1)
        actor = out.actor
    state = np.array(adapter.env._get_obs(), dtype=np.float64)
    return {"frame": np.array(actor.rgb, copy=True), "state": state, "steps": len(executed), "contacts": contacts.count,
            "ended": adapter.ended, "infeasible": infeasible, "actions": np.asarray(executed, dtype=np.float32), "reset_deviation": deviation}


@torch.no_grad()
def diagnose_case(adapter, case, models, recipe):
    pair = case["pair"]; identity = f"block-{pair['index']}"
    actor, goal, actual, deviation = restore(adapter, pair, identity + "-initial")
    if deviation > 1:
        raise ValueError("initial reset exceeds one-unit registration tolerance")
    start = {"rgb_sha256": array_hash(actor.rgb), "state": actual}
    goal_state = np.array(pair["goal_state"]); block0 = actual[2:4]
    hold_distance = float(np.linalg.norm(block0 - goal_state[2:4]))
    beliefs = {k: reset_belief(m, actor) for k, m in models.items()}
    goals = {k: encode_goal(m, goal.rgb) for k, m in models.items()}
    goal_heads = {k: head_space_goal(m, goals[k]) for k, m in models.items()}
    result = {"index": pair["index"], "seed": pair["seed"], "start_state": actual.tolist(), "start_rgb_sha256": start["rgb_sha256"], "goal_rgb_sha256": array_hash(goal.rgb),
              "initial_reset_deviation": deviation, "agent_block_distance_at_reset": float(np.linalg.norm(actual[:2] - block0)), "hold_block_distance": hold_distance, "configurations": {}}
    for cfg in recipe["configurations"]:
        horizon, chained = cfg["horizon"], cfg["chained"]; key = cfg["name"]
        names, relative = candidate_bank(seed=recipe["candidate_seed"] + 10000 + pair["index"] + 100000 * horizon + (1000000 if chained else 0), horizon=horizon, random_count=recipe["random_candidates"])
        common_count = len(names); plans = {}
        for label, model in models.items():
            for cost in ("heads", "latent"):
                kwargs = dict(goal_heads=goal_heads[label], head_terms=("block",)) if cost == "heads" else {}
                plan = relative_cem_plan(model, beliefs[label], goals[label], actor.proprio[:2], seed=case["policy_seed"] + pair["index"] * 1000, horizon=horizon, chained=chained, **recipe["cem"], **kwargs)
                plans[(label, cost)] = {"total_cost": plan["total_cost"], "goal_cost": plan["goal_cost"], "bank_index": len(names)}
                names.append(f"cem_{cost}_{label}"); relative = np.concatenate((relative, plan["relative"][None]), axis=0)
        targets, requested = target_coordinates(actor.proprio[:2], relative, recipe["cem"]["radius"], chained=chained)
        outcomes = []
        for index, target in enumerate(targets):
            outcome = replay(adapter, pair, target, f"{identity}-{key}-candidate-{index}", start)
            count = outcome["steps"]
            if count and float(np.max(np.abs(outcome["actions"] - requested[index, :count].numpy()))) > 2e-6:
                raise ValueError("native replay used a different absolute-target sequence")
            outcomes.append(outcome)
        end = np.stack([o["state"] for o in outcomes])
        complete = np.array([o["steps"] == horizon and not o["infeasible"] for o in outcomes])
        physical = np.linalg.norm(end[:, 2:4] - goal_state[2:4], axis=1)
        displacement = np.linalg.norm(end[:, 2:4] - block0, axis=1)
        contact = np.array([o["contacts"] for o in outcomes])
        moving = displacement > MOVING_CANVAS_UNITS
        penalty = recipe["cem"]["action_penalty"] * np.mean(relative ** 2, axis=(1, 2))
        frames = np.stack([o["frame"] for o in outcomes])
        rows = [{"name": names[i], "steps": o["steps"], "completed": bool(complete[i]), "infeasible": o["infeasible"], "contact_points": int(contact[i]), "block_displacement": float(displacement[i]),
                 "block_distance_to_goal": float(physical[i]), "agent_final": end[i, :2].tolist(), "rgb_sha256": array_hash(o["frame"])} for i, o in enumerate(outcomes)]
        common = np.flatnonzero(complete[:common_count]); moving_common = np.flatnonzero(complete[:common_count] & moving[:common_count])
        best_common = float(physical[common].min()) if len(common) else None
        scores = {}
        for label, model in models.items():
            rollout = imagine_latent(model, beliefs[label].expand(len(names), -1), requested)
            pred = head_space_errors(model, rollout["belief"], goal_heads[label], ("block",))[:, -1].numpy()
            realized_heads = head_space_goal(model, encode_frames(model, frames))
            real = (realized_heads["block"] - goal_heads[label]["block"]).square().mean(-1).numpy()
            pred_latent = (rollout["latent"][:, -1] - goals[label]).square().mean(-1).numpy()
            predicted_block_xy = (model.block_head(rollout["belief"][:, -1]).numpy() + 1) * 256
            block_rms = float(np.sqrt(np.mean(np.sum((predicted_block_xy[common] - end[common, 2:4]) ** 2, axis=1)))) if len(common) else None

            def ranking(idx):
                if len(idx) < 3:
                    return None
                choice = idx[int(np.argmin(pred[idx] + penalty[idx]))]
                return {"n": int(len(idx)), "predicted_to_physical_spearman": rank_correlation(pred[idx], physical[idx]), "realized_to_physical_spearman": rank_correlation(real[idx], physical[idx]),
                        "predicted_to_realized_spearman": rank_correlation(pred[idx], real[idx]), "latent_predicted_to_physical_spearman": rank_correlation(pred_latent[idx], physical[idx]),
                        "predicted_choice_regret": float(physical[choice] - physical[idx].min()), "predicted_choice_minus_hold": float(physical[choice] - hold_distance)}
            own = {}
            for cost in ("heads", "latent"):
                idx = plans[(label, cost)]["bank_index"]
                own[cost] = {"index": idx, "completed": bool(complete[idx]), "infeasible": outcomes[idx]["infeasible"], "contact_points": int(contact[idx]), "block_displacement": float(displacement[idx]),
                             "block_distance_to_goal": float(physical[idx]), "minus_hold": float(physical[idx] - hold_distance), "search_recorded_goal_cost": plans[(label, cost)]["goal_cost"],
                             "replay_predicted_goal_cost": float(pred[idx] if cost == "heads" else pred_latent[idx])}
                if abs(own[cost]["replay_predicted_goal_cost"] - plans[(label, cost)]["goal_cost"]) > 1e-5:
                    raise ValueError("CEM replay scoring differs from its search cost")
            scores[label] = {"predicted_head_block_cost": pred.tolist(), "realized_head_block_cost": real.tolist(), "predicted_latent_cost": pred_latent.tolist(),
                             "block_head_prediction_rms_canvas": block_rms, "common_bank_ranking": ranking(common), "moving_common_ranking": ranking(moving_common), "own_cem": own}
        result["configurations"][key] = {"horizon": horizon, "chained": chained, "common_candidate_count": common_count, "complete_common": int(complete[:common_count].sum()), "infeasible_common": int(sum(o["infeasible"] for o in outcomes[:common_count])),
                                         "contact_common_fraction": float(np.mean(contact[:common_count] > 0)), "moving_common_fraction": float(np.mean(moving[:common_count])), "any_contact": bool((contact[:common_count] > 0).any()),
                                         "best_common_block_distance": best_common, "bank_improvable": bool(best_common is not None and best_common <= hold_distance - 3.0), "candidates": rows, "scores": scores}
    return result


def summarize(cases, labels, recipe):
    def stat(values):
        valid = [float(x) for x in values if x is not None]
        return {"n": len(valid), "mean": float(np.mean(valid)) if valid else None, "median": float(np.median(valid)) if valid else None}
    out = {"cases": len(cases), "agent_block_distance_at_reset": stat([c["agent_block_distance_at_reset"] for c in cases]), "configurations": {}}
    for cfg in recipe["configurations"]:
        key = cfg["name"]; rows = [c["configurations"][key] for c in cases]
        group = {"horizon": cfg["horizon"], "chained": cfg["chained"], "cases_with_any_contact": sum(r["any_contact"] for r in rows), "cases_bank_improvable": sum(r["bank_improvable"] for r in rows),
                 "contact_common_fraction": stat([r["contact_common_fraction"] for r in rows]), "moving_common_fraction": stat([r["moving_common_fraction"] for r in rows]),
                 "infeasible_common_total": sum(r["infeasible_common"] for r in rows), "incomplete_common_total": sum(r["common_candidate_count"] - r["complete_common"] for r in rows), "models": {}}
        for label in labels:
            items = [r["scores"][label] for r in rows]
            common = [x["common_bank_ranking"] for x in items if x["common_bank_ranking"]]; moving = [x["moving_common_ranking"] for x in items if x["moving_common_ranking"]]
            model = {"block_head_prediction_rms_canvas": stat([x["block_head_prediction_rms_canvas"] for x in items]),
                     "common_bank": {"cases": len(common), "predicted_to_physical": stat([x["predicted_to_physical_spearman"] for x in common]), "realized_to_physical": stat([x["realized_to_physical_spearman"] for x in common]),
                                     "predicted_to_realized": stat([x["predicted_to_realized_spearman"] for x in common]), "latent_predicted_to_physical": stat([x["latent_predicted_to_physical_spearman"] for x in common]),
                                     "predicted_choice_regret": stat([x["predicted_choice_regret"] for x in common]), "predicted_choice_minus_hold": stat([x["predicted_choice_minus_hold"] for x in common])},
                     "moving_subset": {"cases": len(moving), "predicted_to_physical": stat([x["predicted_to_physical_spearman"] for x in moving]), "realized_to_physical": stat([x["realized_to_physical_spearman"] for x in moving]),
                                       "predicted_to_realized": stat([x["predicted_to_realized_spearman"] for x in moving]), "latent_predicted_to_physical": stat([x["latent_predicted_to_physical_spearman"] for x in moving]),
                                       "predicted_choice_regret": stat([x["predicted_choice_regret"] for x in moving]), "predicted_choice_minus_hold": stat([x["predicted_choice_minus_hold"] for x in moving])}}
            for cost in ("heads", "latent"):
                own = [x["own_cem"][cost] for x in items]
                model[f"own_cem_{cost}"] = {"minus_hold": stat([o["minus_hold"] for o in own]), "contact_cases": sum(o["contact_points"] > 0 for o in own), "moving_cases": sum(o["block_displacement"] > MOVING_CANVAS_UNITS for o in own),
                                            "infeasible_cases": sum(o["infeasible"] for o in own), "improved_by_3_cases": sum(o["minus_hold"] <= -3.0 for o in own), "worsened_by_3_cases": sum(o["minus_hold"] >= 3.0 for o in own)}
            group["models"][label] = model
        out["configurations"][key] = group
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--progress", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.progress.exists():
        raise ValueError("choose new output and progress paths")
    reg = read(args.registration)
    if reg["schema"] != "aistheion.block-contact-horizon.v1" or reg["registered_unix"] >= time.time():
        raise ValueError("registration must precede execution")
    for name, expected in reg["source_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("source identity mismatch: " + name)
    for name, expected in reg["input_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("input identity mismatch: " + name)
    torch.manual_seed(reg["torch_seed"]); torch.set_num_threads(reg["threads"])
    models, snapshots = {}, {}
    for label, path in reg["snapshots"].items():
        model, verified = load_model(ROOT / path)
        if not getattr(model.config, "block_head", False) or not getattr(model.config, "embedding_proprio_head", False):
            raise ValueError("the head-space diagnostic requires the block and embedding heads")
        models[label] = model
        snapshots[label] = {"model_safetensors_sha256": verified["files"]["model.safetensors"]["sha256"], "step": verified["step"]}
    manifest = read(ROOT / reg["case_manifest"])
    cases = [c for c in manifest["cases"] if c["task"] == "block"]
    report = {"status": "running", "registration_sha256": sha(args.registration), "source_sha256": reg["source_sha256"], "started_unix": time.time(),
              "runtime": {"python": sys.version, "torch": torch.__version__, **{k: metadata.version(k) for k in ("numpy", "stable-worldmodel", "pymunk", "pygame", "opencv-python")}},
              "snapshots": snapshots, "recipe": reg["recipe"], "cases": []}
    adapter = make_pusht(horizon=32, resolution=96, action_mode="reject")
    report["native_source"] = adapter.source_evidence
    try:
        for case in cases:
            result = diagnose_case(adapter, case, models, reg["recipe"])
            report["cases"].append(result)
            with args.progress.open("a", encoding="utf-8") as stream:
                json.dump(result, stream, allow_nan=False); stream.write("\n")
            print(json.dumps({"case": case["pair"]["index"], "completed": len(report["cases"]), "contact": {k: v["any_contact"] for k, v in result["configurations"].items()}, "elapsed_seconds": round(time.time() - report["started_unix"], 1)}), flush=True)
        report["summary"] = summarize(report["cases"], list(models), reg["recipe"])
        report["status"] = "measured"
    except Exception as exc:
        report["status"] = "failed"; report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        adapter.close()
        report["finished_unix"] = time.time()
        report["elapsed_seconds"] = report["finished_unix"] - report["started_unix"]
        save(args.output, report)


if __name__ == "__main__":
    main()
