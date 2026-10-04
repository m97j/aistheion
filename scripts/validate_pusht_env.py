"""Bounded native PushT reset/replay and optional learned-CEM execution checks.

Writes JSON metadata only. Invoke replay twice in separate processes to test
the declared reset-and-action-prefix scope; this is not snapshot recovery.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.environments.pusht import array_hash, make_pusht


def save_new(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)


def trajectory(adapter, *, seed, episode_id, commands=None, policy=None, options=None, records=None):
    started = time.perf_counter()
    actor, goal = adapter.reset(seed=seed, episode_id=episode_id, options=options)
    result = {"seed": seed, "episode_id": episode_id, "reset_rgb_sha256": array_hash(actor.rgb),
              "reset_proprio": actor.proprio.tolist(), "goal_rgb_sha256": goal.goal_id,
              "goal_provenance": goal.provenance, "transitions": [], "evaluator_only": [],
              "action_latency_seconds": []}
    if records is not None:
        records.append(result)
    try:
        while not adapter.ended:
            tick = time.perf_counter()
            command = commands[actor.step_id] if policy is None else policy.act(actor, goal)
            result["action_latency_seconds"].append(time.perf_counter() - tick)
            output = adapter.step(command)
            if policy is not None:
                policy.record_executed_action(output.trace["applied_command"])
            result["transitions"].append(output.trace)
            result["evaluator_only"].append(output.evaluator)
            actor = output.actor
    except Exception as exc:
        result["infrastructure_error"] = {"type": type(exc).__name__, "message": str(exc),
                                          "last_valid_control_tick": actor.step_id}
        raise
    finally:
        result["elapsed_seconds"] = time.perf_counter() - started
    result["success"] = result["evaluator_only"][-1]["success"]
    if policy is not None:
        result["policy"] = policy.evidence
    return result


def replay_signature(result):
    """Identity-independent transcript excluding timings and application labels."""
    return {"seed": result["seed"], "reset_rgb_sha256": result["reset_rgb_sha256"],
            "reset_proprio": result["reset_proprio"], "goal_rgb_sha256": result["goal_rgb_sha256"],
            "transitions": [{k: value for k, value in transition.items() if k not in {
                "episode_id", "observation_id", "next_observation_id", "final_observation_id"}}
                for transition in result["transitions"]],
            "evaluator_only": [{k: value for k, value in record.items() if k != "episode_id"}
                               for record in result["evaluator_only"]]}


def run(args):
    import numpy as np
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    report = {"status": "running", "scientific_reproduction_complete": False,
              "memory_requirement_validated": False, "writes_tensor_files": False,
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "python": sys.version, "episodes": [], "mode": args.mode}
    project = Path(__file__).resolve().parents[1]
    report["project_source_sha256"] = {str(path.relative_to(project)).replace("\\", "/"):
        hashlib.sha256(path.read_bytes()).hexdigest() for path in [Path(__file__).resolve(),
        project / "src/aistheion/environments/pusht.py",
        project / "src/aistheion/environments/lewm_cem.py"]}
    adapter = None
    try:
        adapter = make_pusht(horizon=args.steps, action_mode="upstream_unclipped" if args.mode == "lewm-cem" else "reject")
        report["contract"], report["source"] = adapter.contract, adapter.source_evidence
        report["runtime"] = {key: metadata.version(key) for key in
            ("stable-worldmodel", "gymnasium", "pygame", "pymunk", "numpy", "opencv-python")}
        if args.mode == "replay":
            commands = np.random.default_rng(args.policy_seed).uniform(-.15, .15, (args.steps, 2)).astype(np.float32)
            a = trajectory(adapter, seed=args.seed, episode_id="repeat-a", commands=commands, records=report["episodes"])
            b = trajectory(adapter, seed=args.seed, episode_id="repeat-b", commands=commands, records=report["episodes"])
            report["repeated_reset_exact"] = replay_signature(a) == replay_signature(b)
            if not report["repeated_reset_exact"]:
                raise ValueError("same-process reset/action replay differs")
            state = np.array([50., 50., 250., 250., 0., 0., 0.])
            positive = trajectory(adapter, seed=args.seed, episode_id="evaluator-positive",
                commands=np.zeros((args.steps, 2)), options={"state": state, "goal_state": state})
            report["evaluator_positive_fixture"] = positive
            if not positive["success"] or positive["transitions"][-1]["truncated"]:
                raise ValueError("privileged positive evaluator fixture failed")
            if args.compare_report:
                prior = json.loads(args.compare_report.read_text(encoding="utf-8"))
                for field in ("mode", "source", "contract", "project_source_sha256", "runtime", "python"):
                    if prior[field] != report[field]:
                        raise ValueError(f"fresh-process replay identity differs: {field}")
                if prior["status"] != "passed":
                    raise ValueError("fresh-process replay requires a passing reference report")
                report["fresh_process_replay_exact"] = replay_signature(a) == replay_signature(prior["episodes"][0])
                if not report["fresh_process_replay_exact"]:
                    raise ValueError("fresh-process reset/action replay differs")
        else:
            if args.snapshot is None or args.source_dir is None:
                raise ValueError("learned CEM requires an explicit snapshot and source directory")
            from aistheion.baselines.lewm_training import load_snapshot_for_evaluation, preprocess_author_pixels
            from aistheion.environments.lewm_cem import CEMConfig, LeWMCEMPolicy
            model, normalization, config = load_snapshot_for_evaluation(args.snapshot, args.source_dir, device=args.device)
            model.eval().requires_grad_(False)
            mean = normalization["action"]["mean"]
            scale = normalization["action"]["std_unbiased"]
            provenance = "checkpoint_training_FP32_unbiased_std; adapted from upstream evaluator StandardScaler"
            if args.eval_stats_hdf5:
                import h5py
                from sklearn.preprocessing import StandardScaler
                with h5py.File(args.eval_stats_hdf5, "r") as data:
                    values = data["action"][:]
                values = values[~np.isnan(values).any(axis=1)]
                if not np.isfinite(values).all():
                    raise ValueError("nonfinite source actions after upstream NaN exclusion")
                scaler = StandardScaler().fit(values)
                mean, scale = scaler.mean_, scaler.scale_
                provenance = "upstream_eval_StandardScaler_full_finite_action_column_population_std"
                report["evaluation_action_normalization"] = {"mean": mean.tolist(), "scale": scale.tolist(), "rows": len(values), "source": str(args.eval_stats_hdf5)}
            plan = CEMConfig(horizon=args.plan_horizon, receding_horizon=args.receding_horizon,
                             samples=args.samples, iterations=args.iterations, elites=args.elites, seed=args.policy_seed)
            policy = LeWMCEMPolicy(model, preprocess_author_pixels, mean, scale,
                                   config=plan, normalization_provenance=provenance)
            trajectory(adapter, seed=args.seed, episode_id="learned-cem", policy=policy, records=report["episodes"])
            report["checkpoint"] = str(args.snapshot)
            report["unique_parameters"] = sum(p.numel() for p in model.parameters())
            report["quality_claim"] = "short-checkpoint closed-loop plumbing only; no convergence or PO superiority claim"
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        if adapter is not None:
            adapter.close()
        save_new(args.report, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["replay", "lewm-cem"], default="replay")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--compare-report", type=Path)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--eval-stats-hdf5", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--plan-horizon", type=int, default=5)
    parser.add_argument("--receding-horizon", type=int, default=5)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--elites", type=int, default=30)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report already exists")
    if not 1 <= args.steps <= 100:
        parser.error("this bounded validation requires 1..100 environment steps")
    run(args)


if __name__ == "__main__":
    main()
