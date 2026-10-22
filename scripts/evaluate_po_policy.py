"""Evaluate an owned scratch checkpoint on registered native developer PO pairs.

This is a developer-only closed-loop diagnostic. It does not access a final test
partition, certify a strong baseline, or establish world-model necessity.
"""
from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from aistheion.data import (audit_manifest, file_sha256,
    load_manifest as load_episode_manifest, train_normalization)
from aistheion.environments.po_audit import POAuditContract
from aistheion.environments.po_policy import (INTERVENTIONS, StreamingPOPolicy,
    descriptor_plan, run_policy_episode)
from aistheion.environments.po_pusht import (TASK_ID, cue_assets, make_native_adapter)
from aistheion.environments.pusht import SOURCE_HASHES
from aistheion.models import ModelConfig, AistheionModel, unique_parameters
from aistheion.po_manifest import load_manifest, validate_episode_bindings
from aistheion.training.checkpoints import load_weights, verify_snapshot


def corpus_identity_gate(config, episode_manifest, recomputed_normalization, *, allow_foreign_corpus=False):
    """The training-corpus identity gate: a checkpoint is scored on its own training corpus unless the caller asks
    explicitly for a foreign corpus (the registered final set). A foreign corpus keeps the checkpoint's own training
    moments (the policy normalizes with them) and is recorded with both dataset hashes; it never scores a test split."""
    foreign = config.get("dataset_hash") != episode_manifest["manifest_sha256"]
    if foreign and not allow_foreign_corpus:
        raise ValueError("checkpoint was not trained on the supplied episode manifest")
    if not foreign and config.get("normalization") != recomputed_normalization:
        raise ValueError("checkpoint normalization differs from recomputed train-only moments")
    if not foreign:
        return None
    return {"training_dataset_hash": config.get("dataset_hash"), "evaluation_dataset_hash": episode_manifest["manifest_sha256"],
            "normalization": "the checkpoint's training moments (no recomputation on the foreign corpus)", "requested": True}


def prepare_checkpoint(snapshot, episode_manifest_path, family_manifest, *, free_horizon, allow_foreign_corpus=False):
    """Bind safe weights, complete episodes, reset history and train-only moments."""
    snapshot, episode_manifest_path = Path(snapshot), Path(episode_manifest_path)
    snapshot_manifest = verify_snapshot(snapshot)
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    data_audit = audit_manifest(episode_manifest_path)
    if not data_audit["valid"]:
        raise ValueError("episode manifest audit failed: " + "; ".join(data_audit["errors"]))
    episode_manifest = load_episode_manifest(episode_manifest_path)
    bindings = validate_episode_bindings(family_manifest, episode_manifest)
    if config.get("dataset_split") != "train":
        raise ValueError("checkpoint training must use the registered train partition")
    normalization = train_normalization(episode_manifest_path, episode_manifest)
    foreign_corpus = corpus_identity_gate(config, episode_manifest, normalization, allow_foreign_corpus=allow_foreign_corpus)
    bindings["foreign_corpus"] = foreign_corpus
    sequence = config.get("sequence_contract", {})
    if sequence.get("mode") != "reset_episode" or sequence.get("history_origin") != "episode_reset":
        raise ValueError("learned PO evaluation requires a reset-origin episode training contract")
    if sequence.get("previous_actions") != "zero_at_reset_then_executed_action_shift":
        raise ValueError("checkpoint previous-action convention is unsupported")
    if any(type(sequence.get(name)) is not bool for name in ("normalize_proprio", "normalize_actions")):
        raise ValueError("checkpoint must declare separate proprio/action normalization flags")
    cap = config.get("context_length")
    if type(cap) is not int or cap < 1 or cap != sequence.get("context_length"):
        raise ValueError("checkpoint history caps disagree")
    decisions = {row["decision_tick"] for row in family_manifest["treatments"].values()}
    if len(decisions) != 1 or sequence.get("prefix_steps") != next(iter(decisions)):
        raise ValueError("checkpoint prefix loss boundary differs from evaluation")
    if type(free_horizon) is not int or free_horizon < 1:
        raise ValueError("free horizon must be positive")
    if next(iter(decisions)) + free_horizon > cap:
        raise ValueError("evaluation exceeds the registered training history cap")
    model_config = ModelConfig(**config["model"])
    height = getattr(model_config, "image_height", None) or model_config.image_size
    if (height, model_config.image_size, model_config.proprio_dim, model_config.action_dim) != (288, 224, 4, 2):
        raise ValueError("native PO policy requires full 288x224 RGB, four proprio fields and two commands")
    if any(row["native_source_sha256"] != SOURCE_HASHES["stable_worldmodel/envs/pusht/env.py"]
           for row in family_manifest["families"]):
        raise ValueError("family manifest native source differs from the pinned backend")
    model = AistheionModel(model_config)
    load_weights(snapshot, model)
    longest_train_episode = max(row["length"] for row in episode_manifest["episodes"] if row["split"] == "train")
    return model, config, {"snapshot": snapshot_manifest, "data_audit": data_audit,
        "episode_bindings": bindings, "foreign_corpus": foreign_corpus,
        "normalization_recomputed_from_train": foreign_corpus is None,
        "trainer_pickle_loaded": False, "registered_history_cap_exceeded": False,
        "longest_train_episode_transitions": longest_train_episode,
        "history_extrapolation_possible": next(iter(decisions)) + free_horizon > longest_train_episode}


def aggregate(rows):
    """Keep every valid attempted episode; pair sides are not independent seeds."""
    result = {}
    for intervention in sorted({row["intervention"] for row in rows}):
        for treatment in sorted({row["treatment"] for row in rows}):
            selected = [row for row in rows if row["intervention"] == intervention and row["treatment"] == treatment]
            if not selected:
                continue
            endings = [row["final"] for row in selected]
            result[intervention + "/" + treatment] = {
                "episodes": len(selected), "pairs": len({row["pair_id"] for row in selected}),
                "successes": sum(row["success"] for row in endings),
                "wrong_first_choices": sum(row["failure"] for row in endings),
                "deadlines": sum(row["truncated"] for row in endings),
                "success_rate": sum(row["success"] for row in endings) / len(selected),
                "free_actions": sum(row["free_actions"] for row in selected)}
    return result


def run(args):
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the name before initialization; preserve partial failures.
    with output.open("x", encoding="utf-8") as handle:
        json.dump({"status": "initializing", "task_id": TASK_ID}, handle)
    started = time.time()
    report = {"status": "initializing", "task_id": TASK_ID,
        "scope": "learned_policy_developer_diagnostic", "scientific_campaign": False,
        "world_model_necessity_validated": False, "started_unix": started,
        "split": args.split, "free_horizon": args.free_horizon,
        "interventions": list(args.interventions), "episodes": [],
        "actor_inputs": ["rgb", "proprio", "previous_applied_command"],
        "history": "all_observations_since_episode_reset; no window cropping",
        "visible_latest_cue": "explicit visual oracle intervention; not a normal PO arm"}
    adapter = None
    try:
        torch.set_num_threads(args.threads)
        family_manifest = load_manifest(args.family_manifest)
        if args.split not in {"train", "dev"}:
            raise ValueError("this developer evaluator must not access a final test partition")
        rows = [row for row in family_manifest["episodes"] if row["split"] == args.split]
        if not rows:
            raise ValueError("requested developer partition has no registered episodes")
        model, config, bindings = prepare_checkpoint(args.snapshot, args.episode_manifest,
            family_manifest, free_horizon=args.free_horizon, allow_foreign_corpus=args.allow_foreign_corpus)
        sequence = config["sequence_contract"]
        policy = StreamingPOPolicy(model, normalization=config["normalization"],
            normalize_proprio=sequence["normalize_proprio"],
            normalize_actions=sequence["normalize_actions"], device=args.device, execution=args.execution)
        report.update(status="running", bindings=bindings, execution=args.execution, policy_chunk=int(getattr(model.config, "policy_chunk", 1)),
            family_manifest_sha256=family_manifest["manifest_sha256"],
            model_parameters=unique_parameters(model), checkpoint_step=bindings["snapshot"]["step"],
            policy_optimization_weight=config.get("policy_weight"), sequence_contract=sequence,
            checkpoint_config_sha256=file_sha256(Path(args.snapshot) / "config.json"),
            runtime={name: metadata.version(name) for name in
                     ("torch", "stable-worldmodel", "gymnasium", "numpy", "pygame", "pymunk")},
            python=sys.version, inference_device=args.device,
            inference_precision="fp32", source_sha256={str(path): file_sha256(path) for path in
                (Path(__file__), Path(__file__).resolve().parents[1] / "src/aistheion/environments/po_policy.py")})
        family_by_id = {row["family_id"]: row for row in family_manifest["families"]}
        decision_tick = sequence["prefix_steps"]
        adapter = make_native_adapter(horizon=decision_tick + args.free_horizon, resolution=224)
        report["native_source"] = adapter.source_evidence
        report["native_contract"] = adapter.contract
        assets = {}
        for family_id in sorted({row["family_id"] for row in rows}):
            family = family_by_id[family_id]
            cues, evidence = cue_assets(adapter, family["targets"], seed=family["family_seed"],
                identity_prefix="learned-eval-" + family_id, cue_code=family_manifest.get("cue_code", "target_render"))
            if [row["full_resolution_rgb_sha256"] for row in evidence] != family["cue_assets_sha256"]:
                raise ValueError("current cue renders differ from registered family assets")
            assets[family_id] = cues
        for intervention in args.interventions:
            for descriptor in rows:
                family = family_by_id[descriptor["family_id"]]
                values = family_manifest["treatments"][descriptor["treatment"]]
                contract = POAuditContract(**{**values,
                    "cue_windows": tuple(tuple(window) for window in values["cue_windows"]),
                    "cue_roi": tuple(values["cue_roi"])})
                result = run_policy_episode(adapter, policy, family=family, descriptor=descriptor,
                    contract=contract, plan=descriptor_plan(family_manifest, descriptor),
                    cues=assets[descriptor["family_id"]], free_horizon=args.free_horizon,
                    intervention=intervention, episode_id=descriptor["episode_id"] + "-" + intervention)
                report["episodes"].append(result)
                print(json.dumps({"intervention": intervention, "treatment": descriptor["treatment"],
                    "side": descriptor["side"], "ending": result["final"]["ending_reason"],
                    "free_actions": result["free_actions"]}), flush=True)
        report.update(status="passed", metrics=aggregate(report["episodes"]))
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        if adapter is not None:
            adapter.close()
        report["elapsed_seconds"] = time.time() - started
        report["finished_unix"] = time.time()
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("snapshot", "episode-manifest", "family-manifest", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--split", choices=("train", "dev"), default="dev")
    parser.add_argument("--free-horizon", type=int, default=174)
    parser.add_argument("--interventions", nargs="+", choices=INTERVENTIONS, default=["full", "reset_at_decision"])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--execution", choices=("first", "ensemble"), default="first", help="amendment A6: a chunked head executes its first action or the temporal ensemble of the stored chunks")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--allow-foreign-corpus", action="store_true",
                        help="score a checkpoint on a corpus it was not trained on (the registered final set); recorded in the report")
    args = parser.parse_args()
    if args.threads < 1 or len(args.interventions) != len(set(args.interventions)):
        parser.error("threads must be positive and interventions unique")
    report = run(args)
    print(json.dumps({"status": report["status"], "metrics": report["metrics"],
                      "elapsed_seconds": report["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
