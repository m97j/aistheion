"""Register and evaluate a train-only cue-and-clock developer shortcut control."""
from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aistheion.data import (audit_manifest, file_sha256, load_episode,
    load_manifest as load_episode_manifest, _episode_path)
from aistheion.environments.po_audit import POAuditContract
from aistheion.environments.po_clock import ALGORITHM, CueClockPolicy, cue_template
from aistheion.environments.po_policy import descriptor_plan, run_policy_episode
from aistheion.environments.po_pusht import TASK_ID, make_native_adapter, render_target_cues
from aistheion.environments.pusht import SOURCE_HASHES
from aistheion.po_manifest import load_manifest, validate_episode_bindings


SOURCES = ("scripts/evaluate_po_clock.py", "src/aistheion/environments/po_clock.py",
    "src/aistheion/environments/po_policy.py", "src/aistheion/environments/po_pusht.py",
    "src/aistheion/environments/po_audit.py", "src/aistheion/environments/po_reachability.py",
    "src/aistheion/environments/pusht.py", "src/aistheion/data.py",
    "src/aistheion/po_manifest.py", "src/aistheion/contracts.py")
CASES = (("dev", "full"), ("dev", "reset_at_decision"), ("train", "full"))


def prepare(episode_path, family_path, *, free_horizon=155):
    episode_path, family_path = Path(episode_path), Path(family_path)
    audit = audit_manifest(episode_path)
    if not audit["valid"]:
        raise ValueError("episode byte/schema audit failed")
    episodes, families = load_episode_manifest(episode_path), load_manifest(family_path)
    bindings = validate_episode_bindings(families, episodes)
    if any(row["decision_tick"] != 18 or row["cue_roi"] != [0, 64, 0, 64]
           for row in families["treatments"].values()):
        raise ValueError("this registered shortcut requires decision tick18 and the existing64px cue panel")
    if type(free_horizon) is not int or free_horizon != 155:
        raise ValueError("this developer shortcut registration fixes155 free-control actions")
    if any(row["native_source_sha256"] != SOURCE_HASHES["stable_worldmodel/envs/pusht/env.py"]
           for row in families["families"]):
        raise ValueError("family native source differs from the pinned backend")
    training = [row for row in episodes["episodes"] if row["split"] == "train"]
    prototypes = []
    for row in training:
        arrays = load_episode(_episode_path(episode_path.parent, row["path"]), row["length"])
        prototypes.append({"cue": cue_template(arrays["rgb"]), "actions": arrays["actions"]})
    plan = {"schema_version": 1, "algorithm": ALGORITHM, "task_id": TASK_ID,
        "scope": "developer_shortcut_control; not a scientific world-model comparison",
        "free_horizon": 155, "decision_tick": 18, "native_deadline": 173,
        "cue_matching": "mean squared difference over3x64x64 latest nonblank prefix cue; float64 RGB/255",
        "tie_break": "first record in the stored episode manifest's train-record order",
        "features": ["latest observed cue panel", "elapsed observation tick"],
        "proprio_feature_weight": 0, "current_scene_rgb_used": False,
        "prototype_action_selection": "recorded applied action at absolute episode tick; no interpolation",
        "empty_memory_or_exhausted_prototype": "zero bounded command",
        "reset_at_decision": "forget cue and selection; no new prefix cue; zero commands",
        "prototype_split": "train", "prototype_count": len(training),
        "prototype_episode_ids_in_tie_order": [row["episode_id"] for row in training],
        "case_groups": [{"split": split, "intervention": intervention,
            "episodes": sum(row["split"] == split for row in families["episodes"])}
            for split, intervention in CASES],
        "episode_manifest_sha256": episodes["manifest_sha256"],
        "episode_manifest_file_sha256": file_sha256(episode_path),
        "family_manifest_sha256": families["manifest_sha256"],
        "family_manifest_file_sha256": file_sha256(family_path),
        "source_sha256": {name: file_sha256(ROOT / name) for name in SOURCES},
        "native_source_sha256": SOURCE_HASHES,
        "collection_status": "already-collected descriptor-bound developer corpus",
        "outcomes_seen_before_registration": False}
    if [row["episodes"] for row in plan["case_groups"]] != [4, 4, 12] or len(training) != 12:
        raise ValueError("this bounded run expects12train plus4dev episodes")
    return plan, prototypes, episodes, families, {"data_audit": audit, "bindings": bindings}


def write_exclusive(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def run(args):
    plan, prototypes, _, families, audits = prepare(args.episode_manifest, args.family_manifest)
    if args.register_only:
        write_exclusive(args.registration, {"registered_unix": time.time(), "plan": plan})
        return {"status": "registered", "case_count": 20}
    registered = json.loads(Path(args.registration).read_text(encoding="utf-8"))
    if registered.get("plan") != plan:
        raise ValueError("algorithm/source/data/case contract differs from the registered plan")
    started = time.time()
    if type(registered.get("registered_unix")) not in (int, float) or registered["registered_unix"] >= started:
        raise ValueError("a prior registration timestamp is required")
    report = {"status": "running", "algorithm": ALGORITHM, "scientific_campaign": False,
        "model_based_policy": False, "trained_model_weights": False,
        "world_model_necessity_validated": False, "registration": registered,
        "registration_file_sha256": file_sha256(args.registration),
        "started_unix": started, "audits": audits, "episodes": [],
        "runtime": {name: metadata.version(name) for name in
            ("stable-worldmodel", "gymnasium", "numpy", "pygame", "pymunk")},
        "python": sys.version, "hardware_execution": "local_native_cpu"}
    write_exclusive(args.output, report)
    adapter = None
    try:
        policy = CueClockPolicy(prototypes)
        adapter = make_native_adapter(horizon=173, resolution=224)
        report["native_source"] = adapter.source_evidence
        report["native_contract"] = adapter.contract
        by_id = {row["family_id"]: row for row in families["families"]}
        assets = {}
        for family_id, family in by_id.items():
            cues, evidence = render_target_cues(adapter, family["targets"], seed=family["family_seed"],
                identity_prefix="clock-cue-" + family_id)
            if [row["full_resolution_rgb_sha256"] for row in evidence] != family["cue_assets_sha256"]:
                raise ValueError("current cue renders differ from registered assets")
            assets[family_id] = cues
        for split, intervention in CASES:
            for descriptor in (row for row in families["episodes"] if row["split"] == split):
                family = by_id[descriptor["family_id"]]
                values = families["treatments"][descriptor["treatment"]]
                contract = POAuditContract(**{**values,
                    "cue_windows": tuple(tuple(window) for window in values["cue_windows"]),
                    "cue_roi": tuple(values["cue_roi"])})
                result = run_policy_episode(adapter, policy, family=family, descriptor=descriptor,
                    contract=contract, plan=descriptor_plan(families, descriptor),
                    cues=assets[descriptor["family_id"]], free_horizon=155,
                    intervention=intervention, episode_id=descriptor["episode_id"] + "-clock-" + intervention)
                result["selected_train_prototype_index"] = policy.selected_index
                result["selected_train_cue_pixel_mse"] = policy.selected_distance
                report["episodes"].append(result)
                print(json.dumps({"split": split, "intervention": intervention,
                    "treatment": descriptor["treatment"], "side": descriptor["side"],
                    "ending": result["final"]["ending_reason"], "free_actions": result["free_actions"]}), flush=True)
        report["metrics"] = []
        for split, intervention in CASES:
            for treatment in sorted(families["treatments"]):
                rows = [row for row in report["episodes"] if row["split"] == split
                        and row["intervention"] == intervention and row["treatment"] == treatment]
                endings = [row["final"] for row in rows]
                report["metrics"].append({"split": split, "intervention": intervention,
                    "treatment": treatment, "episodes": len(rows),
                    "successes": sum(row["success"] for row in endings),
                    "wrong_first_choices": sum(row["failure"] for row in endings),
                    "deadlines": sum(row["truncated"] for row in endings),
                    "success_rate": sum(row["success"] for row in endings) / len(rows)})
        report["status"] = "passed"
    except BaseException as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        if adapter is not None:
            adapter.close()
        report["finished_unix"] = time.time()
        report["elapsed_seconds"] = report["finished_unix"] - started
        Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("episode-manifest", "family-manifest", "registration"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    if not args.register_only and args.output is None:
        parser.error("evaluation requires a new output path")
    result = run(args)
    print(json.dumps({key: result[key] for key in ("status", "metrics", "elapsed_seconds", "case_count") if key in result}))


if __name__ == "__main__":
    main()
