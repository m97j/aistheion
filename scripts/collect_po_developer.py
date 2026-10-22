"""Collect registered native PO developer episodes with a scripted route teacher.

This is engineering data collection, not learned policy or memory evidence.
Model arrays contain only the existing episode allowlist; privileged state and
route/cue identities stay in separate evaluator metadata.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.data import (
    ARRAY_KEYS, SCHEMA_VERSION, audit_manifest, file_sha256, load_episode,
    train_normalization, write_manifest as write_episode_manifest,
)
from aistheion.environments.po_audit import POAuditContract, audit_pair, model_packet
from aistheion.environments.po_pusht import (
    INDEX_SYMBOL_CORRESPONDENCE, INDEX_SYMBOL_VERSION, TASK_ID, FirstChoiceEvaluator, collect_prefix,
    compose_cue_panel, cue_assets, make_native_adapter, reconcile_first_choice_ending, replay_signature,
)
from aistheion.environments.po_reachability import (
    FAMILY_RECIPE, NEUTRAL_GOAL, canonical_hash, validate_constructed_family,
)
from aistheion.environments.pusht import SOURCE_HASHES, SWM_VERSION
from aistheion.po_manifest import (
    load_manifest, train_statistics_plan, validate_episode_bindings, validate_manifest,
)


PRODUCER = "src/aistheion/environments/po_reachability.py"
SOURCE_FILES = ("scripts/validate_po_reachability.py", PRODUCER,
    "src/aistheion/environments/po_pusht.py", "src/aistheion/environments/po_audit.py",
    "src/aistheion/environments/pusht.py", "src/aistheion/contracts.py")
RUNTIME_PACKAGES = ("stable-worldmodel", "gymnasium", "pygame", "pymunk", "numpy", "opencv-python")


def source_identity():
    root = Path(__file__).resolve().parents[1]
    return {name: file_sha256(root / name) for name in SOURCE_FILES}


def runtime_identity():
    return {name: metadata.version(name) for name in RUNTIME_PACKAGES}


def _contract(value):
    return POAuditContract(**{**value, "cue_windows": tuple(tuple(x) for x in value["cue_windows"]),
                              "cue_roi": tuple(value["cue_roi"])})


def validate_inputs(manifest, construction, validation, *, construction_file_sha256):
    """Fail before creating outputs if physical witnesses or provenance differ."""
    manifest = validate_manifest(manifest)
    current_source, current_runtime = source_identity(), runtime_identity()
    for report, mode in ((construction, "construct"), (validation, "validate")):
        if report.get("status") != "passed" or report.get("mode") != mode:
            raise ValueError("collector requires passing construction and validation reports")
        if report.get("task_id") != TASK_ID or report.get("family_recipe") != FAMILY_RECIPE:
            raise ValueError("physical witness task identity mismatch")
        if report.get("source_sha256") != current_source:
            raise ValueError("physical witness source differs from the current producer")
        if report.get("runtime") != current_runtime or report.get("python") != sys.version:
            raise ValueError("physical witness execution environment differs")
        native = report.get("native_source", {})
        if (native.get("package") != "stable-worldmodel" or native.get("version") != SWM_VERSION
                or native.get("verified_source_sha256") != SOURCE_HASHES):
            raise ValueError("physical witness native source pin mismatch")
    for key in ("config", "native_source", "native_contract"):
        if construction.get(key) != validation.get(key):
            raise ValueError(f"construction and validation differ: {key}")
    cue_code = manifest.get("cue_code", "target_render")
    if construction.get("config", {}).get("cue_code", "target_render") != cue_code:
        raise ValueError("physical witness cue code differs from the family manifest")
    if validation.get("construction_file_sha256") != construction_file_sha256:
        raise ValueError("validation is not bound to the exact construction file")
    for flag in ("native_correct_and_wrong_endings_validated", "physical_script_reachability_validated"):
        if validation.get(flag) is not True:
            raise ValueError("native physical scoring/reachability gate is missing")
    if validation.get("fresh_process_replay_exact") is not True:
        raise ValueError("collector requires a passing fresh-process physical replay")
    if validation.get("replay_signature_sha256") != replay_signature(validation.get("families", [])):
        raise ValueError("validation replay signature differs from its physical payload")
    if manifest["split_policy"]["component_counts"]["test"] != 0:
        raise ValueError("this developer collector must not access a test partition")
    if not set(manifest["treatments"]) or not set(manifest["treatments"]) <= {"retained", "conflict", "reveal"}:
        raise ValueError("this collector supports the validated retained / conflict / reveal treatments")
    indexed = {}
    validation_rows = validation.get("families", [])
    if len({row.get("family_index") for row in validation_rows}) != len(validation_rows):
        raise ValueError("duplicate validation family index")
    for family in manifest["families"]:
        if family["native_source_sha256"] != SOURCE_HASHES["stable_worldmodel/envs/pusht/env.py"]:
            raise ValueError("family native source pin differs")
        if family["producer_sha256"] != canonical_hash(current_source):
            raise ValueError("family producer source pin differs")
        matches = [row for row in construction.get("families", [])
                   if row.get("construction", {}).get("recipe", {}).get("initial_state") == family["initial_state"]
                   and row.get("construction", {}).get("targets") == family["targets"]]
        if len(matches) != 1 or matches[0].get("status") != "passed":
            raise ValueError("family needs exactly one passing physical initial/ordered-target match")
        row = matches[0]
        witness = row["construction"]
        validate_constructed_family(witness, expected_recipe=witness["recipe"], expected_seed=family["family_seed"])
        if witness.get("target_sha256") != canonical_hash(family["targets"]):
            raise ValueError("family target identity differs from construction")
        rows = [value for value in validation_rows if value["family_index"] == row["family_index"]]
        if len(rows) != 1 or rows[0].get("status") != "passed":
            raise ValueError("family needs exactly one passing validation match")
        checked = rows[0]
        if checked.get("target_sha256") != witness["target_sha256"]:
            raise ValueError("validation target identity differs")
        conditions = checked.get("conditions", [])
        if len(conditions) != len(manifest["treatments"]) or {value.get("condition") for value in conditions} != set(manifest["treatments"]):
            raise ValueError("each family requires every registered cue treatment validated")
        for condition in conditions:
            name = condition["condition"]
            # The manifest omits reveal_at_decision when False while the witness carries asdict(contract); compare contracts.
            if _contract(condition.get("contract") or {}) != _contract(manifest["treatments"][name]):
                raise ValueError("descriptor treatment differs from the physical witness")
            if condition.get("plan", {}).get("family_seed") != family["family_seed"]:
                raise ValueError("physical family seed differs")
            if condition.get("family_target_sha256") != witness["target_sha256"]:
                raise ValueError("condition target identity differs")
            for flag in ("native_correct_and_wrong_endings_validated", "physical_script_reachability_validated"):
                if condition.get(flag) is not True:
                    raise ValueError("condition physical gate did not pass")
            cue_evidence = condition.get("cue_evidence", [])
            if len(cue_evidence) != 2:
                raise ValueError("missing ordered cue evidence")
            for target, cue, cue_hash in zip(family["targets"], cue_evidence, family["cue_assets_sha256"]):
                if cue.get("requested_state") != target or cue.get("rendered_state") != target or cue.get("full_resolution_rgb_sha256") != cue_hash:
                    raise ValueError("family cue asset or target correspondence differs")
                if cue_code == "target_render":
                    if cue.get("native_goal_asset_sha256") != cue_hash or cue.get("target_correspondence") != "exact_native_reset_state_and_render":
                        raise ValueError("family cue asset or target correspondence differs")
                elif (cue.get("cue_code") != INDEX_SYMBOL_VERSION or cue.get("target_correspondence") != INDEX_SYMBOL_CORRESPONDENCE
                        or cue.get("native_goal_asset_sha256") != cue.get("native_target_render_sha256")):
                    raise ValueError("family cue asset or index-symbol correspondence differs")
            trials = condition.get("trials", [])
            if len(trials) != 4 or {(trial.get("route_index"), trial.get("side")) for trial in trials} != {(0, 0), (0, 1), (1, 0), (1, 1)}:
                raise ValueError("condition needs every route/side physical trial")
            for trial in trials:
                reset = trial.get("reset_evidence", {})
                if (trial.get("status") != "passed" or reset.get("mode") != "common_neutral_reset_then_goal_assignment"
                        or reset.get("assignment_invariance_checked") is not True):
                    raise ValueError("physical trial requires the validated common neutral reset")
                commands = [record.get("applied_command") for record in trial.get("prefix_records", [])]
                if commands != family["prefix_commands"]:
                    raise ValueError("registered prefix differs from physical validation")
        indexed[family["family_id"]] = {"family_index": row["family_index"], "witness": witness}
    return indexed


@dataclass(frozen=True)
class ExplicitDescriptorPlan:
    """Structural prefix-audit input; cue_seed=None explicitly means no RNG draw.

    pair_index retains the matched construction index only. Neither it nor the
    historical diagnostic seed rule is used to derive cue assignments here.
    """
    pair_index: int
    family_seed: int
    cue_seed: None
    cue_values: tuple[tuple[int, ...], tuple[int, ...]]
    assignment_policy: str
    pair_id: str
    manifest_sha256: str
    descriptor_sha256: tuple[str, str]


def descriptor_plan(manifest, pair_id, *, construction_index):
    manifest = validate_manifest(manifest)
    rows = sorted((row for row in manifest["episodes"] if row["pair_id"] == pair_id), key=lambda row: row["side"])
    if len(rows) != 2 or [row["side"] for row in rows] != [0, 1]:
        raise ValueError("explicit descriptor plan requires one complete registered pair")
    family = next(row for row in manifest["families"] if row["family_id"] == rows[0]["family_id"])
    return ExplicitDescriptorPlan(construction_index, family["family_seed"], None,
        tuple(tuple(row["cue_values"]) for row in rows), manifest["cue_assignment_policy"], pair_id,
        manifest["manifest_sha256"], tuple(row["record_sha256"] for row in rows))


def episode_arrays(packets, commands, endings):
    """Copy only the existing learner array contract; reject nonblank goal input."""
    if len(packets) != len(commands) + 1 or len(endings) != len(commands):
        raise ValueError("episode observations, commands and endings are misaligned")
    for packet in packets:
        if np.asarray(packet["rgb"]).shape != (3, 288, 224) or np.asarray(packet["rgb"]).dtype != np.uint8:
            raise ValueError("collector preserves native RGB plus panel at 3x288x224")
        if np.asarray(packet["goal_rgb"]).shape != (3, 288, 224) or np.asarray(packet["goal_rgb"]).any():
            raise ValueError("persistent model goal channel must remain blank")
    arrays = {"rgb": np.stack([packet["rgb"] for packet in packets]),
              "proprio": np.asarray([packet["proprio"] for packet in packets], dtype=np.float32),
              "actions": np.asarray(commands, dtype=np.float32),
              "timestamps": np.asarray([packet["timestamp"] for packet in packets], dtype=np.float64),
              "terminated": np.asarray([row["terminated"] for row in endings], dtype=np.bool_),
              "truncated": np.asarray([row["truncated"] for row in endings], dtype=np.bool_)}
    if set(arrays) != set(ARRAY_KEYS) or not np.isfinite(arrays["proprio"]).all() or not np.isfinite(arrays["actions"]).all():
        raise ValueError("episode arrays violate the finite learner allowlist")
    if arrays["actions"].ndim != 2 or arrays["actions"].shape[1] != 2 or np.any(abs(arrays["actions"]) > 1):
        raise ValueError("episode commands violate the bounded native action contract")
    if arrays["proprio"].shape != (len(packets), 4):
        raise ValueError("episode proprioception must contain four permitted values")
    if (not np.isfinite(arrays["timestamps"]).all() or np.any(np.diff(arrays["timestamps"]) <= 0)
            or np.any(arrays["terminated"][:-1]) or np.any(arrays["truncated"])
            or not arrays["terminated"][-1]):
        raise ValueError("teacher episodes require aligned clocks and a final successful termination")
    return arrays


def collect_episode(adapter, family, descriptor, *, contract, plan, cues, witness):
    frames, prefix_records = collect_prefix(adapter, initial_state=family["initial_state"],
        targets=family["targets"], cues=cues, contract=contract, plan=plan, side=descriptor["side"],
        episode_id=descriptor["episode_id"], commands=family["prefix_commands"], neutral_goal_state=NEUTRAL_GOAL)
    reset = adapter.po_reset_evidence
    if reset["mode"] != "common_neutral_reset_then_goal_assignment" or not reset["assignment_invariance_checked"]:
        raise ValueError("collector requires the common neutral reset mode")
    packets = [frame.actor for frame in frames]
    commands = [record["applied_command"] for record in prefix_records]
    endings = [{"terminated": False, "truncated": False} for _ in commands]
    route = witness["commands"][descriptor["required_target"]]
    # Task amendment A5: the executed route carries the teacher's noise; the clean command is the recorded label.
    labels = witness["labels"][descriptor["required_target"]] if witness.get("labels") is not None else None
    if labels is not None and len(labels) != len(route):
        raise ValueError("clean labels must align with the executed route")
    scorer = FirstChoiceEvaluator(family["targets"], required_target=descriptor["required_target"],
                                  decision_tick=contract.decision_tick, free_horizon=len(route))
    free_records = []
    for tick, command in enumerate(route):
        output = adapter.step(command)
        scored = scorer.score(output.evaluator["state"], control_tick=output.actor.step_id)
        reconcile_first_choice_ending(output, scored)
        commands.append(output.trace["applied_command"] if labels is None else labels[tick])
        endings.append(scored)
        packets.append(model_packet(output.actor, rendered_rgb=compose_cue_panel(output.actor.rgb, None,
            panel_height=64), previous_action=np.asarray(output.trace["applied_command"], dtype=np.float32)))
        free_records.append({"native_transition": output.trace, "native_evaluator": output.evaluator,
                             "task_evaluator": scored})
        if scorer.ended:
            adapter.ended = True
            break
    if not free_records or not free_records[-1]["task_evaluator"]["success"]:
        raise ValueError("registered scripted teacher failed its required first-choice target")
    audit = {"descriptor": descriptor, "explicit_plan": asdict(plan), "reset_evidence": reset,
             "prefix_transitions": prefix_records, "free_records": free_records,
             "teacher": "evaluator_selected_recorded_correct_route" if labels is None else "evaluator_selected_recorded_correct_route_noisy_execution_clean_labels", "trained_policy": False,
             "memory_requirement_validated": False}
    return episode_arrays(packets, commands, endings), frames, audit


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def run(args):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    manifest = load_manifest(args.family_manifest)
    construction = json.loads(args.construction.read_text(encoding="utf-8"))
    validation = json.loads(args.validation.read_text(encoding="utf-8"))
    matched = validate_inputs(manifest, construction, validation,
                              construction_file_sha256=file_sha256(args.construction))
    expected_counts = {"train": args.expect_train, "dev": args.expect_dev, "test": 0}
    per_family = 2 * len(manifest["treatments"])
    if len(manifest["families"]) != args.expect_families or len(manifest["episodes"]) != per_family * args.expect_families:
        raise ValueError("this registered collection requires the registered family count with two descriptors per treatment each")
    if manifest["split_policy"]["component_counts"] != expected_counts:
        raise ValueError("this registered collection requires the registered train / developer component counts")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "episodes").mkdir()
    (output_dir / "evaluator").mkdir()
    report = {"status": "running", "started_unix": time.time(), "task_id": TASK_ID,
              "teacher": "evaluator_selected_recorded_correct_route", "trained_policy": False,
              "memory_requirement_validated": False, "scientific_holdout": False,
              "inputs": {"family_manifest_file_sha256": file_sha256(args.family_manifest),
                         "construction_file_sha256": file_sha256(args.construction),
                         "validation_file_sha256": file_sha256(args.validation)},
              "source_sha256": {**source_identity(), **{name: file_sha256(Path(__file__).resolve().parents[1] / name)
                  for name in ("scripts/collect_po_developer.py", "src/aistheion/po_manifest.py", "src/aistheion/data.py")}},
              "cue_code": manifest.get("cue_code", "target_render"),
              "runtime": runtime_identity(), "python": sys.version, "episodes": [], "pairs": []}
    adapter = None
    try:
        adapter = make_native_adapter(horizon=500, resolution=224)
        if adapter.source_evidence != construction["native_source"] or adapter.contract != construction["native_contract"]:
            raise ValueError("live native environment differs from the witnessed contract")
        report.update(native_source=adapter.source_evidence, native_contract=adapter.contract)
        for family in manifest["families"]:
            record = matched[family["family_id"]]
            cues, cue_evidence = cue_assets(adapter, family["targets"], seed=family["family_seed"],
                                            identity_prefix=family["family_id"] + "-collector", cue_code=report["cue_code"])
            if [row["full_resolution_rgb_sha256"] for row in cue_evidence] != family["cue_assets_sha256"]:
                raise ValueError("live cue asset differs from the registered physical witness")
            descriptors = [row for row in manifest["episodes"] if row["family_id"] == family["family_id"]]
            for name, contract_value in manifest["treatments"].items():
                pair = sorted((row for row in descriptors if row["treatment"] == name), key=lambda row: row["side"])
                plan = descriptor_plan(manifest, pair[0]["pair_id"], construction_index=record["family_index"])
                contract, frames = _contract(contract_value), []
                for descriptor in pair:
                    arrays, prefix, evidence = collect_episode(adapter, family, descriptor, contract=contract,
                        plan=plan, cues=cues, witness=record["witness"])
                    frames.append(prefix)
                    episode_name = descriptor["episode_id"]
                    relative_path = f"episodes/{episode_name}.npz"
                    path = output_dir / relative_path
                    with path.open("xb") as handle:
                        np.savez_compressed(handle, **arrays)
                    load_episode(path, len(arrays["actions"]))
                    evaluator_path = output_dir / "evaluator" / f"{episode_name}.json"
                    _write_json(evaluator_path, evidence)
                    report["episodes"].append({"episode_id": episode_name, "group_id": descriptor["group_id"],
                        "split": descriptor["split"], "path": relative_path, "length": len(arrays["actions"]),
                        "sha256": file_sha256(path), "po_record_sha256": descriptor["record_sha256"],
                        "evaluator_sha256": file_sha256(evaluator_path)})
                report["pairs"].append(audit_pair(*frames, contract=contract, plan=plan,
                                                  evaluator_targets=family["targets"]))
            print(json.dumps({"collected_family": family["family_id"], "episodes": len(report["episodes"]),
                              "elapsed_seconds": round(time.time() - report["started_unix"], 1)}), flush=True)
        episode_manifest = {"schema_version": SCHEMA_VERSION,
            "dataset_id": "po-scripted-developer-" + manifest["manifest_sha256"][:16],
            "source_url": "https://pypi.org/project/stable-worldmodel/0.0.6/",
            "source_revision": SOURCE_HASHES["stable_worldmodel/envs/pusht/env.py"],
            "license": "Generated engineering data; redistribution license not assessed",
            "evidence_tier": "engineering_fixture", "po_family_manifest_sha256": manifest["manifest_sha256"],
            "teacher": report["teacher"], "normalization_policy": "fit_complete_train_episodes_only",
            "image_shape": [3, 288, 224], "episodes": report["episodes"]}
        manifest_path = write_episode_manifest(output_dir / "manifest.json", episode_manifest)
        episode_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report["bindings"] = validate_episode_bindings(manifest, episode_manifest)
        report["data_audit"] = audit_manifest(manifest_path)
        if not report["data_audit"]["valid"]:
            raise ValueError("collected episode audit failed")
        report["statistics_selection"] = train_statistics_plan(manifest)
        report["train_statistics"] = train_normalization(manifest_path)
        _write_json(output_dir / "normalization.json", report["train_statistics"])
        _write_json(output_dir / "family_manifest.json", manifest)
        report["manifest_file_sha256"] = file_sha256(manifest_path)
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        if adapter is not None:
            adapter.close()
        report["finished_unix"] = time.time()
        report["elapsed_seconds"] = report["finished_unix"] - report["started_unix"]
        _write_json(output_dir / "collection_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("family-manifest", "construction", "validation", "output-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--expect-families", type=int, default=4, help="registered family count (two descriptors per treatment each)")
    parser.add_argument("--expect-train", type=int, default=3, help="registered train component count")
    parser.add_argument("--expect-dev", type=int, default=1, help="registered developer component count")
    args = parser.parse_args()
    if min(args.expect_families, args.expect_train) < 1 or args.expect_dev < 0 or args.expect_train + args.expect_dev != args.expect_families:
        parser.error("registered counts must be positive and sum to the family count")
    if args.output_dir.exists():
        parser.error("output directory already exists; preserve prior collection attempts")
    report = run(args)
    print(json.dumps({"status": report["status"], "episodes": len(report["episodes"]),
                      "elapsed_seconds": report["elapsed_seconds"], "trained_policy": False,
                      "memory_requirement_validated": False}))


if __name__ == "__main__":
    main()
