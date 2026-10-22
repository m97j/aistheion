"""Construct, register and replay bounded native manipulation witnesses on CPU."""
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
from aistheion.environments.po_audit import CUE_CODES, POAuditContract, make_pair_plan
from aistheion.environments.po_pusht import make_native_adapter, replay_signature
from aistheion.environments.po_reachability import (CONDITION_WINDOWS, FAMILY_RECIPE, canonical_hash, candidate_recipe, discover_targets, validate_family,
    validate_constructed_family,
)


def source_identity():
    root = Path(__file__).resolve().parents[1]
    files = ("scripts/validate_po_reachability.py", "src/aistheion/environments/po_reachability.py",
             "src/aistheion/environments/po_pusht.py", "src/aistheion/environments/po_audit.py",
             "src/aistheion/environments/pusht.py", "src/aistheion/contracts.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}


def load_centers(path):
    """A registered centers file: {"envelope": name, "centers": [[x, y, ticks_per_waypoint], ...]}."""
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    centers = spec.get("centers")
    if not isinstance(centers, list) or not centers or any(not isinstance(row, list) or len(row) != 3 for row in centers):
        raise ValueError("centers file requires a nonempty list of [x, y, ticks_per_waypoint] rows")
    if any(type(row[2]) is not int for row in centers):
        raise ValueError("ticks_per_waypoint must be integers")
    rows = [[float(x), float(y), int(ticks)] for x, y, ticks in centers]
    if len({(row[0], row[1]) for row in rows}) != len(rows):
        raise ValueError("centers must be distinct")
    return spec.get("envelope", "inspected"), rows


def _center_row(report, index):
    row = report["config"]["centers"][index]
    ticks = row[2] if len(row) == 3 else report["config"]["ticks_per_waypoint"]
    return row[0], row[1], ticks


def run(args):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    start = time.time()
    envelope, centers = "inspected", [[240., 185.], [272., 185.], [240., 210.], [272., 210.]][:args.families]
    if args.centers_file is not None:
        envelope, centers = load_centers(args.centers_file)
        if args.families != len(centers):
            raise ValueError("--families must equal the number of registered centers")
    report = {"status": "running", "schema_version": 1, "mode": args.mode,
              "task_id": "swm-pusht-cue-first-choice-v1-diagnostic", "family_recipe": FAMILY_RECIPE,
              "started_unix": start, "python": sys.version, "source_sha256": source_identity(),
              "trained_policy": False, "memory_requirement_validated": False,
              "writes_model_weights": False, "families": [],
              "runtime": {name: metadata.version(name) for name in
                          ("stable-worldmodel", "gymnasium", "pygame", "pymunk", "numpy", "opencv-python")},
              "config": {"family_root": args.family_root, "cue_root": args.cue_root,
                         "decision_tick": args.decision_tick, "ticks_per_waypoint": args.ticks_per_waypoint,
                         "centers": centers, "envelope": envelope, "cue_code": args.cue_code, "conditions": list(args.conditions),
                         **({"advance_tolerance": args.advance_tolerance} if args.advance_tolerance is not None else {}),
                         **({"execution_noise": args.execution_noise} if args.execution_noise is not None else {})},
              "tolerate_family_failures": bool(args.tolerate_family_failures)}
    adapter = None
    try:
        # Longer than either task deadline; adapter time limits are not used to
        # override the exclusive first-choice ending contract.
        adapter = make_native_adapter(horizon=500)
        report["native_source"] = adapter.source_evidence
        report["native_contract"] = adapter.contract
        if args.mode == "construct":
            for index in range(len(report["config"]["centers"])):
                x, y, ticks = _center_row(report, index)
                contract = POAuditContract()
                plan = make_pair_plan(pair_index=index, family_root=args.family_root,
                                      cue_root=args.cue_root, contract=contract)
                attempt = {"family_index": index, "status": "running", "construction": {}}
                report["families"].append(attempt)
                try:
                    family = discover_targets(adapter, candidate_recipe(block_x=x, block_y=y,
                        ticks_per_waypoint=ticks, envelope=envelope, advance_tolerance=args.advance_tolerance, execution_noise=args.execution_noise), seed=plan.family_seed,
                        identity_prefix=f"construct-family{index}", progress=attempt["construction"])
                except (ValueError, RuntimeError) as exc:
                    # A registered failure tolerance records the failed family and continues;
                    # nothing is resampled and the failed center stays in the record.
                    if not args.tolerate_family_failures:
                        raise
                    attempt.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
                    adapter.ended = True
                    continue
                attempt.update(status="passed", target_sha256=family["target_sha256"])
                print(json.dumps({"constructed": index, "elapsed_seconds": round(time.time() - start, 1)}), flush=True)
        else:
            prior = json.loads(args.construction.read_text(encoding="utf-8"))
            if prior["status"] != "passed" or prior["mode"] != "construct":
                raise ValueError("validation requires a passing construction record")
            for key in ("source_sha256", "native_source", "native_contract", "runtime", "config", "python"):
                if prior[key] != report[key]:
                    raise ValueError(f"construction/validation identity mismatch: {key}")
            report["construction_file_sha256"] = hashlib.sha256(args.construction.read_bytes()).hexdigest()
            if len(prior["families"]) != args.families or [row["family_index"] for row in prior["families"]] != list(range(args.families)):
                raise ValueError("construction must contain every registered family exactly once")
            report["skipped_failed_construction"] = []
            for attempt in prior["families"]:
                index, family = attempt["family_index"], attempt["construction"]
                if attempt.get("status") != "passed":
                    if not prior.get("tolerate_family_failures"):
                        raise ValueError("construction family did not pass")
                    report["skipped_failed_construction"].append(index)
                    continue
                x, y, ticks = _center_row(report, index)
                plan = make_pair_plan(pair_index=index, family_root=args.family_root,
                                      cue_root=args.cue_root, contract=POAuditContract())
                validate_constructed_family(family, expected_recipe=candidate_recipe(block_x=x,
                    block_y=y, ticks_per_waypoint=ticks, envelope=envelope, advance_tolerance=args.advance_tolerance, execution_noise=args.execution_noise), expected_seed=plan.family_seed)
                current = {"family_index": index, "target_sha256": family["target_sha256"],
                           "conditions": [], "status": "running"}
                report["families"].append(current)
                try:
                    for condition in args.conditions:
                        progress = {}
                        current["conditions"].append(progress)
                        validate_family(adapter, family, pair_index=index,
                            family_root=args.family_root, cue_root=args.cue_root, condition=condition,
                            decision_tick=args.decision_tick, identity_prefix=f"family{index}-{condition}",
                            progress=progress, cue_code=args.cue_code)
                except (ValueError, RuntimeError) as exc:
                    # Registered tolerance: the family is recorded as failed validation and excluded downstream;
                    # nothing is resampled.
                    if not args.tolerate_family_failures:
                        raise
                    current.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
                    adapter.ended = True
                    continue
                current["status"] = "passed"
                print(json.dumps({"validated": index, "elapsed_seconds": round(time.time() - start, 1)}), flush=True)
            report["replay_signature_sha256"] = replay_signature(report["families"])
            report["native_correct_and_wrong_endings_validated"] = True
            report["physical_script_reachability_validated"] = True
            if args.compare_report:
                previous = json.loads(args.compare_report.read_text(encoding="utf-8"))
                for key in ("source_sha256", "native_source", "native_contract", "runtime", "config", "python", "construction_file_sha256"):
                    if previous[key] != report[key]:
                        raise ValueError(f"fresh-process identity differs: {key}")
                if previous["status"] != "passed" or previous["mode"] != "validate":
                    raise ValueError("comparison requires a passing validation")
                report["fresh_process_replay_exact"] = previous["replay_signature_sha256"] == report["replay_signature_sha256"]
                if not report["fresh_process_replay_exact"]:
                    raise ValueError("fresh-process manipulation replay differs")
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        if adapter is not None:
            adapter.close()
        report["finished_unix"] = time.time()
        report["elapsed_seconds"] = report["finished_unix"] - start
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("construct", "validate"), required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--construction", type=Path)
    parser.add_argument("--compare-report", type=Path)
    parser.add_argument("--families", type=int, default=4)
    parser.add_argument("--centers-file", type=Path, help="registered centers file; --families must equal its count")
    parser.add_argument("--tolerate-family-failures", action="store_true", help="record a failed family and continue (construction or validation)")
    parser.add_argument("--family-root", type=int, default=103)
    parser.add_argument("--cue-root", type=int, default=907)
    parser.add_argument("--decision-tick", type=int, default=18)
    parser.add_argument("--ticks-per-waypoint", type=int, default=24)
    parser.add_argument("--advance-tolerance", type=float, default=None, help="task amendment A4: advance to the next waypoint once the agent is within this distance (native units); the dwell becomes a cap")
    parser.add_argument("--execution-noise", type=float, default=None, help="task amendment A5: the teacher executes its command plus Gaussian noise of this standard deviation (command units, clipped to the action limit) while the clean command is the recorded label")
    parser.add_argument("--cue-code", choices=CUE_CODES, default="target_render", help="registered cue assets: the target render or the family-invariant index symbol")
    parser.add_argument("--conditions", nargs="+", choices=sorted(CONDITION_WINDOWS), default=["retained", "conflict"], help="cue conditions validated per family (part of the report identity)")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report already exists; preserve prior attempts")
    if args.mode == "validate" and args.construction is None:
        parser.error("validation requires --construction")
    if args.centers_file is None and args.families not in (1, 4):
        parser.error("without a centers file the family count is 1 or 4")
    if not 7 <= args.decision_tick <= 64 or not 16 <= args.ticks_per_waypoint <= 40:
        parser.error("bounded route duration or decision tick outside permitted range")
    report = run(args)
    print(json.dumps({key: report.get(key) for key in
        ("status", "mode", "elapsed_seconds", "native_correct_and_wrong_endings_validated",
         "fresh_process_replay_exact", "memory_requirement_validated")}))


if __name__ == "__main__":
    main()
