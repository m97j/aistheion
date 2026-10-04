"""Bounded native PO cue-prefix/scoring diagnostics, not learned memory evidence."""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.environments.po_pusht import (
    TASK_ID, diagnostic_pairs, make_native_adapter, replay_signature,
)


def run(args):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    project = Path(__file__).resolve().parents[1]
    report = {"status": "running", "task_id": TASK_ID, "python": sys.version,
              "native_cue_prefix_execution_validated": False, "memory_requirement_validated": False,
              "trained_policy": False, "writes_tensor_files": False,
              "config": {"family_root": args.family_root, "cue_root": args.cue_root,
                         "decision_tick": args.decision_tick, "free_horizon": args.free_horizon},
              "project_source_sha256": {name: hashlib.sha256((project / name).read_bytes()).hexdigest()
                  for name in ("scripts/validate_po_pusht.py", "src/aistheion/environments/po_pusht.py",
                               "src/aistheion/environments/po_audit.py", "src/aistheion/environments/pusht.py")}}
    adapter = None
    try:
        adapter = make_native_adapter(horizon=args.decision_tick + args.free_horizon)
        report["native_source"] = adapter.source_evidence
        report["native_execution_contract"] = adapter.contract
        report["native_execution_contract"]["rendering_adaptation"] = "with_target=False; fixed top cue strip"
        report["runtime"] = {name: metadata.version(name) for name in
                             ("stable-worldmodel", "gymnasium", "pygame", "pymunk", "numpy", "opencv-python")}
        report["pairs"] = diagnostic_pairs(adapter, identity_prefix="first", **report["config"])
        repeated = diagnostic_pairs(adapter, identity_prefix="repeat", **report["config"])
        report["replay_signature_sha256"] = replay_signature(report["pairs"])
        report["repeated_signature_sha256"] = replay_signature(repeated)
        report["repeated_reset_exact"] = report["replay_signature_sha256"] == report["repeated_signature_sha256"]
        if not report["repeated_reset_exact"]:
            raise ValueError("same-process paired native replay differs")
        if args.compare_report:
            prior = json.loads(args.compare_report.read_text(encoding="utf-8"))
            for key in ("task_id", "python", "config", "project_source_sha256", "native_source", "native_execution_contract", "runtime"):
                if prior[key] != report[key]:
                    raise ValueError(f"fresh-process replay identity differs: {key}")
            if prior["status"] != "passed":
                raise ValueError("fresh-process reference must be passing")
            report["fresh_process_replay_exact"] = prior["replay_signature_sha256"] == report["replay_signature_sha256"]
            if not report["fresh_process_replay_exact"]:
                raise ValueError("fresh-process native cue-prefix replay differs")
        report["native_cue_prefix_execution_validated"] = True
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        if adapter is not None:
            adapter.close()
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--compare-report", type=Path)
    parser.add_argument("--family-root", type=int, default=103)
    parser.add_argument("--cue-root", type=int, default=907)
    parser.add_argument("--decision-tick", type=int, default=18)
    parser.add_argument("--free-horizon", type=int, default=3)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report already exists")
    if not 7 <= args.decision_tick <= 64 or not 1 <= args.free_horizon <= 10:
        parser.error("bounded diagnostics require decision tick 7..64 and free horizon 1..10")
    report = run(args)
    print(json.dumps({"status": report["status"], "repeated_reset_exact": report["repeated_reset_exact"],
                      "fresh_process_replay_exact": report.get("fresh_process_replay_exact"),
                      "memory_requirement_validated": False}))


if __name__ == "__main__":
    main()
