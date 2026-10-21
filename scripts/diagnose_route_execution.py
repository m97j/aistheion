"""Route-execution diagnostic over a collected developer evaluation (scripts/evaluate_po_policy.py report).

Reads the per-tick native evaluator states stored in every episode record and describes how the deadline episodes fail:
whether the block ever moves (stall), moves toward the required target without entering it in time (approach_slow), moves
toward the other target (misrouted), or moves without a net approach to either (wandering). Successful episodes contribute
their time to success. A developer-only reading of existing records: no environment, no model, no new rollouts.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import time

MODES = ("stall", "misrouted", "approach_slow", "wandering")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_report(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _xy(state) -> tuple[float, float]:
    return float(state[2]), float(state[3])


def _dist(a, b) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def classify_episode(episode: dict, targets, *, stall_units: float, approach_ratio: float, motion_units: float) -> dict:
    """Per-episode route-execution quantities from the block trajectory in the native evaluator states."""
    records = episode["records"]
    if not records:
        raise ValueError("episode without records")
    required = int(episode["final"]["required_target"])
    if required not in (0, 1) or len(targets) != 2:
        raise ValueError("two targets and a binary required index are needed")
    req, oth = _xy(targets[required]), _xy(targets[1 - required])
    blocks = [_xy(r["native_evaluator"]["state"]) for r in records]
    d_req = [_dist(b, req) for b in blocks]
    d_oth = [_dist(b, oth) for b in blocks]
    path = sum(_dist(blocks[i], blocks[i - 1]) for i in range(1, len(blocks)))
    net_motion = _dist(blocks[-1], blocks[0])
    first_motion = next((i for i, b in enumerate(blocks) if _dist(b, blocks[0]) > motion_units), None)
    gain_req, gain_oth = d_req[0] - d_req[-1], d_oth[0] - d_oth[-1]
    ending = episode["final"]["ending_reason"]
    mode = None
    if episode["final"].get("truncated"):
        if net_motion < stall_units:
            mode = "stall"
        elif gain_oth > gain_req and gain_oth > 0:
            mode = "misrouted"
        elif d_req[-1] < approach_ratio * d_req[0]:
            mode = "approach_slow"
        else:
            mode = "wandering"
    return {"episode_id": episode["episode_id"], "family_id": episode["family_id"], "pair_id": episode["pair_id"], "side": episode["side"], "treatment": episode["treatment"], "ending": ending, "mode": mode,
            "free_actions": len(records), "required_target": required, "d_required_start": round(d_req[0], 2), "d_required_end": round(d_req[-1], 2), "d_other_start": round(d_oth[0], 2), "d_other_end": round(d_oth[-1], 2),
            "gain_required": round(gain_req, 2), "gain_other": round(gain_oth, 2), "block_path_length": round(path, 2), "block_net_motion": round(net_motion, 2), "first_motion_tick": first_motion,
            "d_required_at": {str(k): round(d_req[min(k, len(d_req) - 1)], 2) for k in (0, 50, 100, 150, 199)}}


def _median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 2) if values else None


def summarize(rows: list[dict]) -> dict:
    deadline = [r for r in rows if r["ending"] == "free_control_deadline"]
    success = [r for r in rows if r["ending"] == "correct_first_choice"]
    other = [r for r in rows if r["ending"] not in ("free_control_deadline", "correct_first_choice")]
    modes = {m: sum(r["mode"] == m for r in deadline) for m in MODES}
    out = {"episodes": len(rows), "deadline_episodes": len(deadline), "success_episodes": len(success), "other_endings": len(other),
           "deadline_modes": modes, "deadline_mode_shares": {m: round(modes[m] / len(deadline), 4) if deadline else None for m in MODES},
           "dominant_mode": max(MODES, key=lambda m: modes[m]) if deadline else None,
           "deadline_median": {"d_required_start": _median(r["d_required_start"] for r in deadline), "d_required_end": _median(r["d_required_end"] for r in deadline), "gain_required": _median(r["gain_required"] for r in deadline),
                               "block_path_length": _median(r["block_path_length"] for r in deadline), "block_net_motion": _median(r["block_net_motion"] for r in deadline), "first_motion_tick": _median(r["first_motion_tick"] for r in deadline),
                               "never_moved": sum(r["first_motion_tick"] is None for r in deadline)},
           "success_median": {"free_actions_to_success": _median(r["free_actions"] for r in success), "d_required_start": _median(r["d_required_start"] for r in success), "block_path_length": _median(r["block_path_length"] for r in success),
                              "first_motion_tick": _median(r["first_motion_tick"] for r in success)}}
    out["deadline_by_family"] = {}
    for r in deadline:
        out["deadline_by_family"].setdefault(r["family_id"], {m: 0 for m in MODES})[r["mode"]] += 1
    return out


def run(args) -> dict:
    report_path, family_path = Path(args.report), Path(args.family_manifest)
    report = load_report(report_path)
    families = {f["family_id"]: f["targets"] for f in json.load(open(family_path, encoding="utf-8"))["families"]}
    rows = []
    for episode in report["episodes"]:
        if episode["intervention"] != args.intervention or (args.treatment != "all" and episode["treatment"] != args.treatment):
            continue
        rows.append(classify_episode(episode, families[episode["family_id"]], stall_units=args.stall_units, approach_ratio=args.approach_ratio, motion_units=args.motion_units))
    result = {"script": "scripts/diagnose_route_execution.py", "script_sha256": sha256_file(Path(__file__)), "report": str(report_path), "report_sha256": sha256_file(report_path), "family_manifest_sha256": sha256_file(family_path),
              "arm": args.arm, "seed": args.seed, "intervention": args.intervention, "treatment": args.treatment, "thresholds": {"stall_units": args.stall_units, "approach_ratio": args.approach_ratio, "motion_units": args.motion_units},
              "checkpoint_step": report.get("checkpoint_step"), "free_horizon": report.get("free_horizon"), "summary": summarize(rows), "episodes": rows, "utc_unix": time.time()}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--report", required=True, help="evaluate_po_policy.py report (.json or .json.gz)")
    parser.add_argument("--family-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm", required=True); parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--intervention", default="full"); parser.add_argument("--treatment", default="conflict", help="conflict, retained or all")
    parser.add_argument("--stall-units", type=float, default=10.0, help="block net motion below this (native units) is a stall")
    parser.add_argument("--approach-ratio", type=float, default=0.5, help="terminal required-target distance below this fraction of the start counts as an approach")
    parser.add_argument("--motion-units", type=float, default=1.0, help="block displacement that counts as the first motion")
    return parser.parse_args(argv)


if __name__ == "__main__":
    result = run(parse_args())
    print(json.dumps({"arm": result["arm"], "seed": result["seed"], "summary": {k: v for k, v in result["summary"].items() if k != "deadline_by_family"}}))
