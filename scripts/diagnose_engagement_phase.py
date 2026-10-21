"""Engagement-phase and terminal-phase reading over a collected developer evaluation (scripts/evaluate_po_policy.py report).

Engagement: for every episode, the free actions before the block first moves: the applied-command norms (first ten ticks and
the whole pre-engagement window), the agent-to-block distance at the start and just before the first motion, and the agent's
approach rate. Terminal: for every deadline episode whose block moved, the scorer's own success quantities at the end and at
their best over the last hundred ticks: the joint agent-plus-block distance (success below 20 native units), its agent and
block components, and the wrapped block-angle error (success below twenty degrees), classified by the component that blocks
success. A developer-only reading of existing records: no environment, no model, no new rollouts.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

JOINT_RADIUS = 20.0          # native_region_contains: norm(state[:4] - target[:4]) < 20
ANGLE_TOLERANCE = math.pi / 9  # and the wrapped block-angle difference < pi / 9
COMPONENTS = ("angle", "agent", "block", "agent_and_block", "inside")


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


def _norm(v) -> float:
    return math.sqrt(sum(float(x) ** 2 for x in v))


def _dist(a, b) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def angle_error(state_angle: float, target_angle: float) -> float:
    a = abs(math.fmod(state_angle, 2 * math.pi) % (2 * math.pi) - math.fmod(target_angle, 2 * math.pi) % (2 * math.pi))
    return min(a, 2 * math.pi - a)


def terminal_components(state, target) -> dict:
    joint = _dist(state[:4], target[:4]); agent = _dist(state[:2], target[:2]); block = _dist(state[2:4], target[2:4]); ang = angle_error(float(state[4]), float(target[4]))
    inside_joint, inside_angle = joint < JOINT_RADIUS, ang < ANGLE_TOLERANCE
    if inside_joint and inside_angle:
        component = "inside"
    elif inside_joint:
        component = "angle"
    else:
        agent_out, block_out = agent >= JOINT_RADIUS / math.sqrt(2), block >= JOINT_RADIUS / math.sqrt(2)
        component = "agent_and_block" if (agent_out and block_out) else "agent" if agent >= block else "block"
    return {"joint": round(joint, 2), "agent": round(agent, 2), "block": round(block, 2), "angle_deg": round(math.degrees(ang), 1), "inside_joint": inside_joint, "inside_angle": inside_angle, "component": component}


def read_episode(episode: dict, targets, *, motion_units: float, early_window: int, terminal_window: int) -> dict:
    records = episode["records"]
    if not records:
        raise ValueError("episode without records")
    required = int(episode["final"]["required_target"]); target = targets[required]
    states = [r["native_evaluator"]["state"] for r in records]
    blocks = [(float(s[2]), float(s[3])) for s in states]; agents = [(float(s[0]), float(s[1])) for s in states]
    first_motion = next((i for i, b in enumerate(blocks) if _dist(b, blocks[0]) > motion_units), None)
    pre = first_motion if first_motion is not None else len(records)
    norms = [_norm(r["native_transition"]["applied_command"]) for r in records]
    d_ab = [_dist(a, b) for a, b in zip(agents, blocks)]
    pre_window = max(pre, 1)
    out = {"episode_id": episode["episode_id"], "family_id": episode["family_id"], "pair_id": episode["pair_id"], "treatment": episode["treatment"], "ending": episode["final"]["ending_reason"], "free_actions": len(records),
           "first_motion_tick": first_motion, "late_engager": first_motion is None or first_motion > early_window,
           "command_norm_first10": round(statistics.median(norms[:10]), 4), "command_norm_pre_engagement": round(statistics.median(norms[:pre_window]), 4), "command_norm_all": round(statistics.median(norms), 4),
           "agent_block_distance_start": round(d_ab[0], 2), "agent_block_distance_before_motion": round(d_ab[max(pre - 1, 0)], 2), "agent_block_distance_min_pre": round(min(d_ab[:pre_window]), 2),
           "approach_rate_pre": round((d_ab[0] - d_ab[max(pre - 1, 0)]) / pre_window, 3), "agent_path_pre": round(sum(_dist(agents[i], agents[i - 1]) for i in range(1, pre_window)), 2)}
    if episode["final"].get("truncated") and first_motion is not None:
        tail = states[-terminal_window:]
        comps = [terminal_components(s, target) for s in tail]
        best = min(comps, key=lambda c: c["joint"])
        out["terminal"] = {"end": terminal_components(states[-1], target), "best_joint_in_window": best, "ever_inside_joint_in_window": any(c["inside_joint"] for c in comps),
                           "ever_inside_both_in_window": any(c["inside_joint"] and c["inside_angle"] for c in comps), "command_norm_window": round(statistics.median(norms[-terminal_window:]), 4)}
    return out


def _median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 3) if values else None


def _engagement_block(rows):
    return {"n": len(rows), "first_motion_tick": _median(r["first_motion_tick"] for r in rows), "command_norm_first10": _median(r["command_norm_first10"] for r in rows), "command_norm_pre_engagement": _median(r["command_norm_pre_engagement"] for r in rows),
            "agent_block_distance_start": _median(r["agent_block_distance_start"] for r in rows), "agent_block_distance_before_motion": _median(r["agent_block_distance_before_motion"] for r in rows), "agent_block_distance_min_pre": _median(r["agent_block_distance_min_pre"] for r in rows),
            "approach_rate_pre": _median(r["approach_rate_pre"] for r in rows), "agent_path_pre": _median(r["agent_path_pre"] for r in rows)}


def summarize(rows: list[dict]) -> dict:
    success = [r for r in rows if r["ending"] == "correct_first_choice"]; deadline = [r for r in rows if r["ending"] == "free_control_deadline"]
    groups = {"success_early": [r for r in success if not r["late_engager"]], "success_late": [r for r in success if r["late_engager"]], "deadline_early": [r for r in deadline if not r["late_engager"]], "deadline_late": [r for r in deadline if r["late_engager"]]}
    engagement = {k: _engagement_block(v) for k, v in groups.items()}
    moved = [r for r in deadline if "terminal" in r]
    comps = {c: sum(r["terminal"]["end"]["component"] == c for r in moved) for c in COMPONENTS}
    best = {c: sum(r["terminal"]["best_joint_in_window"]["component"] == c for r in moved) for c in COMPONENTS}
    terminal = {"deadline_with_motion": len(moved), "end_component_counts": comps, "end_component_shares": {c: round(comps[c] / len(moved), 4) if moved else None for c in COMPONENTS}, "dominant_end_component": max(COMPONENTS, key=lambda c: comps[c]) if moved else None,
                "best_in_window_component_counts": best, "ever_inside_joint_in_window": sum(r["terminal"]["ever_inside_joint_in_window"] for r in moved), "ever_inside_both_in_window": sum(r["terminal"]["ever_inside_both_in_window"] for r in moved),
                "end_median": {k: _median(r["terminal"]["end"][k] for r in moved) for k in ("joint", "agent", "block", "angle_deg")}, "command_norm_window": _median(r["terminal"]["command_norm_window"] for r in moved)}
    return {"episodes": len(rows), "success": len(success), "deadline": len(deadline), "engagement": engagement, "terminal": terminal}


def run(args) -> dict:
    report_path, family_path = Path(args.report), Path(args.family_manifest)
    report = load_report(report_path)
    families = {f["family_id"]: f["targets"] for f in json.load(open(family_path, encoding="utf-8"))["families"]}
    rows = [read_episode(e, families[e["family_id"]], motion_units=args.motion_units, early_window=args.early_window, terminal_window=args.terminal_window)
            for e in report["episodes"] if e["intervention"] == args.intervention and (args.treatment == "all" or e["treatment"] == args.treatment)]
    result = {"script": "scripts/diagnose_engagement_phase.py", "script_sha256": sha256_file(Path(__file__)), "report": str(report_path), "report_sha256": sha256_file(report_path), "family_manifest_sha256": sha256_file(family_path),
              "arm": args.arm, "seed": args.seed, "intervention": args.intervention, "treatment": args.treatment, "thresholds": {"motion_units": args.motion_units, "early_window": args.early_window, "terminal_window": args.terminal_window, "joint_radius": JOINT_RADIUS, "angle_tolerance_deg": round(math.degrees(ANGLE_TOLERANCE), 2)},
              "checkpoint_step": report.get("checkpoint_step"), "free_horizon": report.get("free_horizon"), "summary": summarize(rows), "episodes": rows, "utc_unix": time.time()}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--report", required=True); parser.add_argument("--family-manifest", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--arm", required=True); parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--intervention", default="full"); parser.add_argument("--treatment", default="conflict")
    parser.add_argument("--motion-units", type=float, default=1.0); parser.add_argument("--early-window", type=int, default=20, help="first motion after this many free actions is a late engagement")
    parser.add_argument("--terminal-window", type=int, default=100, help="last free actions searched for the best joint distance")
    return parser.parse_args(argv)


if __name__ == "__main__":
    result = run(parse_args())
    print(json.dumps({"arm": result["arm"], "seed": result["seed"], "engagement": result["summary"]["engagement"], "terminal": {k: v for k, v in result["summary"]["terminal"].items() if k in ("deadline_with_motion", "end_component_shares", "dominant_end_component", "ever_inside_joint_in_window", "end_median")}}))
