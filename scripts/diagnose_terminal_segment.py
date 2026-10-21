"""Terminal-segment reading over free-phase records: the teacher's corpus records (evaluator/<episode>.json, free_records) or a
collected developer evaluation (scripts/evaluate_po_policy.py report, episodes[].records).

Per episode: the block-to-goal distance, the agent-to-required-position distance and the applied-command norm at every free
action; the command norm and the agent distance binned by the block-to-goal distance (the terminal approach read on a common
axis); the tick at which the block first comes within 20 units of its goal and the agent's distance then. Summaries per
required target and ending. A developer-only reading of existing records: no environment, no model, no new rollouts.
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

BINS = ((0.0, 20.0), (20.0, 40.0), (40.0, 60.0), (60.0, 100.0), (100.0, float("inf")))
BIN_NAMES = ["0-20", "20-40", "40-60", "60-100", "100+"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _bin(d: float) -> str:
    for name, (lo, hi) in zip(BIN_NAMES, BINS):
        if lo <= d < hi:
            return name
    return BIN_NAMES[-1]


def _median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 4) if values else None


def read_records(records, target, *, episode_id: str, required: int, ending: str, success: bool) -> dict:
    """Per-episode terminal quantities from free-phase records (native_evaluator.state and native_transition.applied_command)."""
    if not records:
        raise ValueError("episode without free records")
    d_block = [math.dist(r["native_evaluator"]["state"][2:4], target[2:4]) for r in records]
    d_agent = [math.dist(r["native_evaluator"]["state"][:2], target[:2]) for r in records]
    norms = [math.hypot(*r["native_transition"]["applied_command"]) for r in records]
    per_bin = {name: {"norm": [], "agent": []} for name in BIN_NAMES}
    for db, da, n in zip(d_block, d_agent, norms):
        per_bin[_bin(db)]["norm"].append(n); per_bin[_bin(db)]["agent"].append(da)
    first20 = next((i for i, d in enumerate(d_block) if d < 20.0), None)
    blocks = [tuple(r["native_evaluator"]["state"][2:4]) for r in records]
    first_motion = next((i for i, b in enumerate(blocks) if math.dist(b, blocks[0]) > 1.0), None)
    pre = first_motion if first_motion is not None else len(records)
    return {"episode_id": episode_id, "required_target": required, "ending": ending, "success": success, "free_actions": len(records),
            "d_block_start": round(d_block[0], 2), "d_block_end": round(d_block[-1], 2), "d_block_min": round(min(d_block), 2), "d_agent_start": round(d_agent[0], 2), "d_agent_end": round(d_agent[-1], 2),
            "norm_first10": _median(norms[:10]), "norm_last10": _median(norms[-10:]), "norm_all": _median(norms), "first_motion_tick": first_motion, "norm_pre_engagement": _median(norms[:max(pre, 1)]),
            "ticks_from_motion_to_block20": (first20 - first_motion) if (first20 is not None and first_motion is not None) else None,
            "block_within20_tick": first20, "agent_distance_at_block20": round(d_agent[first20], 2) if first20 is not None else None, "ticks_from_block20_to_end": (len(records) - first20) if first20 is not None else None,
            "bins": {name: {"ticks": len(v["norm"]), "norm": _median(v["norm"]), "agent": _median(v["agent"])} for name, v in per_bin.items()}}


def summarize(rows: list[dict]) -> dict:
    out = {}
    for req in (0, 1):
        for ending_name, selector in (("success", lambda r: r["success"]), ("deadline", lambda r: r["ending"] == "free_control_deadline"), ("all", lambda r: True)):
            sel = [r for r in rows if r["required_target"] == req and selector(r)]
            if not sel:
                continue
            out[f"required{req}/{ending_name}"] = {"n": len(sel), "free_actions": _median(r["free_actions"] for r in sel), "d_block_start": _median(r["d_block_start"] for r in sel), "d_block_end": _median(r["d_block_end"] for r in sel), "d_block_min": _median(r["d_block_min"] for r in sel),
                                                   "d_agent_start": _median(r["d_agent_start"] for r in sel), "d_agent_end": _median(r["d_agent_end"] for r in sel), "norm_first10": _median(r["norm_first10"] for r in sel), "norm_last10": _median(r["norm_last10"] for r in sel),
                                                   "first_motion_tick": _median(r["first_motion_tick"] for r in sel), "norm_pre_engagement": _median(r["norm_pre_engagement"] for r in sel), "ticks_from_motion_to_block20": _median(r["ticks_from_motion_to_block20"] for r in sel),
                                                   "block_within20_share": round(sum(r["block_within20_tick"] is not None for r in sel) / len(sel), 4), "block_within20_tick": _median(r["block_within20_tick"] for r in sel),
                                                   "agent_distance_at_block20": _median(r["agent_distance_at_block20"] for r in sel), "ticks_from_block20_to_end": _median(r["ticks_from_block20_to_end"] for r in sel),
                                                   "bins": {name: {"episodes": sum(r["bins"][name]["ticks"] > 0 for r in sel), "ticks": _median(r["bins"][name]["ticks"] for r in sel if r["bins"][name]["ticks"] > 0), "norm": _median(r["bins"][name]["norm"] for r in sel), "agent": _median(r["bins"][name]["agent"] for r in sel)} for name in BIN_NAMES}}
    return out


def teacher_rows(corpus: Path, family_manifest: dict, *, split: str, treatment: str) -> list[dict]:
    families = {f["family_id"]: f["targets"] for f in family_manifest["families"]}
    rows = []
    for ep in family_manifest["episodes"]:
        if (split != "all" and ep["split"] != split) or (treatment != "all" and ep["treatment"] != treatment):
            continue
        record = load_json(corpus / "evaluator" / f"{ep['episode_id']}.json")
        final = record["free_records"][-1]["task_evaluator"]
        rows.append(read_records(record["free_records"], families[ep["family_id"]][ep["required_target"]], episode_id=ep["episode_id"], required=ep["required_target"], ending=final["ending_reason"], success=bool(final["success"])))
    return rows


def policy_rows(report: dict, family_manifest: dict, *, intervention: str, treatment: str) -> list[dict]:
    families = {f["family_id"]: f["targets"] for f in family_manifest["families"]}
    rows = []
    for ep in report["episodes"]:
        if ep["intervention"] != intervention or (treatment != "all" and ep["treatment"] != treatment):
            continue
        req = int(ep["final"]["required_target"])
        rows.append(read_records(ep["records"], families[ep["family_id"]][req], episode_id=ep["episode_id"], required=req, ending=ep["final"]["ending_reason"], success=bool(ep["final"]["success"])))
    return rows


def run(args) -> dict:
    family_path = Path(args.family_manifest); family_manifest = load_json(family_path)
    if args.corpus:
        rows = teacher_rows(Path(args.corpus), family_manifest, split=args.split, treatment=args.treatment); source = {"corpus": args.corpus, "corpus_manifest_sha256": sha256_file(Path(args.corpus) / "manifest.json"), "split": args.split}
    else:
        report_path = Path(args.report); rows = policy_rows(load_json(report_path), family_manifest, intervention=args.intervention, treatment=args.treatment); source = {"report": str(report_path), "report_sha256": sha256_file(report_path), "intervention": args.intervention}
    result = {"script": "scripts/diagnose_terminal_segment.py", "script_sha256": sha256_file(Path(__file__)), "family_manifest_sha256": sha256_file(family_path), "kind": "teacher" if args.corpus else "policy", "label": args.label, "seed": args.seed, "treatment": args.treatment,
              "bins": BIN_NAMES, **source, "summary": summarize(rows), "episodes": rows, "utc_unix": time.time()}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus", help="corpus root holding evaluator/<episode>.json teacher records")
    source.add_argument("--report", help="evaluate_po_policy.py report (.json or .json.gz)")
    parser.add_argument("--family-manifest", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--label", required=True); parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--split", default="train", help="teacher records: train, dev, test or all"); parser.add_argument("--treatment", default="conflict"); parser.add_argument("--intervention", default="full")
    return parser.parse_args(argv)


if __name__ == "__main__":
    result = run(parse_args())
    print(json.dumps({"label": result["label"], "kind": result["kind"], "summary": {k: {kk: vv for kk, vv in v.items() if kk != "bins"} for k, v in result["summary"].items()}}))
