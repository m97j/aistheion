"""First free command of a trained snapshot under teacher forcing over the recorded prefix.

For every episode of the requested split the policy observes the recorded prefix up to the decision tick and emits its
first free command; the script records the cosine to the teacher's command at that tick and, per episode pair (the two
required targets of one family and treatment), the difference between the two sides' commands against the difference
between the two teachers' commands. A policy that reads the cue separates the pair (alignment near 1); a hedging policy
emits nearly the same command on both sides (pair difference near 0). The readings are the P001 gate quantities
(first-command cosine, pair command difference, pair difference alignment) made available for any snapshot.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_evaluator():
    spec = importlib.util.spec_from_file_location("evaluate_po_policy", ROOT / "scripts" / "evaluate_po_policy.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def summarize(records, pairs):
    """Summary of per-episode first-command records and per-pair (side 0, side 1) command / teacher tuples."""
    cos = np.array([r["cosine"] for r in records], dtype=np.float64)
    summary = {"n": int(len(records)), "cosine_median": float(np.median(cos)) if len(cos) else None,
               "frac_cosine_gt_0.9": float((cos > 0.9).mean()) if len(cos) else None,
               "frac_cosine_lt_-0.5": float((cos < -0.5).mean()) if len(cos) else None,
               "by_treatment": {}}
    for treatment in sorted({r["treatment"] for r in records}):
        sub = np.array([r["cosine"] for r in records if r["treatment"] == treatment])
        summary["by_treatment"][treatment] = {"n": int(len(sub)), "cosine_median": float(np.median(sub))}
    diffs, teacher_diffs, alignments = [], [], []
    for sides in pairs.values():
        if set(sides) != {0, 1}:
            continue
        (c0, t0), (c1, t1) = sides[0], sides[1]
        dc, dt = np.asarray(c1) - np.asarray(c0), np.asarray(t1) - np.asarray(t0)
        diffs.append(float(np.linalg.norm(dc))); teacher_diffs.append(float(np.linalg.norm(dt)))
        alignments.append(float(np.dot(dc, dt) / (np.linalg.norm(dc) * np.linalg.norm(dt) + 1e-9)))
    summary.update({"pairs": len(diffs),
                    "pair_command_difference_median": float(np.median(diffs)) if diffs else None,
                    "pair_teacher_difference_median": float(np.median(teacher_diffs)) if teacher_diffs else None,
                    "pair_difference_ratio_median": float(np.median(np.array(diffs) / np.maximum(np.array(teacher_diffs), 1e-9))) if diffs else None,
                    "pair_difference_alignment_median": float(np.median(alignments)) if alignments else None})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True); parser.add_argument("--episode-manifest", required=True); parser.add_argument("--family-manifest", required=True)
    parser.add_argument("--split", default="dev"); parser.add_argument("--output", required=True); parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="first N episodes of the split (0 = all)")
    parser.add_argument("--allow-foreign-corpus", action="store_true")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    ev = load_evaluator()
    from aistheion.data import load_episode
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    family = ev.load_manifest(Path(args.family_manifest))
    rows = sorted([r for r in family["episodes"] if r["split"] == args.split], key=lambda r: r["episode_id"])
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("no episodes in the split")
    prefix = next(iter({row["decision_tick"] for row in family["treatments"].values()}))
    model, config, bindings = ev.prepare_checkpoint(Path(args.snapshot), Path(args.episode_manifest), family, free_horizon=200, allow_foreign_corpus=args.allow_foreign_corpus)
    sequence = config["sequence_contract"]
    policy = ev.StreamingPOPolicy(model, normalization=config["normalization"], normalize_proprio=sequence["normalize_proprio"], normalize_actions=sequence["normalize_actions"], device="cpu")
    episode_root = Path(args.episode_manifest).parent
    manifest = ev.load_episode_manifest(Path(args.episode_manifest)); records_by_id = {r["episode_id"]: r for r in manifest["episodes"]}
    records, pairs = [], {}
    started = time.time()
    for index, r in enumerate(rows):
        record = records_by_id[r["episode_id"]]
        arrays = load_episode(episode_root / record["path"], record["length"])
        rgb, prop, acts = arrays["rgb"], arrays["proprio"], arrays["actions"]
        policy.reset(); previous = np.zeros(acts.shape[-1], dtype=np.float32); first = None
        for t in range(prefix + 1):
            command = policy.observe(rgb[t], prop[t], previous, step_id=t); previous = acts[t]
            if t == prefix:
                first = np.asarray(command, dtype=np.float64)
        teacher = np.asarray(acts[prefix], dtype=np.float64)
        cosine = float(np.dot(first, teacher) / (np.linalg.norm(first) * np.linalg.norm(teacher) + 1e-9))
        records.append({"episode_id": r["episode_id"], "pair_id": r["pair_id"], "family_id": r["family_id"], "treatment": r["treatment"], "required_target": r["required_target"],
                        "cosine": cosine, "command": first.tolist(), "teacher": teacher.tolist(), "command_norm": float(np.linalg.norm(first))})
        pairs.setdefault(r["pair_id"], {})[int(r["required_target"])] = (first.tolist(), teacher.tolist())
        if (index + 1) % 32 == 0:
            print(f"episodes {index + 1}/{len(rows)} {time.time() - started:.0f}s", flush=True)
    report = {"schema_version": 1, "snapshot": str(args.snapshot), "snapshot_manifest_sha256": ev.file_sha256(Path(args.snapshot) / "manifest.json"), "split": args.split, "decision_tick": prefix,
              "episode_manifest_sha256": manifest["manifest_sha256"], "family_manifest_sha256": family["manifest_sha256"], "foreign_corpus": bindings.get("foreign_corpus"),
              "summary": summarize(records, pairs), "episodes": records, "elapsed_seconds": round(time.time() - started, 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
