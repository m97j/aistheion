"""Extract the convergence probe of one policy snapshot (P006): beliefs and pooled features on the developer split.

Every developer episode of the corpus is fed teacher-forced from its reset (the recorded frames, the train-moment
normalized proprioception and the shifted previous actions, as in training) through the first ``max(slots) + 1``
observations; the belief (and the frame's pooled visual feature) is kept at every slot tick. Three input conditions:

* ``obs``: the recorded episode;
* ``blank``: every cue frame's cue panel (the treatment's cue windows, half-open, inside the cue region) replaced by the
  panel of a frame outside the cue windows (the cue is never shown);
* ``swap``: every cue frame's cue panel replaced by the panel of the other side of the same developer pair at the same
  tick (the cue names the other target; everything else is the recorded episode).

Rows are ordered by (family, pair, side), identical for every snapshot, so that two extractions align row by row.
``--random-init SEED`` reads only the snapshot's configuration and draws the initialization a training run with that seed
draws (the seeded generator, then the model). The output is an .npz with a .json sidecar. CPU, evaluation mode, fp32.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from aistheion.data import load_episode, load_manifest as load_episode_manifest
from aistheion.models import AistheionModel, ModelConfig, unique_parameters
from aistheion.po_manifest import load_manifest
from aistheion.training.checkpoints import load_weights, verify_snapshot
from aistheion.training.engine import seed_all

SLOTS = (2, 6, 12, 18, 24, 32, 40, 48, 56, 64)
CONDITIONS = ("obs", "blank", "swap")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cue_ticks(treatment):
    return sorted({t for start, stop in treatment["cue_windows"] for t in range(start, stop)})


def episode_rows(family_manifest, split="dev"):
    rows = [r for r in family_manifest["episodes"] if r["split"] == split]
    if not rows:
        raise ValueError(f"no {split} episodes in the family manifest")
    rows.sort(key=lambda r: (r["family_id"], r["pair_id"], int(r["side"])))
    by_pair = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], []).append(r)
    if any(len(members) != 2 or {int(m["side"]) for m in members} != {0, 1} for members in by_pair.values()):
        raise ValueError("every developer pair must hold its two sides")
    return rows, by_pair


def conditioned_frames(episode_id, rgb, other_rgb, treatment, roi, frames):
    """{condition: uint8 [frames, 3, H, W]} for one episode; ``other_rgb`` holds the paired side's frames."""
    y0, y1, x0, x1 = roi
    cue = set(cue_ticks(treatment))
    blank_tick = next(t for t in range(2, frames) if t not in cue)
    reference = next(t for t in range(blank_tick + 1, frames) if t not in cue)
    if not np.array_equal(rgb[blank_tick][:, y0:y1, x0:x1], rgb[reference][:, y0:y1, x0:x1]):
        raise ValueError(f"{episode_id}: the cue panel outside the cue windows is not constant")
    blank, swap = rgb[:frames].copy(), rgb[:frames].copy()
    for t in sorted(t for t in cue if t < frames):
        blank[t][:, y0:y1, x0:x1] = rgb[blank_tick][:, y0:y1, x0:x1]
        swap[t][:, y0:y1, x0:x1] = other_rgb[t][:, y0:y1, x0:x1]
    return {"obs": rgb[:frames].copy(), "blank": blank, "swap": swap}


@torch.no_grad()
def run_model(model, rgb, proprio, previous, slots):
    """beliefs and pooled features [S, B, W] of one batch of reset-origin windows."""
    rgb = torch.from_numpy(rgb).float().div_(255.0)
    belief, _, _ = model.observe(rgb, torch.from_numpy(proprio), torch.from_numpy(previous))
    pooled = model.vision(rgb[:, list(slots)])
    return belief[:, list(slots)].transpose(0, 1).float().numpy(), pooled.transpose(0, 1).float().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("snapshot", "episode-manifest", "family-manifest", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--random-init", type=int, default=None, help="draw the seeded initialization instead of loading weights")
    parser.add_argument("--slots", default=",".join(map(str, SLOTS)))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    started = time.time()
    torch.set_num_threads(args.threads)
    slots = tuple(int(s) for s in args.slots.split(","))
    if list(slots) != sorted(set(slots)) or slots[0] < 0:
        raise SystemExit("slots must be increasing nonnegative ticks")
    snapshot = args.snapshot
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    model_config = ModelConfig(**config["model"])
    if args.random_init is None:
        snapshot_manifest = verify_snapshot(snapshot)
        model = AistheionModel(model_config)
        load_weights(snapshot, model)
    else:
        snapshot_manifest = None
        seed_all(args.random_init)
        model = AistheionModel(model_config)
    model.eval()
    sequence = config.get("sequence_contract", {})
    if sequence.get("previous_actions") != "zero_at_reset_then_executed_action_shift" or not sequence.get("normalize_proprio") or sequence.get("normalize_actions"):
        raise SystemExit("the probe reproduces the reset-origin contract with normalized proprioception and raw actions only")
    family_manifest = load_manifest(args.family_manifest)
    episode_manifest = load_episode_manifest(args.episode_manifest)
    if episode_manifest["manifest_sha256"] != config.get("dataset_hash"):
        raise SystemExit("the snapshot was not trained on this episode manifest")
    stats = config["normalization"]["proprio"]
    mean, std = np.asarray(stats["mean"], dtype=np.float32), np.asarray(stats["std"], dtype=np.float32)
    records = {r["episode_id"]: r for r in episode_manifest["episodes"]}
    rows, by_pair = episode_rows(family_manifest)
    frames = slots[-1] + 1
    roi = tuple(int(v) for v in next(iter(family_manifest["treatments"].values()))["cue_roi"])
    if any(tuple(int(v) for v in t["cue_roi"]) != roi for t in family_manifest["treatments"].values()):
        raise SystemExit("treatments disagree on the cue region")
    root = args.episode_manifest.parent

    def first_frames(row):
        record = records[row["episode_id"]]
        if record["length"] < frames - 1:
            raise SystemExit(f"{row['episode_id']} is shorter than the last slot")
        episode = load_episode(root / record["path"], expected_length=record["length"])
        return {k: episode[k][:frames] for k in ("rgb", "proprio", "actions")}

    out = {f"{kind}_{c}": [] for kind in ("belief", "pooled") for c in CONDITIONS}
    pairs = [rows[i:i + 2] for i in range(0, len(rows), 2)]
    if any(len(p) != 2 or p[0]["pair_id"] != p[1]["pair_id"] for p in pairs):
        raise SystemExit("rows are not ordered as whole pairs")
    for begin in range(0, len(pairs), args.batch):
        chunk = [row for pair in pairs[begin:begin + args.batch] for row in pair]
        loaded = {row["episode_id"]: first_frames(row) for row in chunk}
        batch = {c: ([], [], []) for c in CONDITIONS}
        for row in chunk:
            own = loaded[row["episode_id"]]
            other_row = next(m for m in by_pair[row["pair_id"]] if m["episode_id"] != row["episode_id"])
            treatment = family_manifest["treatments"][row["treatment"]]
            conditioned = conditioned_frames(row["episode_id"], own["rgb"], loaded[other_row["episode_id"]]["rgb"], treatment, roi, frames)
            proprio = ((own["proprio"] - mean) / std).astype(np.float32)
            previous = np.concatenate([np.zeros((1, own["actions"].shape[1]), dtype=np.float32), own["actions"][:frames - 1].astype(np.float32)])
            for c in CONDITIONS:
                batch[c][0].append(conditioned[c]); batch[c][1].append(proprio); batch[c][2].append(previous)
        for c in CONDITIONS:
            belief, pooled = run_model(model, np.stack(batch[c][0]), np.stack(batch[c][1]), np.stack(batch[c][2]), slots)
            out[f"belief_{c}"].append(belief); out[f"pooled_{c}"].append(pooled)
    out = {k: np.concatenate(v, axis=1) for k, v in out.items()}
    meta = {k: np.array([r[k] for r in rows]) for k in ("episode_id", "family_id", "pair_id", "treatment")}
    meta["side"] = np.array([int(r["side"]) for r in rows]); meta["required_target"] = np.array([int(r["required_target"]) for r in rows])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, slots=np.array(slots), **out, **meta)
    sidecar = {"status": "passed", "snapshot": str(snapshot), "random_init_seed": args.random_init,
               "snapshot_manifest": snapshot_manifest, "config_sha256": sha256(snapshot / "config.json"),
               "episode_manifest_sha256": episode_manifest["manifest_sha256"], "family_manifest_sha256": family_manifest["manifest_sha256"],
               "model_parameters": unique_parameters(model), "width": model_config.width, "slots": list(slots),
               "conditions": list(CONDITIONS), "rows": len(rows), "cue_roi": list(roi),
               "script_sha256": sha256(Path(__file__)), "output_sha256": sha256(args.output),
               "threads": args.threads, "torch": torch.__version__, "elapsed_seconds": round(time.time() - started, 1)}
    args.output.with_suffix(".json").write_text(json.dumps(sidecar, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "rows": len(rows), "width": model_config.width, "elapsed_seconds": sidecar["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
