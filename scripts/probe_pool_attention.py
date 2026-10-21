"""Pool attention, panel render and position-code probes on recorded partially observed episodes.

The vision encoder pools its patch tokens with one learned query, so the pooled feature is one attention-weighted
average of the patch values per head. For every model this script reads, on the developer pairs of a cue first-choice
corpus (two episodes of one family that differ only in the cue), without running an environment:

* the pool's per-head attention over the patch grid at the cue tick, the blank tick and the decision tick: the mass on
  the cue-panel patches against the uniform share, the mass on the patches around the agent and around the block, and
  the attention entropy as an effective patch count;
* the within-pair separation of the cue-panel patch tokens and of the pooled feature at the cue tick (whether the cue
  enters the tokens, and whether it survives the pool);
* the next-frame render of the cue panel through the rolled belief and the pixel head, as the next-frame term of the
  predictive objective computes it: the pair difference of the rendered panels relative to the pair difference of the
  true next panels, and the panel error against the pair-mean floor (the error of rendering the mean of the two sides);
* ridge decodability of the agent position and of the block centroid from the pooled feature over the recorded ticks,
  on outer folds grouped by family with the ridge strength chosen by an inner grouped fold (root-mean-square error in
  canvas units and the fraction of variance explained).

Models are read one at a time. A randomly initialized model with a snapshot's configuration can be read alongside.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aistheion.data import load_episode, load_manifest as load_episode_manifest  # noqa: E402
from aistheion.models import ModelConfig, AistheionModel  # noqa: E402
from aistheion.models.objectives import image_centroid_targets  # noqa: E402
from aistheion.training.checkpoints import load_weights  # noqa: E402

LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
CANVAS = 512.0


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grouped_folds(groups, folds, seed):
    """Assign whole groups to folds (a permutation of the distinct groups, dealt round-robin)."""
    distinct = sorted(set(groups))
    order = np.random.default_rng(seed).permutation(len(distinct))
    assignment = {distinct[index]: position % folds for position, index in enumerate(order)}
    return np.asarray([assignment[g] for g in groups])


def _ridge_fit(X, Y, lam):
    d = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ Y)


def _standardize(train, test):
    mean = train.mean(0, keepdims=True); std = train.std(0, keepdims=True) + 1e-8
    return (train - mean) / std, (test - mean) / std


def ridge_regression_cv(X, Y, groups, *, lambdas=LAMBDAS, folds=8, seed=1211):
    """Ridge regression of Y [n, k] on X [n, d] with outer folds grouped by ``groups`` and the ridge strength chosen by
    an inner grouped fold on each outer training set. Returns the pooled outer root-mean-square error (per column and
    overall), the fraction of variance explained and the chosen strengths."""
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0] or X.shape[0] < 4:
        raise ValueError("ridge regression needs at least four rows of X [n, d] and Y [n, k]")
    outer = grouped_folds(groups, folds, seed); groups = np.asarray(groups)
    predictions = np.zeros_like(Y); chosen = []
    for fold in range(folds):
        test = outer == fold; train = ~test
        if not test.any() or train.sum() < 4:
            continue
        Xtr, Xte = _standardize(X[train], X[test]); Ytr = Y[train]; ymean = Ytr.mean(0, keepdims=True)
        inner = grouped_folds(groups[train], min(folds, 4), seed + 1)
        best, best_error = lambdas[0], math.inf
        for lam in lambdas:
            error = 0.0
            for ifold in range(inner.max() + 1):
                itest = inner == ifold; itrain = ~itest
                if not itest.any() or itrain.sum() < 2:
                    continue
                A, B = _standardize(Xtr[itrain], Xtr[itest]); m = Ytr[itrain].mean(0, keepdims=True)
                error += float(((B @ _ridge_fit(A, Ytr[itrain] - m, lam) + m - Ytr[itest]) ** 2).sum())
            if error < best_error:
                best, best_error = lam, error
        predictions[test] = Xte @ _ridge_fit(Xtr, Ytr - ymean, best) + ymean; chosen.append(best)
    residual = predictions - Y
    rmse_columns = np.sqrt((residual ** 2).mean(0)); total = float(((Y - Y.mean(0)) ** 2).sum())
    explained = 1.0 - float((residual ** 2).sum()) / total if total > 0 else None
    return {"rmse": float(np.sqrt((residual ** 2).mean())), "rmse_columns": [float(v) for v in rmse_columns],
            "variance_explained": explained, "lambdas": chosen, "rows": int(X.shape[0])}


def load_model(snapshot):
    config = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
    model = AistheionModel(ModelConfig(**config["model"]))
    load_weights(snapshot, model)
    return model.eval(), config


def random_model(config_snapshot, seed):
    config = json.loads((Path(config_snapshot) / "config.json").read_text(encoding="utf-8"))
    torch.manual_seed(seed)
    return AistheionModel(ModelConfig(**config["model"])).eval(), config


@torch.no_grad()
def calibrate_standardization(model, frames, passes=250):
    """Calibrate a data-dependent pooled-feature standardization of an untrained model on the given frames [B, T, 3, H, W]
    without training: the one-time fold on the first pooling call (``initial``), or ``passes`` training-mode passes
    for the running statistics (``running``; 250 passes at momentum 0.1 leave less than 1e-11 of the initial estimate).
    A trained snapshot carries its own statistics and is returned untouched (False)."""
    kind = getattr(model.vision, "standardization", "none")
    if kind == "initial" and int(model.vision.initial_standardized) == 0:
        model.train(); model.vision(frames); model.eval()
        return True
    if kind == "running" and int(model.vision.running_batches) == 0:
        model.train()
        for _ in range(passes):
            model.vision(frames)
        model.eval()
        return True
    return False


def patch_grid(config):
    """(rows, columns) of the patch grid of the configured image."""
    shape = config.image_shape
    return shape[1] // config.patch_size, shape[2] // config.patch_size


def region_patch_mask(config, region):
    """Boolean mask over the patch grid (row-major) of the patches that intersect the pixel region [y0, y1, x0, x1]."""
    rows, cols = patch_grid(config); p = config.patch_size
    y0, y1, x0, x1 = region
    mask = np.zeros(rows * cols, dtype=bool)
    for r in range(rows):
        for c in range(cols):
            if r * p < y1 and (r + 1) * p > y0 and c * p < x1 and (c + 1) * p > x0:
                mask[r * cols + c] = True
    return mask


def point_patch_mask(config, row_pixel, col_pixel, radius=1):
    """Boolean mask of the (2 radius + 1)^2 patches around the patch containing the pixel (row, column)."""
    rows, cols = patch_grid(config); p = config.patch_size
    r0 = min(max(int(row_pixel // p), 0), rows - 1); c0 = min(max(int(col_pixel // p), 0), cols - 1)
    mask = np.zeros(rows * cols, dtype=bool)
    for r in range(max(0, r0 - radius), min(rows, r0 + radius + 1)):
        for c in range(max(0, c0 - radius), min(cols, c0 + radius + 1)):
            mask[r * cols + c] = True
    return mask


@torch.inference_mode()
def pool_attention(model, tokens):
    """Per-head attention of the learned-query pool over the patch tokens: [B, T, heads, N] (rows sum to one)."""
    pool = model.vision.spatial_pool
    if not hasattr(pool, "query") or not hasattr(pool, "kv"):
        raise ValueError("the pool attention reading needs the learned-query attention pool")
    b, t, n, w = tokens.shape; heads = pool.heads; d = w // heads
    flat = tokens.reshape(b * t, n, w).float()
    q = pool.query.float().expand(b * t, -1, -1).view(b * t, 1, heads, d).transpose(1, 2)
    k = pool.kv(pool.norm(flat)).view(b * t, n, 2, heads, d).permute(2, 0, 3, 1, 4)[0]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    return scores.softmax(dim=-1).reshape(b, t, heads, n)


def entropy_effective_patches(attention):
    """exp(entropy) of an attention row: the number of patches an equivalent uniform attention would cover."""
    a = attention.clamp_min(1e-12)
    return torch.exp(-(a * a.log()).sum(-1))


def native_pixel(canvas_xy, config, panel_rows):
    """Canvas coordinates (x, y) to (row, column) pixels of the frame whose native view sits below ``panel_rows`` rows."""
    native_height = config.image_shape[1] - panel_rows; native_width = config.image_shape[2]
    col = float(canvas_xy[0]) * native_width / CANVAS; row = panel_rows + float(canvas_xy[1]) * native_height / CANVAS
    return row, col


def prepare_inputs(config, rgb, proprio, actions, T):
    frames = torch.from_numpy(rgb[:T].astype(np.float32) / 255.0).unsqueeze(0)
    prop = proprio[:T].astype(np.float32).copy()
    contract = config.get("sequence_contract", {})
    if contract.get("normalize_proprio", False):
        stats = config["normalization"]["proprio"]
        prop = (prop - np.asarray(stats["mean"], dtype=np.float32)) / np.asarray(stats["std"], dtype=np.float32)
    acts = actions[:T - 1].astype(np.float32).copy()
    if contract.get("normalize_actions", False):
        stats = config["normalization"]["actions"]
        acts = (acts - np.asarray(stats["mean"], dtype=np.float32)) / np.asarray(stats["std"], dtype=np.float32)
    return frames, torch.from_numpy(prop).unsqueeze(0), torch.from_numpy(acts).unsqueeze(0)


@torch.inference_mode()
def render_next_panel(model, config, rgb, proprio, actions, region, ticks=2):
    """The next-frame render of the cue panel through the rolled belief and the pixel head for the first ``ticks``
    predictions (frame t + 1 from history <= t), as the next-frame term computes it. Returns (rendered, true) panels
    [ticks, 3, y1 - y0, x1 - x0] in [0, 1]."""
    frames, prop, acts = prepare_inputs(config, rgb, proprio, actions, ticks + 1)
    out = model.forward_latent(frames, prop, acts)
    rolled = out["rolled"]
    pixels = model.pixel_head(rolled).sigmoid().reshape(*rolled.shape[:2], *model.config.image_shape)[0]
    y0, y1, x0, x1 = region
    return pixels[:ticks, :, y0:y1, x0:x1].float(), frames[0, 1:ticks + 1, :, y0:y1, x0:x1].float()


def relative_separation(a, b):
    """||a - b|| relative to the mean magnitude of a and b."""
    a = np.asarray(a, dtype=np.float64).reshape(-1); b = np.asarray(b, dtype=np.float64).reshape(-1)
    scale = 0.5 * (np.linalg.norm(a) + np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / scale) if scale > 0 else 0.0


def summarize(values):
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "median": None, "mean": None}
    return {"n": int(arr.size), "median": float(np.median(arr)), "mean": float(arr.mean()), "min": float(arr.min()), "max": float(arr.max())}


@torch.inference_mode()
def read_model(model, config, episodes, pairs, *, region, blank_tick, decision_tick, panel_rows, tick_stride, render_ticks):
    """All readings of one model over the developer episodes (a dict episode_id -> arrays) and pairs."""
    mc = model.config; cue_mask = torch.from_numpy(region_patch_mask(mc, region)); heads = model.vision.spatial_pool.heads
    n_patches = int(np.prod(patch_grid(mc))); uniform_share = float(cue_mask.float().mean())
    att = {"cue": {tick: [[] for _ in range(heads)] for tick in ("cue", "blank", "decision")}, "agent": {tick: [] for tick in ("cue", "decision")},
           "block": {tick: [] for tick in ("cue", "decision")}, "effective": {tick: [[] for _ in range(heads)] for tick in ("cue", "blank", "decision")}}
    feature_rows, agent_rows, block_rows, group_rows, fused_rows = [], [], [], [], []
    cue_tick_tokens, cue_tick_pooled, cue_tick_fused, render_panels, cue_tick_panel_mean = {}, {}, {}, {}, {}
    ticks = {"cue": 0, "blank": blank_tick, "decision": decision_tick}
    for episode_id, arrays in episodes.items():
        rgb, proprio, actions, meta = arrays["rgb"], arrays["proprio"], arrays["actions"], arrays["meta"]
        T = rgb.shape[0]
        frames_all = torch.from_numpy(rgb.astype(np.float32) / 255.0).unsqueeze(0)
        tokens = model.visual_tokens(frames_all)  # [1, T, N, W]
        pooled = model.vision.pool(tokens)[0].float()  # [T, W]
        attention = pool_attention(model, tokens)[0]  # [T, heads, N]
        native = frames_all[:, :, :, panel_rows:, :]
        centroid, valid = image_centroid_targets(native)  # model units of the native view
        centroid = (centroid[0] + 1.0) * 256.0; valid = valid[0]  # canvas units
        # The frame-local input the causal backbone receives (pooled feature, cue register, proprioception, previous
        # action, and the patch tokens through the cross-attention fusion where configured).
        _, prop_all, acts_all = prepare_inputs(config, rgb, proprio, actions, T)
        previous = torch.cat((torch.zeros_like(acts_all[:, :1]), acts_all), dim=1)
        fused = model.fused_inputs(frames_all, prop_all, previous)[0][0].float() if hasattr(model, "fused_inputs") else None
        for name, tick in ticks.items():
            if tick >= T:
                continue
            a = attention[tick]
            for h in range(heads):
                att["cue"][name][h].append(float(a[h][cue_mask].sum())); att["effective"][name][h].append(float(entropy_effective_patches(a[h])))
            if name in ("cue", "decision"):
                row, col = native_pixel(proprio[tick, :2], mc, panel_rows)
                att["agent"][name].append(float(a[:, torch.from_numpy(point_patch_mask(mc, row, col))].sum(-1).max()))
                if bool(valid[tick]):
                    row, col = native_pixel(centroid[tick].tolist(), mc, panel_rows)
                    att["block"][name].append(float(a[:, torch.from_numpy(point_patch_mask(mc, row, col))].sum(-1).max()))
        for tick in range(0, T, tick_stride):
            feature_rows.append(pooled[tick].numpy()); agent_rows.append(proprio[tick, :2].astype(np.float64)); group_rows.append(meta["family_id"])
            block_rows.append(centroid[tick].numpy() if bool(valid[tick]) else np.array([np.nan, np.nan]))
            if fused is not None:
                fused_rows.append(fused[tick].numpy())
        cue_tick_tokens[episode_id] = tokens[0, 0][cue_mask].float().numpy().reshape(-1); cue_tick_pooled[episode_id] = pooled[0].numpy()
        cue_tick_panel_mean[episode_id] = tokens[0, 0][cue_mask].float().mean(dim=0).numpy()  # the input of a region-mean reserved channel
        if fused is not None:
            cue_tick_fused[episode_id] = fused[0].numpy()
        rendered, true = render_next_panel(model, config, rgb, proprio, actions, region, ticks=render_ticks)
        render_panels[episode_id] = (rendered.numpy(), true.numpy())
    readings = {"patches": n_patches, "heads": heads, "cue_patch_count": int(cue_mask.sum()), "uniform_cue_share": uniform_share}
    readings["attention"] = {"cue_mass_by_head": {name: [summarize(v)["mean"] for v in per_head] for name, per_head in att["cue"].items()},
                             "effective_patches_by_head": {name: [summarize(v)["mean"] for v in per_head] for name, per_head in att["effective"].items()},
                             "agent_mass_max_head": {name: summarize(v)["mean"] for name, v in att["agent"].items()},
                             "block_mass_max_head": {name: summarize(v)["mean"] for name, v in att["block"].items()}}
    for name in ticks:
        masses = readings["attention"]["cue_mass_by_head"][name]
        readings["attention"][f"cue_mass_max_{name}"] = max(m for m in masses if m is not None) if any(m is not None for m in masses) else None
        readings["attention"][f"cue_mass_mean_{name}"] = float(np.mean([m for m in masses if m is not None])) if any(m is not None for m in masses) else None
    token_sep, pooled_sep, fused_sep, ratios, error_ratio = [], [], [], [], []
    reserved = int(getattr(mc, "pool_reserved_width", 0) or 0); shared_sep, reserved_sep, panel_mean_sep = [], [], []
    for side0, side1 in pairs:
        if side0 not in cue_tick_tokens or side1 not in cue_tick_tokens:
            continue
        token_sep.append(relative_separation(cue_tick_tokens[side0], cue_tick_tokens[side1]))
        panel_mean_sep.append(relative_separation(cue_tick_panel_mean[side0], cue_tick_panel_mean[side1]))
        pooled_sep.append(relative_separation(cue_tick_pooled[side0], cue_tick_pooled[side1]))
        if reserved:  # the pooled feature's shared slice (the learned-query pool) and its reserved slice (the region channel)
            shared_sep.append(relative_separation(cue_tick_pooled[side0][:-reserved], cue_tick_pooled[side1][:-reserved]))
            reserved_sep.append(relative_separation(cue_tick_pooled[side0][-reserved:], cue_tick_pooled[side1][-reserved:]))
        if side0 in cue_tick_fused and side1 in cue_tick_fused:
            fused_sep.append(relative_separation(cue_tick_fused[side0], cue_tick_fused[side1]))
        (r0, t0), (r1, t1) = render_panels[side0], render_panels[side1]
        true_difference = float(np.linalg.norm((t0[0] - t1[0]).reshape(-1)))
        if true_difference > 0:
            ratios.append(float(np.linalg.norm((r0[0] - r1[0]).reshape(-1))) / true_difference)
            floor = float(((t0[0] - t1[0]) ** 2).mean()) / 4.0
            error = 0.5 * (float(((r0[0] - t0[0]) ** 2).mean()) + float(((r1[0] - t1[0]) ** 2).mean()))
            error_ratio.append(error / floor if floor > 0 else None)
    readings["cue_tick"] = {"panel_token_pair_separation": summarize(token_sep), "panel_mean_pair_separation": summarize(panel_mean_sep), "pooled_pair_separation": summarize(pooled_sep), "fused_pair_separation": summarize(fused_sep)}
    if reserved:
        readings["cue_tick"]["shared_slice_pair_separation"] = summarize(shared_sep); readings["cue_tick"]["reserved_slice_pair_separation"] = summarize(reserved_sep)
        readings["cue_tick"]["reserved_width"] = reserved
    readings["render"] = {"pair_difference_ratio": summarize(ratios), "panel_error_over_pair_mean_floor": summarize(error_ratio), "prediction": "frame 1 from history <= 0 through the rolled belief and the pixel head"}
    X = np.asarray(feature_rows); groups = np.asarray(group_rows)
    agent_fit = ridge_regression_cv(X, np.asarray(agent_rows), groups)
    block_target = np.asarray(block_rows); keep = np.isfinite(block_target).all(1)
    block_fit = ridge_regression_cv(X[keep], block_target[keep], groups[keep]) if keep.sum() >= 4 else None
    fused_block_fit = ridge_regression_cv(np.asarray(fused_rows)[keep], block_target[keep], groups[keep]) if fused_rows and keep.sum() >= 4 else None
    readings["position_code"] = {"agent_canvas": agent_fit, "block_canvas": block_fit, "fused_block_canvas": fused_block_fit, "tick_stride": tick_stride,
                                 "agent_std_canvas": [float(v) for v in np.asarray(agent_rows).std(0)], "block_std_canvas": [float(v) for v in block_target[keep].std(0)] if keep.any() else None}
    return readings


def load_dev_episodes(episode_manifest, family_manifest, split, limit=None):
    episodes_meta = {e["episode_id"]: e for e in family_manifest["episodes"] if e["split"] == split}
    root = Path(episode_manifest["_path"]).parent
    episodes = {}
    for entry in episode_manifest["episodes"]:
        if entry["split"] != split or entry["episode_id"] not in episodes_meta:
            continue
        arrays = load_episode(root / entry["path"], expected_length=entry["length"])
        episodes[entry["episode_id"]] = {"rgb": arrays["rgb"], "proprio": arrays["proprio"], "actions": arrays["actions"], "meta": episodes_meta[entry["episode_id"]]}
        if limit and len(episodes) >= limit:
            break
    pairs_by_id = {}
    for episode_id, arrays in episodes.items():
        pairs_by_id.setdefault(arrays["meta"]["pair_id"], {})[int(arrays["meta"]["side"])] = episode_id
    pairs = [(p[0], p[1]) for p in pairs_by_id.values() if 0 in p and 1 in p]
    return episodes, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode-manifest", required=True); parser.add_argument("--family-manifest", required=True); parser.add_argument("--split", default="dev")
    parser.add_argument("--snapshot", action="append", default=[], help="NAME=PATH of a trained snapshot (repeatable)")
    parser.add_argument("--random-init", action="append", default=[], help="NAME=CONFIG_SNAPSHOT=SEED of an untrained model with that snapshot's configuration (repeatable)")
    parser.add_argument("--output", required=True); parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cue-region", default="0,64,0,64", help="y0,y1,x0,x1 pixel region of the cue panel"); parser.add_argument("--panel-rows", type=int, default=64)
    parser.add_argument("--blank-tick", type=int, default=2); parser.add_argument("--decision-tick", type=int, default=18)
    parser.add_argument("--tick-stride", type=int, default=3, help="every k-th recorded tick enters the position decodability fit")
    parser.add_argument("--render-ticks", type=int, default=2); parser.add_argument("--limit", type=int, default=0, help="read only the first N developer episodes (smoke tests)")
    parser.add_argument("--calibration-episodes", type=int, default=8, help="episodes whose prefix frames calibrate the pooled-feature standardization of random-init models")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    region = tuple(int(v) for v in args.cue_region.split(","))
    if len(region) != 4:
        raise ValueError("cue region must be y0,y1,x0,x1")
    episode_manifest = load_episode_manifest(args.episode_manifest); episode_manifest["_path"] = str(Path(args.episode_manifest).resolve())
    family_manifest = json.loads(Path(args.family_manifest).read_text(encoding="utf-8"))
    episodes, pairs = load_dev_episodes(episode_manifest, family_manifest, args.split, args.limit or None)
    if not episodes:
        raise ValueError("no episodes of the requested split")
    models = []
    for item in args.snapshot:
        name, path = item.split("=", 1); models.append((name, "snapshot", path, None))
    for item in args.random_init:
        name, path, seed = item.split("=", 2); models.append((name, "random_init", path, int(seed)))
    results = {}
    calibration = None
    for name, kind, path, seed in models:
        start = time.time()
        model, config = load_model(path) if kind == "snapshot" else random_model(path, seed)
        calibrated = False
        if kind == "random_init":
            if calibration is None:
                prefix = [torch.from_numpy(arrays["rgb"][:args.decision_tick + 1].astype(np.float32) / 255.0) for arrays in list(episodes.values())[:args.calibration_episodes]]
                calibration = torch.cat(prefix, dim=0).unsqueeze(0)
            calibrated = calibrate_standardization(model, calibration)
        readings = read_model(model, config, episodes, pairs, region=region, blank_tick=args.blank_tick, decision_tick=args.decision_tick, panel_rows=args.panel_rows, tick_stride=args.tick_stride, render_ticks=args.render_ticks)
        binding = {"kind": kind, "config_snapshot": str(path), "manifest_sha256": sha256_file(Path(path) / "manifest.json") if (Path(path) / "manifest.json").exists() else None, "config_sha256": sha256_file(Path(path) / "config.json"), "seed": seed, "standardization_calibrated": calibrated}
        results[name] = {"binding": binding, "readings": readings, "seconds": round(time.time() - start, 1)}
        print(json.dumps({"model": name, "seconds": results[name]["seconds"], "cue_mass_max_cue": readings["attention"]["cue_mass_max_cue"], "pooled_pair_separation": readings["cue_tick"]["pooled_pair_separation"]["median"],
                          "render_ratio": readings["render"]["pair_difference_ratio"]["median"], "block_rmse": (readings["position_code"]["block_canvas"] or {}).get("rmse")}), flush=True)
        del model
    report = {"schema_version": 1, "script_sha256": sha256_file(__file__), "episode_manifest_sha256": sha256_file(args.episode_manifest), "family_manifest_sha256": sha256_file(args.family_manifest), "split": args.split,
              "episodes": len(episodes), "pairs": len(pairs), "cue_region": list(region), "panel_rows": args.panel_rows, "blank_tick": args.blank_tick, "decision_tick": args.decision_tick, "tick_stride": args.tick_stride, "models": results}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": args.output, "models": len(results)}))


if __name__ == "__main__":
    main()
