"""Cue availability probes on recorded partially observed episodes.

Every developer family holds a pair of episodes that share the scene, the targets and the scripted prefix and differ
only in which target the cue panel names. That pair is the instrument: along the model's path (the raw panel pixels,
the vision encoder's pooled features of the cue frames, the actor's belief right after the cue and at the decision
tick under teacher forcing over the recorded prefix) this script reads, for every feature set,

* the within-pair separation: the distance between the two sides' features relative to the feature magnitude, next
  to the across-family spread (different scenes) and the encoder's response to the panel itself (the cue frame
  against the blank-panel frame of the same episode); a separation at the float32 floor means the cue never entered
  that feature;
* a linear probe on the symmetrized within-pair differences (+(side 1 - side 0) labelled +1 and its mirror labelled
  -1), evaluated on outer folds grouped by family with the ridge strength chosen by an inner grouped fold: whether the
  cue is available in one family-invariant direction.

A randomly initialized model with the same configuration is read alongside to separate what training changed from
what the architecture gives. No environment is run.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aistheion.data import load_episode, load_manifest as load_episode_manifest  # noqa: E402
from aistheion.models import ModelConfig, AistheionModel  # noqa: E402
from aistheion.training.checkpoints import load_weights  # noqa: E402

LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
FEATURES = ("pixels_panel_tick0", "encoder_ticks_0_1", "encoder_tick_blank", "belief_tick_1", "belief_tick_5", "belief_tick_decision")
FLOAT32_FLOOR = 1e-6


def label_of(episode, field):
    """The pair label of an episode: a descriptor field, or the derived first / last cue value (the first cue is the
    right label for features taken at the cue ticks, since the conflict treatment's first cue is the opposite of the
    required target; the last cue equals the required target)."""
    if field == "first_cue_value":
        return int(episode["cue_values"][0])
    if field == "last_cue_value":
        return int(episode["cue_values"][-1])
    return int(episode[field])


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grouped_folds(groups, folds, seed):
    """Assign whole groups to folds (a permutation of the distinct groups, dealt round-robin)."""
    unique = sorted(set(groups))
    order = np.random.RandomState(seed).permutation(len(unique))
    fold_of_group = {unique[index]: position % folds for position, index in enumerate(order)}
    return np.array([fold_of_group[g] for g in groups])


def _ridge_fit(X, y, lam):
    n, d = X.shape
    if d <= n:
        return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)
    return X.T @ np.linalg.solve(X @ X.T + lam * np.eye(n), y)


def _standardize(train, test):
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True) + 1e-6
    return (train - mean) / std, (test - mean) / std


def _predict(scores):
    return np.where(scores >= 0, 1.0, -1.0)


def ridge_probe_cv(X, y, groups, *, lambdas=LAMBDAS, folds=8, seed=1211, strata=None):
    """Nested grouped cross-validation of a ridge classifier; the out-of-fold accuracy with its Wilson interval."""
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or y.shape != (X.shape[0],) or not set(np.unique(y)) <= {-1.0, 1.0}:
        raise ValueError("X must be [N,D] and y in {-1,+1} of length N")
    groups = np.asarray(groups)
    if groups.shape != (X.shape[0],):
        raise ValueError("groups must be one per sample")
    outer = grouped_folds(groups, folds, seed)
    correct = np.zeros(len(y), dtype=bool); chosen = []
    for k in range(folds):
        train, test = outer != k, outer == k
        if not test.any() or not train.any():
            continue
        inner = grouped_folds(groups[train], min(folds, 4), seed + 1)
        Xtr, ytr = X[train], y[train]
        scores = []
        for lam in lambdas:
            hits = 0; count = 0
            for j in range(inner.max() + 1):
                itr, ite = inner != j, inner == j
                if not ite.any() or not itr.any():
                    continue
                a, b = _standardize(Xtr[itr], Xtr[ite])
                hits += int((_predict(b @ _ridge_fit(a, ytr[itr], lam)) == ytr[ite]).sum()); count += int(ite.sum())
            scores.append(hits / max(1, count))
        lam = lambdas[int(np.argmax(scores))]; chosen.append(lam)
        a, b = _standardize(Xtr, X[test])
        correct[test] = _predict(b @ _ridge_fit(a, ytr, lam)) == y[test]
    n = int(len(y)); acc = float(correct.mean())
    z = 1.96; centre = (acc + z * z / (2 * n)) / (1 + z * z / n); half = z * math.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    result = {"accuracy": round(acc, 4), "n": n, "wilson95": [round(centre - half, 4), round(centre + half, 4)], "chance": 0.5, "folds": folds, "selected_lambdas": chosen}
    if strata is not None:
        strata = np.asarray(strata)
        result["by_stratum"] = {str(s): {"accuracy": round(float(correct[strata == s].mean()), 4), "n": int((strata == s).sum())} for s in sorted(set(strata.tolist()))}
    return result


def pair_contrast_probe(features, pairs, *, folds=8, seed=1211, lambdas=LAMBDAS, strata=None):
    """The symmetrized within-pair difference probe: +(side 1 - side 0) -> +1 and its mirror -> -1, grouped by family."""
    X, y, groups, st = [], [], [], []
    for (i0, i1, family, stratum) in pairs:
        d = features[i1] - features[i0]
        X.append(d); y.append(1.0); groups.append(family); st.append(stratum)
        X.append(-d); y.append(-1.0); groups.append(family); st.append(stratum)
    return ridge_probe_cv(np.stack(X), np.array(y), np.array(groups), lambdas=lambdas, folds=folds, seed=seed, strata=st if strata else None)


def separation_statistics(features, pairs, families, *, seed=1211, draws=2000):
    """Within-pair separation against the feature magnitude and the across-family spread."""
    X = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1); magnitude = float(np.median(norms))
    within = np.array([np.linalg.norm(X[i1] - X[i0]) for (i0, i1, _, _) in pairs])
    rng = np.random.RandomState(seed); families = np.asarray(families)
    across = []
    for _ in range(draws):
        i, j = rng.randint(0, len(X), size=2)
        if families[i] != families[j]:
            across.append(np.linalg.norm(X[i] - X[j]))
    across = np.array(across) if across else np.array([np.nan])
    return {"feature_magnitude_median": round(magnitude, 6), "within_pair_median": round(float(np.median(within)), 8), "within_pair_p90": round(float(np.percentile(within, 90)), 8),
            "within_pair_relative_median": round(float(np.median(within) / max(magnitude, 1e-12)), 8), "across_family_median": round(float(np.nanmedian(across)), 8),
            "across_family_relative_median": round(float(np.nanmedian(across) / max(magnitude, 1e-12)), 8), "within_over_across": round(float(np.median(within) / max(np.nanmedian(across), 1e-12)), 6), "float32_floor": FLOAT32_FLOOR}


def load_model(snapshot):
    config = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
    model = AistheionModel(ModelConfig(**config["model"]))
    load_weights(snapshot, model)
    return model.eval(), config


def parse_overrides(text):
    """'key=value;key=value' with JSON-typed values (a bare word stays a string)."""
    overrides = {}
    for item in filter(None, text.split(";")):
        key, value = item.split("=", 1)
        try:
            overrides[key] = json.loads(value)
        except json.JSONDecodeError:
            overrides[key] = value
    return overrides


def random_model(config_snapshot, seed, overrides=None):
    """An untrained model with the snapshot's configuration, optionally with configuration keys overridden."""
    config = json.loads((Path(config_snapshot) / "config.json").read_text(encoding="utf-8"))
    model_config = dict(config["model"]); model_config.update(overrides or {})
    torch.manual_seed(seed)
    return AistheionModel(ModelConfig(**model_config)).eval(), {**config, "model": model_config}


@torch.no_grad()
def calibrate_initial_standardization(model, frames_batches, passes=250):
    """Calibrate a data-dependent pooled-feature standardization on the given frames without training.

    ``initial``: the one-time fold happens on the first pooling call in training mode, the calibration frames
    playing the role of the first training batch. ``running``: the running mean and variance are updated by
    ``passes`` training-mode passes over the calibration frames (250 passes at momentum 0.1 leave less than 1e-11 of the initial estimate, which matters when the raw variance is 1e-6:
    a converged estimate). No parameter is trained; models without such an
    option are returned untouched.
    """
    kind = getattr(model.vision, "standardization", "none")
    frames = torch.cat(frames_batches, dim=0)
    if kind == "initial":
        if int(model.vision.initial_standardized) != 0:
            return False
        model.train(); model.vision(frames); model.eval()
        return int(model.vision.initial_standardized) != 0
    if kind == "running":
        if int(model.vision.running_batches) != 0:
            return False
        model.train()
        for _ in range(passes):
            model.vision(frames)
        model.eval()
        return int(model.vision.running_batches) == passes
    return False


@torch.inference_mode()
def episode_features(model, config, rgb, proprio, actions, *, decision_tick, panel_rows, blank_tick=2, extra_ticks=()):
    """Feature vectors of one episode along the model's path (teacher forcing over the recorded prefix; with
    ``extra_ticks`` the recorded route is teacher-forced further and the belief is read at those ticks too)."""
    T = max((decision_tick, *extra_ticks)) + 1
    frames = torch.from_numpy(rgb[:T].astype(np.float32) / 255.0).unsqueeze(0)
    prop = proprio[:T].astype(np.float32).copy()
    contract = config.get("sequence_contract", {})
    if contract.get("normalize_proprio", False):
        stats = config["normalization"]["proprio"]
        prop = (prop - np.asarray(stats["mean"], dtype=np.float32)) / np.asarray(stats["std"], dtype=np.float32)
    previous = np.zeros((T, actions.shape[-1]), dtype=np.float32); previous[1:] = actions[:T - 1]
    if contract.get("normalize_actions", False):
        stats = config["normalization"]["actions"]
        previous[1:] = (previous[1:] - np.asarray(stats["mean"], dtype=np.float32)) / np.asarray(stats["std"], dtype=np.float32)
    encoded = model.encode(frames)[0].float()
    belief, _, _ = model.observe(frames, torch.from_numpy(prop).unsqueeze(0), torch.from_numpy(previous).unsqueeze(0))
    belief = belief[0].float()
    vectors = {"pixels_panel_tick0": (rgb[0, :, :panel_rows].astype(np.float32) / 255.0).reshape(-1),
               "encoder_ticks_0_1": torch.cat((encoded[0], encoded[1])).numpy(), "encoder_tick_blank": encoded[blank_tick].numpy(),
               "belief_tick_1": belief[1].numpy(), "belief_tick_5": belief[5].numpy(), "belief_tick_decision": belief[decision_tick].numpy(),
               "_encoder_tick0": encoded[0].numpy()}
    for tick in extra_ticks:
        vectors[f"belief_tick_{tick}"] = belief[tick].numpy()
    return vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-manifest", required=True); parser.add_argument("--family-manifest", required=True); parser.add_argument("--split", default="dev")
    parser.add_argument("--snapshot", action="append", default=[], help="NAME=PATH of a trained snapshot (repeatable)")
    parser.add_argument("--random-init", action="append", default=[], help="NAME=CONFIG_SNAPSHOT:SEED of an untrained model with that snapshot's configuration (repeatable)")
    parser.add_argument("--output", required=True); parser.add_argument("--threads", type=int, default=4); parser.add_argument("--folds", type=int, default=8); parser.add_argument("--fold-seed", type=int, default=1211)
    parser.add_argument("--label-field", default="required_target", help="pair label: a descriptor field, or first_cue_value / last_cue_value derived from the treatment's cue values"); parser.add_argument("--blank-tick", type=int, default=2)
    parser.add_argument("--calibration-episodes", type=int, default=8, help="episodes whose prefix frames fold the initial pooled-feature standardization of random-init variants that request it")
    parser.add_argument("--belief-ticks", default="", help="comma-separated absolute ticks after the decision at which the belief is also read under teacher forcing of the recorded route (every episode must be that long)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    family = json.loads(Path(args.family_manifest).read_text(encoding="utf-8"))
    episodes = [e for e in family["episodes"] if e["split"] == args.split]
    if not episodes:
        raise ValueError("no episodes in the split")
    treatments = family["treatments"]; decisions = {t["decision_tick"] for t in treatments.values()}; rois = {tuple(t["cue_roi"]) for t in treatments.values()}
    if len(decisions) != 1 or len(rois) != 1:
        raise ValueError("treatments must share one decision tick and one cue panel")
    decision_tick = next(iter(decisions)); panel_rows = next(iter(rois))[1]
    manifest = load_episode_manifest(Path(args.episode_manifest)); records = {r["episode_id"]: r for r in manifest["episodes"]}
    models = {}
    for item in args.snapshot:
        name, path = item.split("=", 1); model, config = load_model(path); models[name] = (model, config, {"kind": "trained", "snapshot": path, "model_sha256": sha256_file(Path(path) / "model.safetensors")})
    for item in args.random_init:
        name, rest = item.split("=", 1); parts = rest.split(":")
        if len(parts) not in (2, 3):
            raise ValueError("--random-init takes NAME=CONFIG_SNAPSHOT:SEED[:key=value;key=value] with a colon-free snapshot path")
        path, seed = parts[0], int(parts[1]); overrides = parse_overrides(parts[2]) if len(parts) == 3 else {}
        model, config = random_model(path, seed, overrides); models[name] = (model, config, {"kind": "random_init", "config_snapshot": path, "seed": seed, "overrides": overrides, "calibrated": False})
    if not models:
        raise ValueError("at least one snapshot or random init is required")
    needs_calibration = [name for name, (model, _, _) in models.items() if (getattr(model.vision, "standardization", "none") == "initial" and int(model.vision.initial_standardized) == 0) or (getattr(model.vision, "standardization", "none") == "running" and int(model.vision.running_batches) == 0)]
    if needs_calibration:
        calibration = []
        for e in episodes[:args.calibration_episodes]:
            record = records[e["episode_id"]]
            arrays = load_episode(Path(args.episode_manifest).parent / record["path"], record["length"])
            calibration.append(torch.from_numpy(arrays["rgb"][:decision_tick + 1].astype(np.float32) / 255.0).unsqueeze(0))
        for name in needs_calibration:
            model, _, meta = models[name]
            meta["calibrated"] = calibrate_initial_standardization(model, calibration); meta["calibration_episodes"] = [e["episode_id"] for e in episodes[:args.calibration_episodes]]
            print("calibrated", name, meta["calibrated"], flush=True)
    extra_ticks = tuple(int(v) for v in args.belief_ticks.split(",") if v.strip())
    if any(t <= decision_tick for t in extra_ticks):
        raise ValueError("--belief-ticks must lie after the decision tick")
    feature_names = FEATURES + tuple(f"belief_tick_{t}" for t in extra_ticks)
    features = {name: {f: [] for f in feature_names + ("_encoder_tick0",)} for name in models}; labels = []; families = []; strata = []; index_of = {}
    started = time.time()
    for index, e in enumerate(episodes):
        record = records[e["episode_id"]]
        arrays = load_episode(Path(args.episode_manifest).parent / record["path"], record["length"])
        labels.append(label_of(e, args.label_field)); families.append(e["family_id"]); strata.append(e["treatment"]); index_of[e["episode_id"]] = index
        for name, (model, config, _) in models.items():
            vectors = episode_features(model, config, arrays["rgb"], arrays["proprio"], arrays["actions"], decision_tick=decision_tick, panel_rows=panel_rows, blank_tick=args.blank_tick, extra_ticks=extra_ticks)
            for f in feature_names + ("_encoder_tick0",):
                features[name][f].append(vectors[f])
        if (index + 1) % 16 == 0:
            print(f"episodes {index + 1}/{len(episodes)} {time.time() - started:.0f}s", flush=True)
    # pairs: the two sides of a pair (label 0 and label 1) in the same family and treatment
    by_pair = {}
    for e in episodes:
        by_pair.setdefault(e["pair_id"], []).append(e)
    pairs = []
    for pid, members in by_pair.items():
        if len(members) != 2 or {label_of(m, args.label_field) for m in members} != {0, 1}:
            raise ValueError(f"pair {pid} does not hold exactly one episode per label")
        m0 = next(m for m in members if label_of(m, args.label_field) == 0); m1 = next(m for m in members if label_of(m, args.label_field) == 1)
        if m0["family_id"] != m1["family_id"] or m0["treatment"] != m1["treatment"]:
            raise ValueError(f"pair {pid} mixes families or treatments")
        pairs.append((index_of[m0["episode_id"]], index_of[m1["episode_id"]], m0["family_id"], m0["treatment"]))
    results = {}; pixel = None
    for name, (_, _, meta) in models.items():
        results[name] = {"meta": meta, "features": {}}
        X0 = np.stack(features[name]["_encoder_tick0"]); Xb = np.stack(features[name]["encoder_tick_blank"])
        panel_response = np.linalg.norm(X0 - Xb, axis=1) / np.maximum(np.linalg.norm(X0, axis=1), 1e-12)
        results[name]["encoder_panel_response_relative_median"] = round(float(np.median(panel_response)), 8)
        for f in feature_names:
            X = np.stack(features[name][f])
            entry = {"dims": int(X.shape[1]), "separation": separation_statistics(X, pairs, families, seed=args.fold_seed), "pair_contrast_probe": pair_contrast_probe(X, pairs, folds=args.folds, seed=args.fold_seed, strata=True)}
            if f == "pixels_panel_tick0":
                if pixel is None:
                    pixel = entry
                continue
            results[name]["features"][f] = entry
        print(name, json.dumps({f: (v["separation"]["within_pair_relative_median"], v["pair_contrast_probe"]["accuracy"]) for f, v in results[name]["features"].items()}), "panel response", results[name]["encoder_panel_response_relative_median"], flush=True)
    report = {"schema_version": 1, "kind": "cue_availability_probes", "split": args.split, "episodes": len(episodes), "pairs": len(pairs), "label_field": args.label_field, "decision_tick": decision_tick, "panel_rows": panel_rows, "blank_tick": args.blank_tick,
              "families": len(set(families)), "folds": args.folds, "fold_seed": args.fold_seed, "lambdas": list(LAMBDAS), "features": list(feature_names), "belief_ticks": list(extra_ticks),
              "episode_manifest_sha256": manifest["manifest_sha256"], "family_manifest_file_sha256": sha256_file(args.family_manifest), "script_sha256": sha256_file(__file__),
              "pixels_panel_tick0": pixel, "models": results, "elapsed_seconds": round(time.time() - started, 1)}
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
