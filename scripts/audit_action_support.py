"""Preregistered train-only conversion/timing and native observable-support audit."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from aistheion.diagnostics.action_support import (
    pd_tick, pd_position_prediction, observable_groups, fit_support, score_support,
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def rms(x):
    return float(np.sqrt(np.mean(np.sum(np.asarray(x, float)**2, axis=-1))))


def conversion_and_timing(reg, roles):
    mp = ROOT/reg["manifest"]
    rows = [r for r in read(mp)["episodes"] if r["split"] == "train"]
    ids = [r["source_episode_index"] for r in rows]
    # The shared physical parquet contains all source episodes. Only train rows
    # are returned and inspected; dev/test episode NPZ payloads are never opened.
    table = pq.read_table(ROOT/reg["source_parquet"],
        columns=["episode_index", "frame_index", "action", "observation.state", "timestamp"],
        filters=[("episode_index", "in", ids)])
    index = np.array(table["episode_index"].to_pylist())
    frame = np.array(table["frame_index"].to_pylist())
    action = np.asarray(table["action"].to_pylist(), np.float32)
    state = np.asarray(table["observation.state"].to_pylist(), np.float32)
    stamp = np.asarray(table["timestamp"].to_pylist(), np.float32)
    if set(np.unique(index)) != set(ids):
        raise ValueError("train source filter mismatch")
    report = []
    errors = {role: {str(lag): [] for lag in (-1, 0, 1)} for role in ("fit", "calibration", "audit")}
    for row in rows:
        path = mp.parent/row["path"]
        if sha(path) != row["sha256"]:
            raise ValueError("train episode changed")
        take = np.flatnonzero(index == row["source_episode_index"])
        take = take[np.argsort(frame[take])]
        if not np.array_equal(frame[take], np.arange(row["length"]+1)):
            raise ValueError("source frame order mismatch")
        with np.load(path, allow_pickle=False) as d:
            for key, expected in (
                ("actions", action[take[:-1]]/np.float32(256)-np.float32(1)),
                ("proprio", state[take]/np.float32(256)-np.float32(1)),
                ("timestamps", stamp[take].astype(np.float64))):
                if not np.array_equal(d[key], expected):
                    raise ValueError("conversion differs: "+row["episode_id"]+" "+key)
        p, u = state[take].astype(float), action[take[:-1]].astype(float)
        role = roles[row["episode_id"]]
        item = {"episode": row["episode_id"], "role": role, "sha256": row["sha256"],
                "transitions": len(u), "exact_conversion": True,
                "dt_max_error": float(np.max(abs(np.diff(stamp[take].astype(float))-.1))),
                "target_minus_current_rms": rms(u-p[:-1]), "target_minus_next_rms": rms(u-p[1:]),
                "observed_motion_rms": rms(np.diff(p, axis=0)), "pd_lag_rms": {}}
        for lag in (-1, 0, 1):
            t, prediction = pd_position_prediction(p, u, lag)
            err = prediction-p[t+1]
            item["pd_lag_rms"][str(lag)] = rms(err)
            errors[role][str(lag)].append(err)
        report.append(item)
    aggregates = {}
    for role, lags in errors.items():
        selected = [r for r in report if r["role"] == role]
        aggregates[role] = {"episodes": len(selected),
            "transitions": sum(r["transitions"] for r in selected),
            "pd_lag_rms": {lag: rms(np.concatenate(err)) for lag, err in lags.items()},
            "episode_mean_pd_lag_rms": {lag: float(np.mean([r["pd_lag_rms"][lag] for r in selected])) for lag in lags},
            "episode_mean_target_minus_current_rms": float(np.mean([r["target_minus_current_rms"] for r in selected])),
            "episode_mean_target_minus_next_rms": float(np.mean([r["target_minus_next_rms"] for r in selected]))}
    return {"train_only": True, "source_returned_rows": len(index), "episodes": report,
            "summary": aggregates, "max_timestamp_dt_error": max(r["dt_max_error"] for r in report)}


def native_timing(reg):
    rows = read(ROOT/reg["native_traces"])["cases"]
    m, b = pd_tick()
    report = []
    for row in rows:
        errors, velocity_errors, reconstruction_errors = [], [], []
        anchor = np.array(row["anchor"]["state"], float)
        for candidate in row["diagnostic"]["candidates"][:41]:
            before = anchor.copy()
            for trace in candidate["trace"]:
                target = (np.array(trace["action"], float)+1)*256
                after = np.array(trace["state"], float)
                pv = m@np.stack((before[:2], before[-2:]))+b[:, None]*target
                errors.append(pv[0]-after[:2])
                velocity_errors.append(pv[1]-after[-2:])
                command = (target-before[:2])/100
                reconstruction_errors.append(before[:2]+command*100-target)
                before = after
        report.append({"case": row["case"]["id"], "family": row["case"]["family"],
            "primary": row["case"]["mode"] == "approach_prefix", "transitions": len(errors),
            "position_rms": rms(errors), "velocity_rms": rms(velocity_errors),
            "max_absolute_position_error": float(np.max(np.abs(errors))),
            "target_roundtrip_max_error": float(np.max(np.abs(reconstruction_errors)))})
    return {"cases": report, "max_position_error": max(r["max_absolute_position_error"] for r in report),
            "transition_count": sum(r["transitions"] for r in report)}


def summarize(distance, flagged, outside, groups, moving):
    groups, moving = np.asarray(groups), np.asarray(moving)
    return {"samples": len(distance), "groups": len(np.unique(groups)),
        "distance_median": float(np.median(distance)), "distance_p95": float(np.quantile(distance, .95)),
        "flagged_fraction": float(np.mean(flagged)), "outside_marginal_box_fraction": float(np.mean(outside)),
        "group_mean_flagged_fraction": float(np.mean([np.mean(flagged[groups == g]) for g in np.unique(groups)])),
        "moving5_count": int(moving.sum()),
        "moving5_flagged_fraction": float(np.mean(flagged[moving])) if moving.any() else None,
        "stationary5_flagged_fraction": float(np.mean(flagged[~moving])) if (~moving).any() else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    reg = read(args.registration)
    if reg["registered_unix"] >= time.time():
        raise ValueError("prior registration required")
    for path, digest in reg["pins"].items():
        if sha(ROOT/path) != digest:
            raise ValueError("pinned input changed: "+path)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    with np.load(ROOT/reg["train_features"], allow_pickle=False) as a:
        d = {k: a[k].copy() for k in a.files if k != "belief"}
    roles = {}
    for episode in np.unique(d["episode"]):
        role = np.unique(d["role"][d["episode"] == episode])
        if len(role) != 1:
            raise ValueError("cross-role episode")
        roles[str(episode)] = str(role[0])
    if {role: list(roles.values()).count(role) for role in set(roles.values())} != {"fit": 100, "calibration": 22, "audit": 22}:
        raise ValueError("frozen episode roles changed")
    conversion = conversion_and_timing(reg, roles)
    timing = native_timing(reg)
    print(json.dumps({"phase": "conversion_and_timing", "episodes": len(roles)}), flush=True)
    receipt = read(ROOT/reg["native_receipt"])
    if receipt["sha256"] != sha(ROOT/reg["native_features"]):
        raise ValueError("native cache receipt differs")
    nh, nf, case_ids, families, ny = [], [], [], [], []
    with np.load(ROOT/reg["native_features"], allow_pickle=False) as n:
        for i, case in enumerate(receipt["evidence"]["cases"]):
            if not case["primary"]:
                continue  # Reset-only cases have no real history; no padding.
            prefix = f"case{i:02d}"
            history = n[prefix+"_coordinate_history"][:41, :18]
            if not np.all(history == history[:1]):
                raise ValueError("candidate-dependent observation history")
            nh.append(history); nf.append(n[prefix+"_belief_future"][:41, -8:])
            ny.append(n[prefix+"_actual"][:41])
            case_ids.extend([case["id"]]*41); families.extend([case["family"]]*41)
    case_ids, families = np.array(case_ids), np.array(families)
    moving = np.linalg.norm(d["target"], axis=1) > 5
    native_moving = np.linalg.norm(np.concatenate(ny), axis=1) > 5
    train_groups = observable_groups(d["history"], d["future"])
    native_groups = observable_groups(np.concatenate(nh), np.concatenate(nf))
    fit_mask = d["role"] == "fit"
    results, arrays = {}, {"episode": d["episode"], "role": d["role"],
        "native_case": case_ids, "native_family": families, "train_moving5": moving, "native_moving5": native_moving}
    for name, values in train_groups.items():
        fit = fit_support(values[fit_mask], d["episode"][fit_mask])
        train_score = score_support(values, fit)
        native_score = score_support(native_groups[name], fit)
        item = {"dimension": values.shape[1], "fit_mean": fit["mean"].tolist(),
            "fit_scale": fit["scale"].tolist(), "fit_minimum": fit["minimum"].tolist(),
            "fit_maximum": fit["maximum"].tolist(), "cross_episode_q95_threshold": fit["threshold"],
            "corpus": {}, "native": summarize(*native_score, case_ids, native_moving), "families": {}, "cases": {}}
        for role in ("calibration", "audit"):
            mask = d["role"] == role
            item["corpus"][role] = summarize(*(s[mask] for s in train_score), d["episode"][mask], moving[mask])
        for label, group in (("families", families), ("cases", case_ids)):
            for value in np.unique(group):
                mask = group == value
                item[label][str(value)] = summarize(*(s[mask] for s in native_score), case_ids[mask], native_moving[mask])
        arrays[name+"_fit_loo"] = fit["loo"]
        for prefix, score in (("train", train_score), ("native", native_score)):
            for kind, value in zip(("distance", "flagged", "outside"), score):
                arrays[name+"_"+prefix+"_"+kind] = value
        results[name] = item
        print(json.dumps({"phase": "support", "group": name}), flush=True)
    np.savez_compressed(args.output/"scores.npz", **arrays)
    m, b = pd_tick()
    output = {"schema": "aistheion.action-support.v1", "status": "measured",
        "registration_sha256": sha(args.registration), "verified_pin_count": len(reg["pins"]),
        "started_unix": started, "elapsed_seconds": time.time()-started,
        "scope": "source-derived response and observational support; no causal/OOD/control-utility gate",
        "pd_matrix": m.tolist(), "pd_input": b.tolist(), "conversion": conversion,
        "native_cached_actuator": timing, "support": results,
        "scores_sha256": sha(args.output/"scores.npz")}
    save(args.output/"result.json", output)
    print(json.dumps({"status": "measured", "elapsed_seconds": output["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
