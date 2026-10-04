"""Registered fresh grouped native trajectories; no learned model or evaluation reuse."""
from pathlib import Path
import argparse, hashlib, json, sys, time
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from aistheion.diagnostics.paired_native import (
    paired_candidates, state_key, protected_identities, claim_identity, payload_hash,
)
from aistheion.environments.pusht import make_pusht, array_hash
from aistheion.control.cost_diagnostics import target_coordinates, command_to_absolute_target
from aistheion.control.block_goal import qualified_target
from aistheion.diagnostics.native_probe import history_features


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, x):
    with Path(p).open("x", encoding="utf-8") as f:
        json.dump(x, f, indent=2, allow_nan=False)


class Collector:
    def __init__(self, registration):
        self.reg = registration
        self.env = make_pusht(horizon=32, resolution=96, action_mode="reject")
        self.protected_states, self.protected_images, self.protected_seeds = set(), set(), set()
        for path in registration["protected_evidence"]:
            states, images, seeds = protected_identities(read(ROOT/path))
            self.protected_states |= states; self.protected_images |= images; self.protected_seeds |= seeds
        self.state_owners, self.image_owners, self.labels = {}, {}, {}
        self.reset_counter = 0

    def inspect(self, actor, group):
        state = np.array(self.env.env._get_obs(), dtype=float)
        image = array_hash(actor.rgb)
        claim_identity(state_key(state), group, self.state_owners, self.protected_states)
        claim_identity(image, group, self.image_owners, self.protected_images)
        if image not in self.labels:
            self.labels[image] = qualified_target(actor.rgb)
        label = self.labels[image]
        centroid = label["centroid"] if label["centroid"] is not None else [np.nan, np.nan]
        return {"state": state.tolist(), "rgb_sha256": image, "label_valid": bool(label["accepted"]),
                "label_spread": label["threshold_spread"]}, np.array(centroid, float)

    def prefix(self, case):
        if case["seed"] in self.protected_seeds:
            raise ValueError("protected seed reused")
        self.reset_counter += 1
        group = case["group_id"]
        actor, goal = self.env.reset(seed=case["seed"],
            episode_id=f"{group}-reset{self.reset_counter}",
            options={"state": np.array(case["state"]), "goal_state": np.array(case["goal_state"])})
        if state_key(case["goal_state"]) in self.protected_states or goal.goal_id in self.protected_images:
            raise ValueError("protected goal reused")
        targets, _ = target_coordinates(actor.proprio[:2], np.array(case["prefix_delta"])[None]/40)
        rgb, proprio, traces, centroids, actions = [], [], [], [], []
        for i in range(3):
            trace, centroid = self.inspect(actor, group)
            rgb.append(np.array(actor.rgb)); proprio.append(np.asarray(actor.proprio[:2], np.float32)/256-1)
            traces.append(trace); centroids.append(centroid)
            if i < 2:
                out = self.env.step(command_to_absolute_target(targets[0], actor.proprio[:2]))
                if self.env.ended:
                    raise ValueError("prefix terminated before anchor")
                actions.append(np.asarray(out.trace["PD_target_canvas_xy"], np.float32)/256-1)
                actor = out.actor
        return actor, {"prefix_rgb": np.array(rgb), "prefix_proprio": np.array(proprio),
            "prefix_actions": np.array(actions), "prefix_centroid": np.array(centroids),
            "prefix_valid": np.array([x["label_valid"] for x in traces])}, traces

    def group(self, case, candidate_indices=None):
        actor, prefix, prefix_trace = self.prefix(case)
        names, relative = paired_candidates(case["candidate_seed"])
        targets, requested = target_coordinates(actor.proprio[:2], relative)
        selected = list(range(len(names))) if candidate_indices is None else list(candidate_indices)
        pictures, positions, actions, labels, valid, endings, traces = [], [], [], [], [], [], []
        maxaction = 0.
        for k in selected:
            actor, replay, repeated = self.prefix(case)
            if payload_hash(replay) != payload_hash(prefix) or repeated != prefix_trace:
                raise ValueError("same-state prefix replay differs")
            frames, props, applied, coords, flags, ended, trace = [], [], [], [], [], [], []
            for tick, target in enumerate(targets[k]):
                out = self.env.step(command_to_absolute_target(target, actor.proprio[:2]))
                actor = out.actor
                entry, centroid = self.inspect(actor, case["group_id"])
                a = np.asarray(out.trace["PD_target_canvas_xy"], np.float32)/256-1
                maxaction = max(maxaction, float(np.max(abs(a-requested[k, tick].numpy()))))
                if maxaction > 2e-6:
                    raise ValueError("executed action differs from registered absolute target")
                entry.update(action=a.tolist(), terminated=bool(out.trace["terminated"]),
                    truncated=bool(out.trace["truncated"]))
                trace.append(entry)
                frames.append(np.array(actor.rgb)); props.append(np.asarray(actor.proprio[:2], np.float32)/256-1)
                applied.append(a); coords.append(centroid); flags.append(entry["label_valid"])
                ended.append([entry["terminated"], entry["truncated"]])
                if self.env.ended and tick != 3:
                    raise ValueError("incomplete registered four-action sequence; preserve failed run")
            pictures.append(frames); positions.append(props); actions.append(applied)
            labels.append(coords); valid.append(flags); endings.append(ended)
            traces.append({"candidate": k, "name": names[k], "trace": trace})
        arrays = {**prefix, "future_rgb": np.array(pictures, dtype=np.uint8),
            "future_proprio": np.array(positions, dtype=np.float32),
            "actions": np.array(actions, dtype=np.float32), "future_centroid": np.array(labels),
            "future_valid": np.array(valid, dtype=bool), "endings": np.array(endings, dtype=bool),
            "relative_candidates": relative[selected], "candidate_index": np.array(selected),
            "timestamps": np.arange(7, dtype=np.float64)*.1}
        metadata = {"group_id": case["group_id"], "role": case["role"], "family": case["family"],
            "seed": case["seed"], "candidate_seed": case["candidate_seed"], "candidates": len(selected),
            "prefix_trace": prefix_trace, "candidate_traces": traces, "max_action_error": maxaction,
            "content_sha256": payload_hash(arrays)}
        return arrays, metadata


def run(reg, output):
    collector = Collector(reg)
    rows, features = [], []
    started = time.time()
    try:
        for case in reg["cases"]:
            arrays, evidence = collector.group(case)
            path = output/(case["group_id"]+".npz")
            np.savez_compressed(path, **arrays)
            save(output/(case["group_id"]+".json"), evidence)
            good = arrays["prefix_valid"].all() & arrays["future_valid"][:, -1]
            hist = history_features(arrays["prefix_centroid"], arrays["prefix_proprio"], arrays["prefix_actions"])
            for i in range(49):
                features.append((case["group_id"], case["role"], case["family"], i,
                    hist, arrays["actions"][i].reshape(-1),
                    arrays["future_centroid"][i,-1]-arrays["prefix_centroid"][-1], bool(good[i])))
            row = {k:evidence[k] for k in ("group_id","role","family","seed","candidate_seed","candidates","max_action_error","content_sha256")}
            row.update(path=path.name, sha256=sha(path), receipt_sha256=sha(output/(case["group_id"]+".json")),
                prefix_labels_valid=bool(arrays["prefix_valid"].all()),
                endpoint_labels_valid=int(good.sum()), frame_labels_valid=int(arrays["future_valid"].sum()),
                moving5_count=int(np.sum(good & (np.linalg.norm(arrays["future_centroid"][:,-1]-arrays["prefix_centroid"][-1],axis=1)>5))),
                terminal_transitions=int(arrays["endings"].any(axis=-1).sum()))
            rows.append(row)
            print(json.dumps({"phase":"collection","groups":len(rows),"role":row["role"],
                "valid_endpoints":row["endpoint_labels_valid"],"moving5":row["moving5_count"]}),flush=True)
    finally:
        collector.env.close()
    data = {"group":np.array([f[0] for f in features]),"role":np.array([f[1] for f in features]),
        "family":np.array([f[2] for f in features]),"candidate":np.array([f[3] for f in features]),
        "history":np.stack([f[4] for f in features]),"future":np.stack([f[5] for f in features]),
        "target":np.stack([f[6] for f in features]),"valid":np.array([f[7] for f in features])}
    np.savez_compressed(output/"features.npz",**data)
    result={"schema":"aistheion.paired-native.v1","status":"collected","groups":rows,
        "registered_case_count":len(reg["cases"]),"trajectories":len(features),
        "new_control_transitions":len(features)*4,"prefix_observations_per_group":3,
        "features_sha256":sha(output/"features.npz"),"source_evidence":collector.env.source_evidence,
        "protected_state_count":len(collector.protected_states),"protected_rgb_count":len(collector.protected_images),
        "protected_collisions":0,"cross_group_collisions":0,
        "elapsed_seconds":time.time()-started}
    save(output/"manifest.json",result)


def replay(reg, source, output):
    """Fresh-process subset replay fixed before collection, with all72 initial groups."""
    old=read(source/"manifest.json");collector=Collector(reg);checked=0;started=time.time()
    try:
        for case,row in zip(reg["cases"],old["groups"]):
            path=source/row["path"]
            if sha(path)!=row["sha256"] or sha(source/(case["group_id"]+".json"))!=row["receipt_sha256"]:
                raise ValueError("collected artifact hash changed")
            arrays,evidence=collector.group(case,reg["replay_candidates"])
            with np.load(path,allow_pickle=False) as original:
                for key,value in arrays.items():
                    expected=original[key]
                    if key in ("future_rgb","future_proprio","actions","future_centroid","future_valid","endings","relative_candidates","candidate_index"):
                        expected=expected[reg["replay_candidates"]]
                    if not np.array_equal(value,expected,equal_nan=True):
                        raise ValueError("fresh replay array changed: "+key)
            prior=read(source/(case["group_id"]+".json"))
            if evidence["prefix_trace"]!=prior["prefix_trace"]:
                raise ValueError("prefix trace changed")
            for replayed,k in zip(evidence["candidate_traces"],reg["replay_candidates"]):
                if replayed!=prior["candidate_traces"][k]:
                    raise ValueError("candidate trace changed")
            checked+=len(reg["replay_candidates"])
            if checked%48==0:print(json.dumps({"phase":"replay","trajectories":checked}),flush=True)
    finally:collector.env.close()
    save(output/"replay.json",{"status":"PASS","groups":len(reg["cases"]),"trajectories":checked,
        "candidate_indices":reg["replay_candidates"],"all_selected_arrays_and_traces_exact":True,
        "source_manifest_sha256":sha(source/"manifest.json"),"elapsed_seconds":time.time()-started})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--replay",type=Path)
    args=ap.parse_args();reg=read(args.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned source/input changed: "+p)
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/"registration_receipt.json",{"sha256":sha(args.registration),"pins_verified":len(reg["pins"])})
    torch.set_num_threads(2)
    if args.replay:replay(reg,args.replay,args.output)
    else:run(reg,args.output)


if __name__=="__main__":main()
