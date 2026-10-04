"""Validate fresh grouped collection and fixed-scale support coverage, without fitting."""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from aistheion.diagnostics.action_support import observable_groups, nearest_distances
from aistheion.diagnostics.paired_native import payload_hash, protected_identities, state_key, claim_identity
from aistheion.diagnostics.native_probe import history_features
from aistheion.environments.pusht import array_hash


def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    with Path(p).open("x",encoding="utf-8") as f:json.dump(v,f,indent=2,allow_nan=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();reg=read(a.registration);manifest=read(a.data/"manifest.json")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("input/source changed: "+p)
    if read(a.data/"registration_receipt.json")["sha256"]!=sha(a.registration):
        raise ValueError("collection registration differs")
    if manifest["features_sha256"]!=sha(a.data/"features.npz"):raise ValueError("feature cache changed")
    a.output.mkdir(parents=True,exist_ok=False)
    protected_states,protected_images=set(),set()
    for p in reg["protected_evidence"]:
        states,images,_=protected_identities(read(ROOT/p));protected_states|=states;protected_images|=images
    owners,images={},{};checks=[];maxpd=0.;independent_rows=[]
    with np.load(a.data/"features.npz",allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    for case,row in zip(reg["cases"],manifest["groups"]):
        group=case["group_id"];path=a.data/row["path"];receipt=a.data/(group+".json")
        assert sha(path)==row["sha256"] and sha(receipt)==row["receipt_sha256"]
        evidence=read(receipt);assert evidence["group_id"]==group and row["role"]==case["role"]
        with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        assert payload_hash(arrays)==row["content_sha256"]
        assert set(arrays)=={"prefix_rgb","prefix_proprio","prefix_actions","prefix_centroid","prefix_valid",
            "future_rgb","future_proprio","actions","future_centroid","future_valid","endings",
            "relative_candidates","candidate_index","timestamps"}
        assert arrays["prefix_rgb"].shape==(3,3,96,96) and arrays["future_rgb"].shape==(49,4,3,96,96)
        assert arrays["prefix_rgb"].dtype==arrays["future_rgb"].dtype==np.uint8
        assert arrays["actions"].shape==(49,4,2) and np.isfinite(arrays["actions"]).all() and abs(arrays["actions"]).max()<=1
        np.testing.assert_array_equal(arrays["timestamps"],np.arange(7)*.1)
        history=history_features(arrays["prefix_centroid"],arrays["prefix_proprio"],arrays["prefix_actions"])
        for j,trace in enumerate(evidence["prefix_trace"]):
            assert array_hash(arrays["prefix_rgb"][j])==trace["rgb_sha256"]
            claim_identity(state_key(trace["state"]),group,owners,protected_states)
            claim_identity(trace["rgb_sha256"],group,images,protected_images)
            np.testing.assert_array_equal(arrays["prefix_proprio"][j],np.asarray(trace["state"][:2],np.float32)/256-1)
        endpoint=[]
        for k,candidate in enumerate(evidence["candidate_traces"]):
            before=np.array(evidence["prefix_trace"][-1]["state"],float)
            for t,trace in enumerate(candidate["trace"]):
                assert array_hash(arrays["future_rgb"][k,t])==trace["rgb_sha256"]
                claim_identity(state_key(trace["state"]),group,owners,protected_states)
                claim_identity(trace["rgb_sha256"],group,images,protected_images)
                np.testing.assert_array_equal(arrays["actions"][k,t],np.array(trace["action"],np.float32))
                np.testing.assert_array_equal(arrays["future_proprio"][k,t],np.asarray(trace["state"][:2],np.float32)/256-1)
                pos,vel=before[:2].copy(),before[-2:].copy();target=(np.array(trace["action"])+1)*256
                for _ in range(10):
                    vel+=(100*(target-pos)-20*vel)*.01;pos+=vel*.01
                after=np.array(trace["state"],float);maxpd=max(maxpd,float(np.max(abs(pos-after[:2]))));before=after
            endpoint.append(before[2:4])
            valid=bool(arrays["prefix_valid"].all() and arrays["future_valid"][k,-1])
            independent_rows.append((group,case["role"],k,history,arrays["actions"][k].reshape(-1),
                arrays["future_centroid"][k,-1]-arrays["prefix_centroid"][-1],valid))
        # Evaluation-only physical spread and image spread are kept separate.
        endpoint=np.array(endpoint);image=arrays["future_centroid"][:,-1]
        physical_diameter=float(np.linalg.norm(endpoint[:,None]-endpoint[None],axis=-1).max())
        image_diameter=float(np.linalg.norm(image[:,None]-image[None],axis=-1).max())
        checks.append({"group":group,"role":case["role"],"family":case["family"],
            "image_candidate_diameter":image_diameter,"physical_candidate_diameter":physical_diameter,
            "image_spread_ge5":image_diameter>=5,"moving5_count":row["moving5_count"],
            "valid_endpoints":row["endpoint_labels_valid"],"prefix_valid":row["prefix_labels_valid"]})
    assert len(checks)==72 and len(independent_rows)==3528
    for i,(group,role,k,h,f,y,valid) in enumerate(independent_rows):
        assert d["group"][i]==group and d["role"][i]==role and d["candidate"][i]==k and bool(d["valid"][i])==valid
        np.testing.assert_array_equal(d["history"][i],h)
        np.testing.assert_array_equal(d["future"][i],f)
        np.testing.assert_array_equal(d["target"][i],y)
    if maxpd>reg["qualification"]["pd_position_max"]:raise ValueError("native actuation mismatch")
    old=read(ROOT/reg["t48_result"])
    with np.load(ROOT/reg["source_features"],allow_pickle=False) as z:source={k:z[k].copy() for k in ("history","future","role")}
    with np.load(ROOT/reg["legacy_features"],allow_pickle=False) as z:
        rec=read(ROOT/reg["legacy_receipt"])["evidence"]["cases"]
        history=np.concatenate([z[f"case{i:02d}_coordinate_history"][:41,:18] for i,c in enumerate(rec) if c["primary"]])
        future=np.concatenate([z[f"case{i:02d}_belief_future"][:41,-8:] for i,c in enumerate(rec) if c["primary"]])
    source_groups=observable_groups(source["history"],source["future"])
    fresh_groups=observable_groups(d["history"],d["future"]);legacy=observable_groups(history,future)
    added=(d["role"]=="fit") & d["valid"];support={};distances={}
    for name,sx in source_groups.items():
        spec=old["support"][name];mean=np.array(spec["fit_mean"]);scale=np.array(spec["fit_scale"])
        reference=(sx[source["role"]=="fit"]-mean)/scale
        extra=(fresh_groups[name][added]-mean)/scale
        threshold=spec["cross_episode_q95_threshold"];support[name]={}
        for name2,query in (("fresh_calibration",fresh_groups[name][d["role"]=="calibration"]),
                            ("fresh_audit",fresh_groups[name][d["role"]=="audit"]),("legacy_native",legacy[name])):
            q=(query-mean)/scale
            before=nearest_distances(q,reference);new=nearest_distances(q,extra);after=np.minimum(before,new)
            assert np.all(after<=before+1e-12)
            support[name][name2]={"samples":len(q),"threshold":threshold,
                "source_flagged_fraction":float(np.mean(before>threshold)),
                "augmented_flagged_fraction":float(np.mean(after>threshold)),
                "source_median_distance":float(np.median(before)),
                "augmented_median_distance":float(np.median(after))}
            distances[name+"_"+name2+"_source"]=before;distances[name+"_"+name2+"_augmented"]=after
        print(json.dumps({"phase":"support","group":name}),flush=True)
    roles={}
    for role in ("fit","calibration","audit"):
        rows=[c for c in checks if c["role"]==role]
        roles[role]={"groups":len(rows),"trajectories":len(rows)*49,
            "valid_endpoint_fraction":sum(x["valid_endpoints"] for x in rows)/(len(rows)*49),
            "all_prefixes_valid":all(x["prefix_valid"] for x in rows),
            "groups_image_spread_ge5_fraction":float(np.mean([x["image_spread_ge5"] for x in rows])),
            "moving5_fraction":sum(x["moving5_count"] for x in rows)/(len(rows)*49)}
    cov=support["future_targets_relative_to_agent"]["fresh_audit"]
    gates={"integrity_and_protected_split":True,"actuator":maxpd<=reg["qualification"]["pd_position_max"],
        "labels":all(v["all_prefixes_valid"] and v["valid_endpoint_fraction"]>=reg["qualification"]["endpoint_valid_min"] for v in roles.values()),
        "fit_action_response":roles["fit"]["groups_image_spread_ge5_fraction"]>=reg["qualification"]["responsive_group_min"],
        "fresh_audit_action_support":cov["source_flagged_fraction"]-cov["augmented_flagged_fraction"]>=reg["qualification"]["support_drop_min"]}
    np.savez_compressed(a.output/"distances.npz",**distances)
    save(a.output/"audit.json",{"schema":"aistheion.paired-native-audit.v1","status":"measured",
        "registration_sha256":sha(a.registration),"source_manifest_sha256":sha(a.data/"manifest.json"),
        "gates":gates,"qualified_for_fixed_probe_pilot":all(gates.values()),"role_summary":roles,
        "max_pd_position_error":maxpd,"reconstructed_feature_rows":len(independent_rows),
        "protected_collisions":0,"cross_group_collisions":0,"support":support,"group_checks":checks,
        "distances_sha256":sha(a.output/"distances.npz"),
        "interpretation":"Adding reference points cannot increase nearest distance. Coverage reduction is descriptive, not learned-model or causal/control improvement."})


if __name__=="__main__":main()
