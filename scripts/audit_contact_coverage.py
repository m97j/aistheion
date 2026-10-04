"""Train-only visual proximity/motion audit with exact window-index accounting."""
from __future__ import annotations
import argparse,json,hashlib,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from aistheion.diagnostics.visual_contact import visual_statistics,interval_proxies,window_exposure,proxy_counts


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--progress",type=Path,required=True)
    args=parser.parse_args();reg=read(args.registration)
    if args.output.exists() or args.progress.exists() or reg["registered_unix"]>=time.time():
        raise ValueError("prior registration and new outputs required")
    if reg["schema"]!="aistheion.goal-contact-audit.v1":raise ValueError("unsupported registration")
    for group in ("source_sha256","corpus_input_sha256"):
        for p,h in reg[group].items():
            if sha(ROOT/p)!=h:raise ValueError("pinned identity changed: "+p)
    path=ROOT/reg["corpus_manifest"];manifest=read(path)
    selected=[r for r in manifest["episodes"] if r["split"]=="train"]
    report={"status":"running","registration_sha256":sha(args.registration),
      "manifest_file_sha256":sha(path),"canonical_manifest_sha256":manifest["manifest_sha256"],"split":"train","episode_files_opened":[],
      "started_unix":time.time(),"rows":[],"contact_labels_available":False}
    windows=[]
    try:
        for record in selected:
            episode=path.parent/record["path"]
            if sha(episode)!=record["sha256"]:raise ValueError("episode hash mismatch")
            # Never instantiate a dataset class that audits/loads other split files.
            with np.load(episode,allow_pickle=False) as arrays:
                rgb=arrays["rgb"];prop=arrays["proprio"];actions=arrays["actions"]
            length=record["length"]
            if len(rgb)!=length+1 or prop.shape!=(length+1,2) or actions.shape!=(length,2):
                raise ValueError("episode array contract mismatch")
            features=[visual_statistics(frame,xy*256+256) for frame,xy in zip(rgb,prop)]
            starts,weights=window_exposure(length,context=16,stride=8,horizon=4)
            windows.extend((record["episode_id"],s) for s in starts)
            row={"episode_id":record["episode_id"],"frames":len(rgb),"transitions":length,
                 "window_count":len(starts),"feature_series":{t:[f[t] for f in features] for t in ("20","25","35")},
                 "thresholds":{}}
            for threshold in ("20","25","35"):
                f=row["feature_series"][threshold];intervals=interval_proxies(f)
                movement10=interval_proxies(f,motion_distance=10.)
                row["thresholds"][threshold]={"found_frames":sum(x["found"] for x in f),
                     "all_H4":proxy_counts(intervals),"unique_exposed_H4":proxy_counts(intervals,weights>0),
                     "window_weighted_H4":proxy_counts(intervals,weights),
                     "motion10_all_H4":proxy_counts(movement10)}
            report["rows"].append(row);report["episode_files_opened"].append(record["path"])
            with args.progress.open("a",encoding="utf-8") as f:json.dump(row,f,allow_nan=False);f.write("\n")
            if len(report["rows"])%12==0:
                print(json.dumps({"completed_train_episodes":len(report["rows"]),
                      "elapsed_seconds":round(time.time()-report["started_unix"],1)}),flush=True)
        report["window_index_sha256"]=digest(windows)
        if len(windows)!=reg["training_window_count"] or digest(windows)!=reg["training_window_hash"]:
            raise ValueError("training exposure differs from the checkpoint window index")
        summary={"episodes":len(selected),"frames":sum(r["frames"] for r in report["rows"]),
                 "transitions":sum(r["transitions"] for r in report["rows"]),
                 "window_count":len(windows),"thresholds":{}}
        for t in ("20","25","35"):
            summary["thresholds"][t]={"found_frames":sum(r["thresholds"][t]["found_frames"] for r in report["rows"])}
            for kind in ("all_H4","unique_exposed_H4","window_weighted_H4","motion10_all_H4"):
                summary["thresholds"][t][kind]={k:sum(r["thresholds"][t][kind][k] for r in report["rows"])
                    for k in ("intervals","valid","near","motion","near_and_motion")}
        report["summary"]=summary;report["status"]="measured"
    except Exception as exc:
        report["status"]="failed";report["error"]={"type":type(exc).__name__,"message":str(exc)};raise
    finally:
        report["elapsed_seconds"]=time.time()-report["started_unix"]
        with args.output.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report["summary"],indent=2))


if __name__=="__main__":main()
