"""Post-primary registered capacity/first-action controls; no causal claims."""
from pathlib import Path
import argparse,json,hashlib,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from aistheion.diagnostics.block_support import temporal_examples,select_probe,score_prediction,bootstrap_gain

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True);a=ap.parse_args();reg=read(a.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior supplementary registration required")
    for p,h in reg["pins"].items():
        if sha(ROOT/p)!=h:raise ValueError("identity changed")
    parent=read(ROOT/reg["primary_registration"]);manifest=read(ROOT/parent["manifest"])
    rolemap={e:k for k,ids in parent["partitions"].items() for e in ids}
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    blocks=[];opened=[]
    with np.load(ROOT/reg["labels"],allow_pickle=False) as cache:
        for r in manifest["episodes"]:
            if r["split"]!="train":continue
            p=(ROOT/parent["manifest"]).parent/r["path"]
            if sha(p)!=r["sha256"]:raise ValueError("training episode changed")
            with np.load(p,allow_pickle=False) as arrays:
                d=temporal_examples(cache[r["episode_id"]+"_centroid"],cache[r["episode_id"]+"_valid"],
                    arrays["proprio"],arrays["actions"],4,4)
            opened.append(r["episode_id"])
            if d is None:continue
            d["episode"]=np.repeat(r["episode_id"],len(d["anchor"]));d["role"]=np.repeat(rolemap[r["episode_id"]],len(d["anchor"]))
            blocks.append(d)
    d={k:np.concatenate([v[k] for v in blocks]) for k in blocks[0]}
    future=d["future"];x=d["history"];audit=d["role"]=="audit"
    first=np.tile(future.reshape(-1,4,2)[:,0],(1,4))
    arms={"history_zero_slots":np.c_[x,np.zeros_like(future)],
          "history_first_action":np.c_[x,first],"history_packed_future":np.c_[x,future]}
    result={"status":"running","scope":"registered after primary results; descriptive robustness only",
        "registration_sha256":sha(a.registration),"seeds":{},"opened_train_episodes":opened,
        "first_action_note":"Repeating action_t encodes only information available at t; target remains the recorded future, not a simulated held-action outcome.",
        "input_width":arms["history_zero_slots"].shape[1],"parameters":(arms["history_zero_slots"].shape[1]+1)*128+129*128+129*2}
    predictions={}
    for seed in reg["seeds"]:
        result["seeds"][str(seed)]={}
        for arm,features in arms.items():
            selected,_=select_probe(features,d["target"],d["role"],d["episode"],seed)
            item=selected["mlp"];pred=item["prediction"]
            predictions[f"{seed}_{arm}"]=pred
            result["seeds"][str(seed)][arm]={"selected":item["selected"],"candidates":item["candidates"],
                "audit":score_prediction(pred[audit],d["target"][audit],d["episode"][audit]),
                "moving5":score_prediction(pred[audit&(np.linalg.norm(d["target"],axis=1)>5)],
                    d["target"][audit&(np.linalg.norm(d["target"],axis=1)>5)],d["episode"][audit&(np.linalg.norm(d["target"],axis=1)>5)])}
            print(json.dumps({"seed":seed,"arm":arm,"complete":True}),flush=True)
        rows=result["seeds"][str(seed)];base=rows["history_zero_slots"]["audit"]["episode_mse"]
        result["seeds"][str(seed)]["gain"]={k:bootstrap_gain(base,rows[k]["audit"]["episode_mse"],seed) for k in ("history_first_action","history_packed_future")}
    predictions.update(target=d["target"],episode=d["episode"],role=d["role"])
    np.savez_compressed(a.output/"predictions.npz",**predictions)
    result["status"]="measured"
    with (a.output/"result.json").open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
