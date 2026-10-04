"""Development-split one/multistep prediction, persistence and action intervention."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import torch
from torch.utils.data import default_collate
from aistheion.data import WindowDataset
from aistheion.model import ModelConfig,AistheionModel
from aistheion.engine import write_json
from aistheion.training.checkpoints import verify_snapshot, load_weights


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.checkpoint.is_dir():
        verify_snapshot(args.checkpoint)
        contract=json.loads((args.checkpoint/"config.json").read_text(encoding="utf-8"))
        model=AistheionModel(ModelConfig(**contract["model"])).eval()
        load_weights(args.checkpoint,model)
    else:
        state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
        contract=state["contract"]
        model=AistheionModel(ModelConfig(**contract["model"])).eval()
        model.load_state_dict(state["model"])
    ds=WindowDataset(args.manifest,"dev",contract["context_length"],normalize=False)
    if contract["dataset_hash"]!=ds.manifest_hash or contract["normalize"]:
        raise ValueError("checkpoint data/preprocessing contract mismatch")
    prefix=8
    horizons=[1,4,8]
    if ds.context_length < prefix+max(horizons)-1:
        raise ValueError("evaluation requires >=15 transitions")
    rows=[]
    started=time.perf_counter()
    with torch.no_grad():
        for begin in range(0,len(ds),4):
            batch=default_collate([ds[i] for i in range(begin,min(begin+4,len(ds)))])
            rgb,prop,actions=batch["rgb"],batch["proprio"],batch["actions"]
            prev=torch.cat([torch.zeros_like(actions[:,:1]),actions[:,:prefix-1]],1)
            belief,policy,_=model.observe(rgb[:,:prefix],prop[:,:prefix],prev)
            candidates=actions[:,prefix-1:prefix-1+max(horizons)]
            rollout=model.imagine(belief[:,-1],candidates)
            intervention=model.imagine(belief[:,-1],candidates.flip(1))
            for h in horizons:
                target_rgb=rgb[:,prefix+h-1]
                target_prop=prop[:,prefix+h-1]
                rows.append({"horizon":h,"windows":len(rgb),
                    "next_rgb_mse":float((rollout["rgb"][:,h-1]-target_rgb).square().mean()),
                    "next_proprio_mse":float((rollout["proprio"][:,h-1]-target_prop).square().mean()),
                    "persistence_rgb_mse":float((rgb[:,prefix-1]-target_rgb).square().mean()),
                    "persistence_proprio_mse":float((prop[:,prefix-1]-target_prop).square().mean()),
                    "reversed_action_proprio_mse":float((intervention["proprio"][:,h-1]-target_prop).square().mean())})
    aggregates=[]
    for h in horizons:
        chosen=[r for r in rows if r["horizon"]==h]
        total=sum(r["windows"] for r in chosen)
        aggregates.append({"horizon":h,"windows":total,**{k:sum(r[k]*r["windows"] for r in chosen)/total
               for k in chosen[0] if k not in {"horizon","windows"}}})
    result={"status":"run-complete","split":"dev","evidence_tier":"public_data" if ds.manifest["evidence_tier"]=="public_data" else "engineering_fixture",
            "source_manifest_sha256":ds.manifest_hash,"checkpoint":str(args.checkpoint),"prefix_observations":prefix,
            "seconds":time.perf_counter()-started,"metrics":aggregates,
            "limitations":["untrained/short-trained engineering baseline; not a scientific arm",
               "reversed future actions are an off-policy intervention, not a retrained baseline",
               "no official benchmark control evaluation; dev only, no final test access"]}
    write_json(args.output,result)
    print(json.dumps(aggregates))


if __name__=="__main__":
    main()
