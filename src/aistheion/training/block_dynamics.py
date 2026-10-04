"""Frozen-coordinate dynamics branch with an image-target auxiliary objective.

This is a new training branch, not an exact continuation of the parent's
batch-standardized representation learning. Both arms freeze the same modules.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .engine import Trainer, digest_json, restore_rng
from ..models.objectives import latent_loss_terms, _loss_masks
from ..control.block_goal import qualified_target
from ..data import load_manifest, _episode_path


def module_hash(module):
    h=hashlib.sha256()
    for key,value in sorted(module.state_dict().items()):
        h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def freeze_coordinates(model):
    if model.config.target_mode != "online":
        raise ValueError("this branch requires the registered online T36 target")
    for name,param in model.named_parameters():
        param.requires_grad_(name.startswith(("transition.", "latent_predictor.")))
    model.eval()
    return [name for name,p in model.named_parameters() if p.requires_grad]


def block_prediction_loss(out, batch, readout):
    """H-step target at t+H; masks never turn padding into supervised data."""
    if readout.training or any(p.requires_grad for p in readout.parameters()):
        raise ValueError("readout must be frozen and in evaluation mode")
    _,_,_,selected=_loss_masks(batch)
    horizon=out["horizon"]
    target=batch["block_centroid"];valid=batch["block_centroid_valid"]
    expected=(*batch["actions"].shape[:2],)
    if target.shape != (expected[0],expected[1]+1,2) or valid.shape!=target.shape[:2] or valid.dtype!=torch.bool:
        raise ValueError("T+1 image centroid targets and boolean validity required")
    if target.device!=out["next_latent"].device or valid.device!=target.device:
        raise ValueError("target and prediction devices differ")
    mask=selected.unfold(1,horizon,1).all(-1)&valid[:,horizon:]
    if out["next_latent"].shape[:2]!=mask.shape:
        raise ValueError("prediction horizon and target alignment differ")
    if not mask.any():
        raise ValueError("no qualified H-step block targets")
    labels=target[:,horizon:][mask].detach().float()
    if not torch.isfinite(labels).all():
        raise ValueError("nonfinite selected image labels")
    # Frozen readout parameters still transmit gradients to predicted latents.
    with torch.autocast(out["next_latent"].device.type,enabled=False):
        xy=readout(out["next_latent"][mask].float())
        loss=((xy-labels)/256).square().mean()
    return loss,{"block_prediction":loss,"block_targets":loss.new_tensor(int(mask.sum())),
                 "block_rms_canvas":(loss.detach()*2).sqrt()*256}


class TargetWindowDataset(Dataset):
    """Train-only T36 window order, adding independent image-derived targets."""
    def __init__(self,manifest,parent_contract):
        self.path=Path(manifest);self.manifest=load_manifest(self.path)
        self.context_length=16;self.split="train";self.normalize=False
        self.manifest_hash=self.manifest["manifest_sha256"]
        self.normalization=parent_contract["normalization"]
        self.windows=[(r,s) for r in self.manifest["episodes"] if r["split"]=="train"
                      for s in range(0,r["length"]-15,8)]
        actual=digest_json([(r["episode_id"],s) for r,s in self.windows])
        if (parent_contract["dataset_hash"]!=self.manifest_hash or
            parent_contract["window_index_hash"]!=actual or parent_contract["normalize"] or
            parent_contract["context_length"]!=16):
            raise ValueError("parent training data contract differs")
        self.training_contract={"interface":"block-centroid-targets-v1","horizon":4,
            "labels":"largest-color-component; radii20/25/35; agreement5; component_fraction0.9",
            "source_split":"train","target_scale":256,"stride":8}
        self.opened=set();self._cache={}
    def __len__(self):return len(self.windows)
    def __getitem__(self,index):
        r,s=self.windows[index]
        path=_episode_path(self.path.parent,r["path"])
        if r["episode_id"] not in self._cache:
            if hashlib.sha256(path.read_bytes()).hexdigest()!=r["sha256"]:
                raise ValueError("episode hash changed")
            with np.load(path,allow_pickle=False) as a:
                arrays={k:a[k].copy() for k in ("rgb","proprio","actions")}
            self._cache[r["episode_id"]]=arrays;self.opened.add(r["path"])
        arrays=self._cache[r["episode_id"]];frames=arrays["rgb"][s:s+17]
        labels=[qualified_target(frame) for frame in frames]
        result={"rgb":torch.from_numpy(frames.astype(np.float32)/255),
                "proprio":torch.from_numpy(arrays["proprio"][s:s+17].copy()),
                "actions":torch.from_numpy(arrays["actions"][s:s+16].copy()),
                "block_centroid":torch.tensor([x["centroid"] if x["accepted"] else [0.,0.] for x in labels],dtype=torch.float32),
                "block_centroid_valid":torch.tensor([x["accepted"] for x in labels],dtype=torch.bool),
                "episode_id":r["episode_id"],"start_index":s}
        return result


class BlockDynamicsTrainer(Trainer):
    """Same engine update/recovery path with a contracted, frozen readout."""
    def __init__(self,model,dataset,readout,*,block_weight,parent_identity,**kwargs):
        if type(block_weight) not in (float,int) or not math.isfinite(block_weight) or block_weight<0:
            raise ValueError("finite nonnegative block weight required")
        names=freeze_coordinates(model)
        self.readout=readout.eval().requires_grad_(False)
        self.block_weight=float(block_weight)
        super().__init__(model,dataset,**kwargs)
        self.readout.to(self.device)
        self.contract["block_dynamics"]={"interface":"frozen-block-dynamics-v1",
            "weight":self.block_weight,"readout_sha256":module_hash(self.readout),
            "parent_identity":parent_identity,"trainable_parameter_names":names,
            "frozen_coordinate_mode":"eval_including_standardization_buffers",
            "auxiliary_precision":"fp32","target_normalizer":256,"horizon":model.config.prediction_horizon}
    def components(self,batch):
        self.model.eval();self.readout.eval()
        total,metrics,out=latent_loss_terms(self.model,batch,self.prediction_weight,
            self.policy_weight,self.objective,return_output=True)
        extra,diagnostics=block_prediction_loss(out,batch,self.readout)
        return total,extra,metrics,diagnostics,out
    def loss(self,batch):
        base,extra,metrics,diagnostics,_=self.components(batch)
        total=base+self.block_weight*extra if self.block_weight else base
        return total,{**metrics,**diagnostics,"base_total":base,"total":total}
    def load_state_dict(self,state):
        if module_hash(self.readout)!=self.contract["block_dynamics"]["readout_sha256"]:
            raise ValueError("frozen readout changed before resume")
        return super().load_state_dict(state)


def fork_parent_state(trainer,state,*,qualification_microbatch=False):
    """Explicit state transfer into a new branch; never bypass exact-resume checks.

    Parameter grouping retains frozen slots, so parent moments retain their
    original identities. Scheduler changes to constant parent terminal LR.
    """
    parent=state["contract"]
    if parent["model"]!=asdict(trainer.model.config) or not parent["grouped_weight_decay"]:
        raise ValueError("parent architecture/group ordering incompatible")
    for key in ("dataset_hash","window_index_hash","normalize","context_length","objective"):
        if parent[key]!=trainer.contract[key]:
            raise ValueError("parent branch data/objective changed: "+key)
    groups=state["optimizer"]["param_groups"]
    if len(groups)!=len(trainer.optimizer.param_groups):
        raise ValueError("optimizer grouping differs")
    for old,new in zip(groups,trainer.optimizer.param_groups):
        if len(old["params"])!=len(new["params"]):raise ValueError("optimizer parameter count differs")
        for ident,param in zip(old["params"],new["params"]):
            for key,value in state["optimizer"]["state"].get(ident,{}).items():
                if key!="step" and value.shape!=param.shape:raise ValueError("optimizer moment shape mismatch")
    trainer.optimizer.load_state_dict(deepcopy(state["optimizer"]))
    for group,base in zip(trainer.optimizer.param_groups,trainer.scheduler.base_lrs):
        if not math.isclose(group["lr"],base,rel_tol=1e-10):
            raise ValueError("branch LR must equal the parent terminal LR")
    sampler=deepcopy(state["sampler"])
    if sampler["batch_size"]!=trainer.stream.batch_size:
        if not qualification_microbatch:raise ValueError("parent batch size differs")
        sampler["batch_size"]=trainer.stream.batch_size
    trainer.stream.load_state_dict(sampler)
    # Parent BF16 has no active loss scaler; CPU FP32 is an engineering transfer.
    if state["scaler"]:raise ValueError("active parent loss scaler requires separate qualification")
    trainer.step_number=state["step"]
    transferred_rng=deepcopy(state["rng"])
    if torch.device(trainer.device).type != "cuda":transferred_rng["cuda"]=[]
    restore_rng(transferred_rng)
    trainer.contract["branch_transfer"]={"parent_step":state["step"],
        "parent_contract_sha256":digest_json(parent),"optimizer_moments":"preserved",
        "sampler_order_cursor":"preserved","qualification_microbatch":qualification_microbatch,
        "scheduler":"new constant schedule at parent terminal LR",
        "exact_parent_resume":False}
