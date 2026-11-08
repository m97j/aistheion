"""Config-composed training with local recovery and opt-in remote persistence."""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time
import uuid

import torch
from torch.utils.data import default_collate

from ..data import materialize_rgb
from ..data import WindowDataset
from ..model import ModelConfig, AistheionModel, loss_terms, unique_parameters
from ..models.objectives import ObjectiveConfig
from .engine import (Trainer, RSSMonitor, digest_json, precision_context,
    rng_state, restore_rng, seed_all, sync, write_json)
from .checkpoints import (HubSyncConfig, save_snapshot, load_snapshot,
    load_weights, public_config, sync_snapshot)
from .tracking import Tracker, WandbConfig


def load_cue_labels(ds_cfg):
    """Per-episode cue indices from a family manifest (the field named by data.cue_label_field), or None."""
    path = ds_cfg.get("cue_labels_manifest")
    if not path:
        return None
    field = ds_cfg.get("cue_label_field", "required_target")
    family = json.loads(Path(path).read_text(encoding="utf-8"))
    return {e["episode_id"]: int(e[field]) for e in family["episodes"]}


def load_pair_ids(ds_cfg):
    """Per-episode pair ids from the same family manifest when data.pair_episodes is set, or None."""
    path = ds_cfg.get("cue_labels_manifest")
    if not path or not ds_cfg.get("pair_episodes", False):
        return None
    family = json.loads(Path(path).read_text(encoding="utf-8"))
    return {e["episode_id"]: str(e["pair_id"]) for e in family["episodes"]}


def make_dataset(ds_cfg, split):
    """Select the history contract explicitly; never truncate a cue prefix."""
    mode = ds_cfg.get("mode", "window")
    if mode == "window":
        return WindowDataset(ds_cfg["manifest"], split, ds_cfg["context_length"],
                             normalize=ds_cfg["normalize"], stride=ds_cfg["stride"],
                             cache_max_bytes=ds_cfg.get("cache_max_bytes",0),
                             rgb_transport=ds_cfg.get("rgb_transport","float32"))
    if mode == "reset_episode":
        from ..data import ResetEpisodeDataset
        return ResetEpisodeDataset(ds_cfg["manifest"], split, ds_cfg["context_length"],
                                   prefix_steps=ds_cfg["prefix_steps"], normalize=ds_cfg["normalize"],
                                   normalize_proprio=ds_cfg.get("normalize_proprio"),
                                   normalize_actions=ds_cfg.get("normalize_actions"),
                                   cache_max_bytes=ds_cfg.get("cache_max_bytes",0),
                                   rgb_transport=ds_cfg.get("rgb_transport","float32"), cue_labels=load_cue_labels(ds_cfg), pair_ids=load_pair_ids(ds_cfg))
    raise ValueError("data.mode must be window/reset_episode")


def validate_config(cfg):
    allowed_stages = {"joint_debug":(1.,1.), "behavior_cloning":(0.,1.), "predictive_debug":(1.,0.),
                      "latent_pretrain":(1.,0.), "latent_joint":(1.,1.)}
    if cfg["stage"]["name"] not in allowed_stages:
        raise ValueError("stage not implemented: published predictive/text alignment/RL require their own objectives")
    weights=(cfg["stage"]["prediction_weight"], cfg["stage"]["policy_weight"])
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in weights) or sum(weights)==0:
        raise ValueError("finite nonnegative loss weights with a positive objective required")
    if cfg["stage"]["name"]=="behavior_cloning" and weights[0]!=0:
        raise ValueError("BC stage must not silently include predictive training")
    if cfg["stage"]["name"]=="predictive_debug" and weights[1]!=0:
        raise ValueError("predictive_debug must not silently include policy training")
    objective = ObjectiveConfig(**cfg.get("objective", {}))
    if cfg["stage"]["name"].startswith("latent_"):
        if objective.name != "latent_sigreg" or weights[0] <= 0 or cfg["model"].get("latent_dim", 0) <= 0:
            raise ValueError("latent stages require latent_sigreg objective, positive prediction weight and latent_dim")
        if cfg["stage"]["name"] == "latent_pretrain" and weights[1] != 0:
            raise ValueError("latent_pretrain must not silently include policy training")
    elif objective.name != "pixel" and cfg["stage"]["name"] != "behavior_cloning":
        raise ValueError("debug stages require pixel objective; choose an explicit latent stage")
    if objective.name == "latent_sigreg" and weights[0] > 0 and cfg["train"]["batch_size"] < 2:
        raise ValueError("latent_sigreg requires microbatch >= 2")
    if cfg["model"].get("pixel_head") == "none" and ((weights[0] > 0 and objective.name == "pixel")
                                                     or objective.pixel_weight or objective.reconstruction_weight):
        raise ValueError("model.pixel_head='none' keeps no pixel head: pixel prediction and reconstruction terms need one")
    width_lr_base = cfg["optimizer"].get("width_lr_base")
    if width_lr_base is not None and (type(width_lr_base) is not int or width_lr_base <= 0):
        raise ValueError("optimizer.width_lr_base must be null or a positive integer (the base width of the learning-rate rule)")
    for name in ("steps","batch_size","accumulation_steps","eval_every","checkpoint_every","eval_batches"):
        if type(cfg["train"][name]) is not int or cfg["train"][name]<=0:
            raise ValueError(f"train.{name} must be a positive integer")
    if type(cfg["train"]["profile_warmup"]) is not int or not 0<=cfg["train"]["profile_warmup"]<cfg["train"]["steps"]:
        raise ValueError("profile warmup must be smaller than total steps")
    if cfg["optimizer"]["name"]!="adamw":
        raise ValueError("only AdamW implemented; another name is not an optimizer reproduction")
    if cfg.get("resume") and cfg.get("weights_from"):
        raise ValueError("exact resume and new-stage initialization are separate operations")
    if cfg["checkpoint"]["enabled"] and not cfg["checkpoint"]["repo_id"]:
        raise ValueError("Hub sync requires explicit repository")
    if cfg["tracking"]["resume"] and not cfg.get("resume"):
        raise ValueError("tracker resume requires a checkpoint with persisted run id")


def developer_metrics_of_snapshot(cfg, snapshot):
    """The developer metrics a training run under ``cfg`` logs at a checkpoint, recomputed from that snapshot's weights:
    the same datasets, trainer construction, batch count and batch size as the run. Used to recover a cycle end's logged
    developer loss when its per-step ledger was lost with a runtime (the checkpoint rule reads that value)."""
    validate_config(cfg)
    ds_cfg=cfg["data"]
    train=make_dataset(ds_cfg,"train")
    dev=make_dataset(ds_cfg,"dev")
    c=ModelConfig(**cfg["model"])
    trainer=Trainer(AistheionModel(c),train,seed=cfg["seed"],batch_size=cfg["train"]["batch_size"],
       lr=cfg["optimizer"]["lr"],weight_decay=cfg["optimizer"]["weight_decay"],
       clip_norm=cfg["optimizer"]["clip_norm"],grouped_weight_decay=cfg["optimizer"]["grouped_weight_decay"],
       accumulation_steps=cfg["train"]["accumulation_steps"],scheduler=cfg["scheduler"]["name"],
       warmup_steps=cfg["scheduler"]["warmup_steps"],total_steps=cfg["train"]["steps"],
       min_lr_ratio=cfg["scheduler"]["min_lr_ratio"],device=cfg["device"],precision=cfg["precision"],
       prediction_weight=cfg["stage"]["prediction_weight"],policy_weight=cfg["stage"]["policy_weight"],
       objective=cfg.get("objective"), paired=bool(cfg["train"].get("paired_batches", False)),
       width_lr_base=cfg["optimizer"].get("width_lr_base"))
    load_weights(snapshot,trainer.model)
    metrics=evaluate_developer(trainer,dev,max_batches=cfg["train"]["eval_batches"],batch_size=cfg["train"]["batch_size"])
    return {**metrics,"recomputed_from_snapshot":str(snapshot),"eval_batches":cfg["train"]["eval_batches"],"batch_size":cfg["train"]["batch_size"]}


@torch.no_grad()
def evaluate_developer(trainer, dataset, *, max_batches=8, batch_size=4):
    """Developer split only, deterministic finite subset; never used as test score."""
    if dataset.split!="dev":
        raise ValueError("training-time selection may only use developer split")
    saved_rng=rng_state()
    trainer.model.eval()
    sums, denominators, count={},{},0
    try:
        for begin in range(0,min(len(dataset),max_batches*batch_size),batch_size):
            batch=default_collate([dataset[i] for i in range(begin,min(begin+batch_size,len(dataset)))])
            if trainer.objective.name == "latent_sigreg" and trainer.prediction_weight > 0 and batch["actions"].shape[0] < 2:
                continue  # A singleton does not define the selected batch-marginal regularizer.
            batch=materialize_rgb({k:v.to(trainer.device) if torch.is_tensor(v) else v for k,v in batch.items()})
            with precision_context(trainer.device,trainer.precision):
                _,metrics=loss_terms(trainer.model,batch,trainer.prediction_weight,trainer.policy_weight,trainer.objective)
            n=batch["actions"].shape[0]
            def targets(key):
                return int(batch[key].sum()) if key in batch else int(batch["actions"].shape[0]*batch["actions"].shape[1])
            for key,value in metrics.items():
                scalar=float(value)
                if not math.isfinite(scalar): raise FloatingPointError("nonfinite developer metric")
                if key == "total":
                    continue  # Reconstruct after each component's correct aggregation.
                weight = (int(batch["cue_retention_ticks"]) if key.startswith("cue_") and "cue_retention_ticks" in batch else
                          int(batch["policy_loss_mask"].any(dim=1).sum()) if key == "bc_decision" and "policy_loss_mask" in batch else
                          targets("policy_loss_mask") if key in {"bc", "bc_mse"} else
                          targets("prediction_loss_mask") if key in {"latent_prediction", "next_rgb", "next_proprio"} else n)
                sums[key]=sums.get(key,0.)+scalar*weight
                denominators[key]=denominators.get(key,0)+weight
            count+=n
    finally:
        restore_rng(saved_rng)
        trainer.model.train()
    if count == 0:
        raise ValueError("developer selection has no complete objective-compatible batch")
    reduced={key:value/denominators[key] for key,value in sums.items()}
    total=trainer.policy_weight*reduced.get("bc",0.)+getattr(trainer.objective,"cue_retention_weight",0.)*reduced.get("cue_retention",0.)
    if trainer.prediction_weight:
        predictive=(reduced["latent_prediction"]+trainer.objective.sigreg_weight*reduced["sigreg"]
                    +getattr(trainer.objective,"variance_weight",0.)*reduced.get("variance_floor",0.)
                    if trainer.objective.name=="latent_sigreg" else reduced["next_rgb"]+reduced["next_proprio"])
        total+=trainer.prediction_weight*predictive
    return {"dev/total":total, **{"dev/"+key:value for key,value in reduced.items()}}


def run_experiment(cfg, output_dir=None):
    validate_config(cfg)
    torch.set_num_threads(cfg["threads"])
    seed_all(cfg["seed"])
    if output_dir is None:
        safe_name="".join(c for c in cfg["run_name"] if c.isalnum() or c in "-_")[:64]
        output_dir=Path(cfg["output_root"])/(safe_name+"-"+uuid.uuid4().hex[:10])
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=False)
    write_json(output_dir/"resolved_config.json",cfg)  # private operational config
    ds_cfg=cfg["data"]
    train=make_dataset(ds_cfg,"train")
    dev=make_dataset(ds_cfg,"dev")
    c=ModelConfig(**cfg["model"])
    sample=train[0]
    expected_hw = (getattr(c, "image_height", None) or c.image_size, c.image_size)
    if expected_hw!=tuple(sample["rgb"].shape[-2:]) or c.proprio_dim!=train.proprio_dim or c.action_dim!=train.action_dim:
        raise ValueError("model configuration disagrees with dataset dimensions")
    init_start=time.perf_counter()
    trainer=Trainer(AistheionModel(c),train,seed=cfg["seed"],batch_size=cfg["train"]["batch_size"],
       lr=cfg["optimizer"]["lr"],weight_decay=cfg["optimizer"]["weight_decay"],
       clip_norm=cfg["optimizer"]["clip_norm"],grouped_weight_decay=cfg["optimizer"]["grouped_weight_decay"],
       accumulation_steps=cfg["train"]["accumulation_steps"],scheduler=cfg["scheduler"]["name"],
       warmup_steps=cfg["scheduler"]["warmup_steps"],total_steps=cfg["train"]["steps"],
       min_lr_ratio=cfg["scheduler"]["min_lr_ratio"],device=cfg["device"],precision=cfg["precision"],
       prediction_weight=cfg["stage"]["prediction_weight"],policy_weight=cfg["stage"]["policy_weight"],
       objective=cfg.get("objective"), paired=bool(cfg["train"].get("paired_batches", False)), amp_init_scale=cfg.get("amp", {}).get("init_scale", 65536.),
       amp_max_retries=cfg.get("amp", {}).get("max_retries", 16), width_lr_base=cfg["optimizer"].get("width_lr_base"))
    trainer.contract["stage"]=cfg["stage"]["name"]
    trainer.contract["selection"]={"split":"dev","dataset_hash":dev.manifest_hash,
       "window_index_hash":digest_json([(r["episode_id"],s) for r,s in dev.windows]),
       "max_batches":cfg["train"]["eval_batches"],"batch_size":cfg["train"]["batch_size"],
       "eval_every":cfg["train"]["eval_every"],"metric":"dev/total","direction":"min"}
    trainer.contract["selection"]["singleton_policy"] = "skip-for-active-sigreg"
    trainer.contract["selection"]["aggregation"] = "component_MSE_by_valid_transition;other_statistics_by_episode;total_reconstructed"
    technical_config=public_config(trainer.contract)
    restored={}
    if cfg.get("weights_from"):
        load_weights(cfg["weights_from"],trainer.model)
    if cfg.get("resume"):
        # resume_across_runtimes: the snapshot may come from another host of the same kind (a session continued after
        # a lost runtime); the contract is compared without its runtime entry and the change is recorded in run.json.
        across=bool(cfg.get("resume_across_runtimes", False))
        restored=load_snapshot(cfg["resume"],trainer.model,trusted=True,expected_config=technical_config,ignore_runtime=across)
        trainer.load_state_dict(restored,ignore_runtime=across)
    if trainer.step_number>=cfg["train"]["steps"]:
        raise ValueError("checkpoint already reached this training plan's total steps")
    previous_tracking=restored.get("tracking",{})
    tracker=Tracker(WandbConfig(**cfg["tracking"]),technical_config,output_dir/"wandb",
                    persisted_run_id=previous_tracking.get("run_id"))
    tracker.last_step=previous_tracking.get("last_step",-1)
    best=previous_tracking.get("best_metric")
    best_step=previous_tracking.get("best_step")
    hub=HubSyncConfig(**cfg["checkpoint"])
    rows, checkpoints=[],[]
    init_seconds=time.perf_counter()-init_start
    overhead_seconds=0.
    start_step=trainer.step_number
    if str(cfg["device"]).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(cfg["device"])
    initial_metrics, initial_checkpoint_seconds = None, 0.
    try:
        if cfg["train"].get("save_initial", False) and not cfg.get("resume"):
            initial_tick=time.perf_counter()
            initial_metrics = evaluate_developer(trainer, dev,
                max_batches=cfg["train"]["eval_batches"], batch_size=cfg["train"]["batch_size"])
            state = trainer.state_dict()
            state["tracking"] = {**tracker.state_dict(), "best_metric": best, "best_step": best_step}
            snapshot = save_snapshot(output_dir/"checkpoints", step=0, model=trainer.model,
                                     trainer_state=state, config=technical_config)
            receipt = sync_snapshot(snapshot, hub, refs=())
            entry = {"step": 0, "snapshot": str(snapshot), "refs": [], "hub": receipt}
            checkpoints.append(entry)
            write_json(output_dir/"checkpoint_receipt_00000000.json", entry)
            write_json(output_dir/"initial_developer.json", initial_metrics)
            initial_checkpoint_seconds=time.perf_counter()-initial_tick
        with RSSMonitor() as rss, (output_dir/"metrics.jsonl").open("x",encoding="utf-8") as log:
            while trainer.step_number<cfg["train"]["steps"]:
                row=trainer.step()
                rows.append(row)
                tick=time.perf_counter()
                step=trainer.step_number
                final=step==cfg["train"]["steps"]
                new_best=False
                if step%cfg["train"]["eval_every"]==0 or final:
                    eval_metrics=evaluate_developer(trainer,dev,max_batches=cfg["train"]["eval_batches"],batch_size=cfg["train"]["batch_size"])
                    row.update(eval_metrics)
                    score=eval_metrics["dev/total"]
                    if best is None or score<best:
                        best,best_step,new_best=score,step,True
                tracker.log(row,step=step)
                log.write(json.dumps(row,allow_nan=False)+"\n")
                log.flush()
                if step%cfg["train"]["checkpoint_every"]==0 or final or new_best:
                    state=trainer.state_dict()
                    state["tracking"]={**tracker.state_dict(),"best_metric":best,"best_step":best_step}
                    snapshot=save_snapshot(output_dir/"checkpoints",step=step,model=trainer.model,
                                           trainer_state=state,config=technical_config)
                    refs=["latest"]+(["best"] if new_best else [])+(["final"] if final else [])
                    receipt=sync_snapshot(snapshot,hub,refs=tuple(refs))
                    entry={"step":step,"snapshot":str(snapshot),"refs":refs,"hub":receipt}
                    checkpoints.append(entry)
                    write_json(output_dir/f"checkpoint_receipt_{step:08d}.json",entry)
                overhead_seconds+=time.perf_counter()-tick
    finally:
        tracker.finish()
    warmup=min(cfg["train"]["profile_warmup"],max(len(rows)-1,0))
    steady=rows[warmup:]
    elapsed=sum(r["step_seconds"] for r in steady)
    profile={"status":"run-complete","scope":"single-process-eager","evidence_tier":train.manifest["evidence_tier"],
      "contract":technical_config,"runtime":trainer.contract["runtime"],"unique_total_parameters":unique_parameters(trainer.model),
      "measured_steps":len(steady),"warmup_steps_excluded":warmup,"mean_step_seconds":elapsed/len(steady),
      "transition_frames_per_second":sum(r["transition_frames"] for r in steady)/elapsed,
      "rss_peak_sampled_bytes":rss.peak,"rss_sample_interval_seconds":.005,
      "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated(cfg["device"]) if str(cfg["device"]).startswith("cuda") else None,
      "cuda_peak_reserved_bytes":torch.cuda.max_memory_reserved(cfg["device"]) if str(cfg["device"]).startswith("cuda") else None,
      "initialization_seconds":init_seconds,"evaluation_checkpoint_tracking_seconds":overhead_seconds,
      "mean_data_seconds":sum(r["data_seconds"] for r in steady)/len(steady),
      "mean_transfer_seconds":sum(r["transfer_seconds"] for r in steady)/len(steady),
      "mean_compute_seconds":sum(r["compute_seconds"] for r in steady)/len(steady),
      "start_step":start_step,"final_step":trainer.step_number,"best_dev_total":best,"best_step":best_step,
      "initial_developer_metrics":initial_metrics,
      "initial_evaluation_checkpoint_seconds":initial_checkpoint_seconds,
      "train_episode_cache":getattr(train,"cache_stats",None),
      "dev_episode_cache":getattr(dev,"cache_stats",None),
      "best_is_benchmark_success":False,"scientific_conclusion":"none; development objective only"}
    profile["profile_hash"]=digest_json(profile)
    write_json(output_dir/"profile.json",profile)
    write_json(output_dir/"run.json",{"status":"run-complete","checkpoint_format":"safetensors+trusted-trainer-state",
      "checkpoints":checkpoints,"resume_parent":cfg.get("resume"),"weights_parent":cfg.get("weights_from"),
      "resume_runtime_change":restored.get("runtime_change"),
      "tracking":tracker.state_dict(),"hub_sync_enabled":hub.enabled,"profile_hash":profile["profile_hash"]})
    return output_dir,profile
