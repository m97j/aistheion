from copy import deepcopy
from pathlib import Path
import json

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from safetensors.torch import load_file

from aistheion.data import WindowDataset
from aistheion.fixtures import generate_fixture_dataset
from aistheion.model import ModelConfig, AistheionModel
from aistheion.training.engine import Trainer, seed_all
from aistheion.training.run import run_experiment, validate_config, evaluate_developer


def config(tmp_path):
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(__file__).resolve().parents[1]/"configs")):
        cfg=OmegaConf.to_container(compose(config_name="train"),resolve=True)
    manifest=generate_fixture_dataset(tmp_path/"data",episodes=10,horizon=8,seed=7)
    cfg["data"].update(manifest=str(manifest),context_length=4,stride=4)
    cfg["model"].update(width=16,heads=2,spatial_layers=1,temporal_layers=2)
    cfg["train"].update(steps=6,batch_size=2,eval_every=2,checkpoint_every=2,eval_batches=2,profile_warmup=1,accumulation_steps=2)
    cfg["scheduler"]["warmup_steps"]=1
    return cfg


@pytest.mark.parametrize("precision",["fp32","bf16"])
def test_full_workflow_exact_snapshot_resume(tmp_path,precision):
    cfg=config(tmp_path)
    cfg["precision"]=precision
    first,profile=run_experiment(cfg,tmp_path/"first")
    resumed_cfg=deepcopy(cfg)
    resumed_cfg["resume"]=str(first/"checkpoints"/"step_00000002")
    resumed,again=run_experiment(resumed_cfg,tmp_path/"resumed")
    expected=load_file(str(first/"checkpoints"/"step_00000006"/"model.safetensors"))
    actual=load_file(str(resumed/"checkpoints"/"step_00000006"/"model.safetensors"))
    assert expected.keys()==actual.keys()
    assert all(torch.equal(expected[k],actual[k]) for k in expected)
    original_rows=[json.loads(x) for x in (first/"metrics.jsonl").read_text().splitlines()]
    resumed_rows=[json.loads(x) for x in (resumed/"metrics.jsonl").read_text().splitlines()]
    for a,b in zip(original_rows[2:],resumed_rows):
        assert a["total"]==b["total"] and a["lr"]==b["lr"]
    assert again["start_step"]==2 and again["final_step"]==6
    assert profile["best_dev_total"]==again["best_dev_total"]
    assert profile["transition_frames_per_second"]>0
    assert profile["cuda_peak_allocated_bytes"] is None
    assert not profile["best_is_benchmark_success"]


def test_accumulation_matches_concatenated_batch(tmp_path):
    cfg=config(tmp_path)
    ds=WindowDataset(cfg["data"]["manifest"],"train",4,normalize=False,stride=4)
    def trainer(batch_size,accum):
        seed_all(9)
        return Trainer(AistheionModel(ModelConfig(**cfg["model"])),ds,batch_size=batch_size,
                       accumulation_steps=accum,seed=20,clip_norm=1e8,weight_decay=0.)
    accumulated=trainer(2,2)
    full=trainer(4,1)
    a,b=accumulated.step(),full.step()
    assert a["total"]==pytest.approx(b["total"],rel=2e-6)
    assert a["transition_frames"]==b["transition_frames"]==16
    for x,y in zip(accumulated.model.parameters(),full.model.parameters()):
        torch.testing.assert_close(x,y,atol=2e-6,rtol=2e-5)


def test_new_stage_weights_initialization_is_not_resume(tmp_path):
    cfg=config(tmp_path)
    cfg["stage"].update(name="predictive_debug",prediction_weight=1.,policy_weight=0.)
    first,_=run_experiment(cfg,tmp_path/"predictive")
    cfg["stage"].update(name="behavior_cloning",prediction_weight=0.,policy_weight=1.)
    checkpoint=first/"checkpoints"/"step_00000006"
    cfg["resume"]=str(checkpoint)
    with pytest.raises(ValueError,match="config|contract"):
        run_experiment(cfg,tmp_path/"bad-resume")
    cfg["resume"]=None
    cfg["weights_from"]=str(checkpoint)
    _,profile=run_experiment(cfg,tmp_path/"bc")
    assert profile["start_step"]==0
    assert profile["contract"]["stage"]=="behavior_cloning"


def test_developer_evaluation_rejects_train_selection(tmp_path):
    cfg=config(tmp_path)
    ds=WindowDataset(cfg["data"]["manifest"],"train",4,normalize=False)
    trainer=Trainer(AistheionModel(ModelConfig(**cfg["model"])),ds)
    with pytest.raises(ValueError,match="developer"):
        evaluate_developer(trainer,ds)


def test_hydra_compose_changes_one_factor():
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(__file__).resolve().parents[1]/"configs")):
        base=OmegaConf.to_container(compose(config_name="train"),resolve=True)
        changed=OmegaConf.to_container(compose(config_name="train",overrides=["model.temporal=hybrid"]),resolve=True)
        hybrid=OmegaConf.to_container(compose(config_name="train",overrides=["model=hybrid"]),resolve=True)
    assert base["model"]["temporal"]=="attention"
    changed["model"]["temporal"]="attention"
    assert changed==base
    assert hybrid["model"]["temporal_pattern"]==["delta","attention"]
    assert hybrid["model"]["fusion"]=="cross_attention"


@pytest.mark.parametrize("field,value",[("stage","rl"),("accumulation",0),("steps",True),("warmup",6),("warmup",.5),("optimizer","muon"),("resume",True)])
def test_bad_stage_and_execution_contracts_rejected(tmp_path,field,value):
    cfg=config(tmp_path)
    if field=="stage": cfg["stage"]["name"]=value
    elif field=="accumulation": cfg["train"]["accumulation_steps"]=value
    elif field=="steps": cfg["train"]["steps"]=value
    elif field=="warmup": cfg["train"]["profile_warmup"]=value
    elif field=="optimizer": cfg["optimizer"]["name"]=value
    else: cfg["tracking"]["resume"]=value
    with pytest.raises(ValueError): validate_config(cfg)


def test_resume_refuses_changed_development_selection(tmp_path):
    cfg=config(tmp_path)
    first,_=run_experiment(cfg,tmp_path/"first")
    cfg["resume"]=str(first/"checkpoints"/"step_00000002")
    cfg["train"]["eval_batches"]+=1
    with pytest.raises(ValueError,match="config|contract"):
        run_experiment(cfg,tmp_path/"changed-evaluation")


@pytest.mark.parametrize("clip",[-1.,0.,float("nan"),float("inf")])
def test_invalid_gradient_clipping_rejected(tmp_path,clip):
    cfg=config(tmp_path)
    ds=WindowDataset(cfg["data"]["manifest"],"train",4,normalize=False)
    with pytest.raises(ValueError,match="clip_norm"):
        Trainer(AistheionModel(ModelConfig(**cfg["model"])),ds,clip_norm=clip)
