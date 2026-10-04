"""Recovery, schedule and loader-order tests independent of downloaded models."""
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.torch import load_file
import torch
from torch import nn

import aistheion.baselines.lewm_training as lewm_training
from aistheion.baselines.lewm_training import (
    ClipSampler, SourceWarmupCosine, TrainingAdapter, capture_rng, isolated_evaluation,
)


class MockModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(5, 8), nn.BatchNorm1d(8), nn.Dropout(.2), nn.Linear(8, 3))

    def forward(self, x):
        return self.encoder(x)


class MockRegularizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor(.03))

    def forward(self, x):
        return (x @ torch.randn(3, 4)).square().mean() * self.scale


def mock_forward(wrapper, batch, stage, cfg):
    output = wrapper.model(batch["pixels"])
    noise = (random.random() + np.random.random()) * .001
    pred_loss = (output - batch["action"] + noise).square().mean()
    sigreg_loss = wrapper.sigreg(output)
    return {"loss": pred_loss + .09 * sigreg_loss, "pred_loss": pred_loss, "sigreg_loss": sigreg_loss}


def make_engine(batch_size=4, seed=13):
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sampler = ClipSampler(101, batch_size, seed, .8)
    contract = {"test_identity": "stochastic-batchnorm-dropout", "training": {
        "precision": "float32", "gradient_clip_norm": 1., "base_lr": .005,
        "weight_decay": .001, "schedule_steps": 100, "warmup_steps": 7},
        "sampler": sampler.identity()}
    return TrainingAdapter(MockModel(), MockRegularizer(), mock_forward, sampler, contract)


def batch_for(ids):
    x = torch.tensor(ids, dtype=torch.float32)[:, None]
    pixels = torch.sin(x * torch.arange(1, 6)[None] * .03)
    return {"pixels": pixels, "action": pixels[:, :3] * .3}


def run_steps(engine, until):
    results = []
    while engine.step_count < until:
        ids = engine.sampler.next()
        results.append(engine.update(batch_for(ids)))
        if engine.step_count % 8 == 0:
            engine.evaluate([batch_for([3, 5, 7, 9])])
    return results


def assert_nested_equal(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_equal(a, b)
    else:
        assert left == right


def test_clip_sampler_matches_torch_split_loader_across_three_epochs():
    generator = torch.Generator().manual_seed(3072)
    train, dev = torch.utils.data.random_split(range(101), [.9, .1], generator=generator)
    loader = torch.utils.data.DataLoader(train, batch_size=4, shuffle=True, drop_last=True,
                                       generator=generator, num_workers=0)
    sampler = ClipSampler(101, 4, 3072, .9)
    assert sampler.train_indices.tolist() == train.indices
    assert sampler.dev_indices.tolist() == dev.indices
    for _ in range(3):
        for expected in loader:
            assert sampler.next() == expected.tolist()


def test_sampler_recovery_rejects_changed_split_and_corrupt_order():
    sampler = ClipSampler(101, 4, 3072)
    sampler.next()
    state = sampler.state_dict()
    for other in (ClipSampler(101, 4, 3073), ClipSampler(101, 8, 3072)):
        with pytest.raises(ValueError, match="identity"):
            other.load_state_dict(state)
    state["order"] = state["order"].clone()
    state["order"][0] = state["order"][1]
    with pytest.raises(ValueError, match="invalid"):
        sampler.load_state_dict(state)


def test_scheduler_initial_zero_and_manual_step_closed_form():
    parameter = nn.Parameter(torch.tensor(1.))
    optimizer = torch.optim.AdamW([parameter], lr=.2)
    scheduler = SourceWarmupCosine(optimizer, 100, 5)
    assert optimizer.param_groups[0]["lr"] == 0
    for step in range(101):
        expected = .2 * (step / 5 if step < 5 else (1 + math.cos(math.pi * (step - 5) / 95)) / 2)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(expected, abs=1e-16)
        optimizer.step()
        scheduler.step()


@pytest.mark.parametrize("total,warmup", [(1, None), (10, 10), (10, 0), (10, 20)])
def test_bad_schedule_fails(total, warmup):
    with pytest.raises(ValueError, match="schedule"):
        SourceWarmupCosine(torch.optim.AdamW([nn.Parameter(torch.ones(1))]), total, warmup)


def test_initial_lr_zero_preserves_parameters_but_updates_buffers():
    engine = make_engine()
    before = {name: value.clone() for name, value in engine.model.named_parameters()}
    count_before = engine.model.encoder[1].num_batches_tracked.clone()
    result = run_steps(engine, 1)[0]
    assert result["learning_rate"] == 0
    for name, parameter in engine.model.named_parameters():
        assert torch.equal(parameter, before[name])
    assert engine.model.encoder[1].num_batches_tracked == count_before + 1
    run_steps(engine, 2)
    assert any(not torch.equal(parameter, before[name]) for name, parameter in engine.model.named_parameters())


def test_evaluation_preserves_rng_buffers_and_mixed_modes():
    engine = make_engine()
    run_steps(engine, 5)
    engine.model.encoder[2].eval()
    modes = [module.training for module in engine.bundle.modules()]
    state = {name: tensor.clone() for name, tensor in engine.bundle.state_dict().items()}
    rng = capture_rng()
    first = engine.evaluate([batch_for([3, 5, 7, 9])])
    second = engine.evaluate([batch_for([3, 5, 7, 9])])
    assert first == second
    assert modes == [module.training for module in engine.bundle.modules()]
    assert_nested_equal(state, engine.bundle.state_dict())
    assert_nested_equal(rng, capture_rng())


def test_evaluation_restores_state_after_exception():
    engine = make_engine()
    rng = capture_rng()
    with pytest.raises(RuntimeError):
        with isolated_evaluation(engine.bundle):
            torch.randn(8)
            raise RuntimeError("failure")
    assert engine.bundle.training
    assert_nested_equal(rng, capture_rng())


def test_nonfinite_grad_or_loss_never_advances_optimizer_schedule():
    engine = make_engine()
    batch = batch_for([1, 2, 3, 4])
    batch["pixels"][0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        engine.update(batch)
    assert engine.step_count == 0 and engine.scheduler.last_epoch == 0
    assert not engine.optimizer.state


def test_recovery_matches_48_updates_with_stochastic_projection_dropout_bn(tmp_path):
    full = make_engine()
    full_results = run_steps(full, 48)
    expected_rng = capture_rng()
    half = make_engine()
    run_steps(half, 24)
    snapshot = half.save(tmp_path / "first")
    assert {path.name for path in snapshot.iterdir()} == {
        "model.safetensors", "config.json", "trainer_state.pt", "manifest.json"}
    fresh = make_engine()
    fresh.resume(snapshot)
    assert run_steps(fresh, 48) == full_results[24:]
    assert_nested_equal(full.bundle.state_dict(), fresh.bundle.state_dict())
    assert_nested_equal(full.optimizer.state_dict(), fresh.optimizer.state_dict())
    assert_nested_equal(full.scheduler.state_dict(), fresh.scheduler.state_dict())
    assert_nested_equal(full.sampler.state_dict(), fresh.sampler.state_dict())
    assert_nested_equal(expected_rng, capture_rng())


def test_new_process_recovery_is_bitwise_identical(tmp_path):
    full = make_engine()
    expected = run_steps(full, 48)
    full_snapshot = full.save(tmp_path / "full")
    first = make_engine()
    run_steps(first, 24)
    first_snapshot = first.save(tmp_path / "first")
    code = "\n".join([
        "import runpy,sys,json", "from pathlib import Path",
        "m=runpy.run_path(sys.argv[1])", "engine=m['make_engine']()",
        "engine.resume(Path(sys.argv[2]))", "rows=m['run_steps'](engine,48)",
        "engine.save(Path(sys.argv[3]))",
        "Path(sys.argv[4]).write_text(json.dumps(rows),encoding='utf-8')",
    ])
    result_file = tmp_path / "child.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run([sys.executable, "-c", code, str(Path(__file__).resolve()), str(first_snapshot),
                    str(tmp_path / "resumed"), str(result_file)], check=True, env=env, timeout=60,
                   capture_output=True, text=True)
    assert json.loads(result_file.read_text()) == expected[24:]
    resumed = tmp_path / "resumed" / "step_00000048"
    assert_nested_equal(load_file(str(full_snapshot / "model.safetensors")),
                        load_file(str(resumed / "model.safetensors")))
    assert_nested_equal(torch.load(full_snapshot / "trainer_state.pt", weights_only=True),
                        torch.load(resumed / "trainer_state.pt", weights_only=True))


def test_checkpoint_rejects_config_drift_and_tampering(tmp_path):
    engine = make_engine()
    run_steps(engine, 3)
    snapshot = engine.save(tmp_path / "first")
    fresh = make_engine(batch_size=8)
    with pytest.raises(ValueError, match="config differs"):
        fresh.resume(snapshot)
    with (snapshot / "model.safetensors").open("ab") as stream:
        stream.write(b"corrupted")
    with pytest.raises(ValueError, match="integrity"):
        engine.resume(snapshot)


def test_existing_snapshot_is_never_overwritten(tmp_path):
    engine = make_engine()
    run_steps(engine, 2)
    snapshot = engine.save(tmp_path)
    original = (snapshot / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        engine.save(tmp_path)
    assert original == (snapshot / "manifest.json").read_bytes()


@pytest.mark.parametrize("fail", [False, True])
def test_checkpoint_and_sync_restore_all_training_rng_on_success_or_failure(tmp_path, fail):
    engine = make_engine()
    run_steps(engine, 4)
    before = capture_rng()
    seen = []

    def consuming_sync(snapshot):
        assert (snapshot / "manifest.json").is_file()
        seen.append(snapshot)
        random.random()
        np.random.random(7)
        torch.randn(9)
        if torch.cuda.is_available():
            torch.randn(9, device="cuda")
        if fail:
            raise RuntimeError("injected transport failure")
        return {"commit_oid": "a" * 40}

    if fail:
        with pytest.raises(RuntimeError, match="injected transport"):
            engine.save_and_sync(tmp_path, consuming_sync)
    else:
        receipt = engine.save_and_sync(tmp_path, consuming_sync)
        assert receipt["hub_receipt"] == {"commit_oid": "a" * 40}
    assert len(seen) == 1
    assert_nested_equal(before, capture_rng())
    snapshot_state = torch.load(seen[0] / "trainer_state.pt", weights_only=True)
    assert_nested_equal(before, snapshot_state["rng"])
    continuation = run_steps(engine, 12)
    recovered = make_engine()
    recovered.resume(seen[0])
    assert run_steps(recovered, 12) == continuation
    assert_nested_equal(engine.bundle.state_dict(), recovered.bundle.state_dict())


@pytest.fixture
def evaluation_checkpoint(tmp_path, monkeypatch):
    """Own synthetic snapshot; external constructors are replaced by test models."""
    versions = {name: "fixture-1.0" for name in ("torch", "torchvision", "transformers", "einops")}
    constructor = Path(lewm_training.__file__).resolve().parents[3] / "scripts" / "validate_lewm_model_gpu.py"
    config = {"adapter": "lewm-instrumented-v1", "source_commit": "a" * 40,
              "constructor_sha256": lewm_training.sha256(constructor),
              "runtime": {"packages": dict(versions), "device": "cuda", "gpu": "fixture GPU",
                          "python": "fixture Python", "torch_cpu_threads": 48,
                          "deterministic_algorithms": True, "matmul_allow_tf32": False},
              "normalization": {"action": {"mean": [[0., 0.]], "std_unbiased": [[1., 1.]]}}}
    calls = []

    def build(source_dir):
        calls.append("build")
        return MockModel(), MockRegularizer(), mock_forward

    probe = SimpleNamespace(
        fidelity=SimpleNamespace(audit_source=lambda *_: {"verified_recipe_files": True, "commit": "a" * 40}),
        build_author_model=build)
    monkeypatch.setattr(lewm_training, "source_adapter", lambda: probe)
    monkeypatch.setattr(lewm_training.importlib.metadata, "version", lambda name: versions[name])

    def save(overrides=None):
        metadata = dict(config)
        metadata.update(overrides or {})
        bundle = nn.ModuleDict({"model": MockModel(), "sigreg": MockRegularizer()})
        snapshot = lewm_training.save_snapshot(
            tmp_path / str(len(list(tmp_path.iterdir()))), step=0, model=bundle, config=metadata,
            trainer_state={"schema_version": 1, "step": 0, "contract": metadata})
        return snapshot, bundle, metadata

    return save, versions, calls, tmp_path


def test_evaluation_loader_accepts_matching_implementation_on_requested_device(evaluation_checkpoint):
    save, _, calls, source = evaluation_checkpoint
    snapshot, expected, config = save()
    model, normalization, loaded = lewm_training.load_snapshot_for_evaluation(snapshot, source, "cpu")
    assert calls == ["build"]
    assert next(model.parameters()).device.type == "cpu" and not model.training
    assert loaded == config and normalization == config["normalization"]
    assert_nested_equal(expected["model"].state_dict(), model.state_dict())


def test_evaluation_loader_rejects_constructor_drift_before_build(evaluation_checkpoint):
    save, _, calls, source = evaluation_checkpoint
    snapshot, _, _ = save({"constructor_sha256": "0" * 64})
    with pytest.raises(ValueError, match="constructor source differs"):
        lewm_training.load_snapshot_for_evaluation(snapshot, source, "cpu")
    assert not calls


@pytest.mark.parametrize("name", ["torch", "torchvision", "transformers", "einops"])
def test_evaluation_loader_rejects_dependency_drift_before_build(evaluation_checkpoint, name):
    save, versions, calls, source = evaluation_checkpoint
    snapshot, _, _ = save()
    versions[name] = "fixture-2.0"
    with pytest.raises(ValueError, match="model dependency differs.*" + name):
        lewm_training.load_snapshot_for_evaluation(snapshot, source, "cpu")
    assert not calls


def test_evaluation_loader_rejects_missing_recorded_runtime(evaluation_checkpoint):
    save, _, calls, source = evaluation_checkpoint
    snapshot, _, _ = save({"runtime": {}})
    with pytest.raises(ValueError, match="model dependency differs"):
        lewm_training.load_snapshot_for_evaluation(snapshot, source, "cpu")
    assert not calls


def test_evaluation_loader_checks_manifest_before_using_normalization(evaluation_checkpoint):
    save, _, calls, source = evaluation_checkpoint
    snapshot, _, config = save()
    config["normalization"]["action"]["mean"] = [[100., 100.]]
    (snapshot / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity mismatch: config.json"):
        lewm_training.load_snapshot_for_evaluation(snapshot, source, "cpu")
    assert not calls
