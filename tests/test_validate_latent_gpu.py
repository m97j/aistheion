"""Local helper coverage; these tests cannot satisfy the CUDA validation gate."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from aistheion.data import WindowDataset
from aistheion.fixtures import generate_fixture_dataset
from aistheion.models import ModelConfig, AistheionModel
from aistheion.models.objectives import ObjectiveConfig
from aistheion.remote.metadata import validate_metadata
from aistheion.training.engine import Trainer, seed_all


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_latent_gpu.py"
spec = importlib.util.spec_from_file_location("latent_gpu_validation", SCRIPT)
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


def test_cuda_gate_rejects_cpu_before_creating_any_output(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is required"):
        validation.run_suite(tmp_path / "metadata", tmp_path / "scratch")
    assert not list(tmp_path.iterdir())


def test_requested_bf16_is_not_silently_skipped(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    with pytest.raises(RuntimeError, match="BF16"):
        validation.require_cuda(("fp32", "bf16"))


def test_metadata_and_tensor_directories_cannot_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "require_cuda", lambda precisions: None)
    with pytest.raises(ValueError, match="non-nested"):
        validation.run_suite(tmp_path / "metadata", tmp_path / "metadata" / "scratch")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("target", ["online", "stopgrad", "ema"])
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_local_helper_updates_and_reports_are_not_gpu_evidence(tmp_path, target, precision):
    torch.set_num_threads(2)
    seed_all(23)
    manifest = generate_fixture_dataset(tmp_path / "fixture", episodes=12, horizon=8, seed=11)
    cfg = validation.configuration(manifest, precision, target, temporal="hybrid")
    assert cfg["device"] == "cuda" and not cfg["checkpoint"]["enabled"]
    assert cfg["tracking"]["mode"] == "disabled" and cfg["stage"]["policy_weight"] == 0
    dataset = WindowDataset(manifest, "train", 4, normalize=False, stride=4)
    subject = AistheionModel(ModelConfig(**cfg["model"]))
    objective = ObjectiveConfig(**cfg["objective"])
    trainer = Trainer(subject, dataset, device="cpu", precision=precision,
                      objective=objective, prediction_weight=1., policy_weight=0.,
                      batch_size=4, accumulation_steps=2)
    trainer.step()
    if target == "ema":
        assert subject.target_updates.item() == 1
    batch = validation.fixture_batch(manifest, "cpu")
    report = {"device": "cpu", "scope": "helper unit test only", "cuda_gate_satisfied": False,
              "gradients": validation.gradient_checks(subject, batch, precision, objective),
              "causality": validation.causal_checks(subject, batch),
              "control": validation.control_checks(subject, batch)}
    assert not report["control"]["control_success_evaluated"]
    assert not report["control"]["environment_executed"]
    if target == "ema":
        assert subject.target_updates.item() == 1
    payload = json.dumps(report, allow_nan=False).encode()
    validate_metadata(payload, "checks/helper/status.json")
