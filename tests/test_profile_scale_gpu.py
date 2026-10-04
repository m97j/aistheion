"""Meta/config and orchestration checks only; no large tensors or CUDA work."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "profile_scale_gpu.py"
spec = importlib.util.spec_from_file_location("scale_gpu_profile", SCRIPT)
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


def test_scale_configs_preserve_architecture_and_only_final_checkpoint():
    settings = {}
    for scale in profile.SCALES:
        cfg, settings[scale] = profile.configuration("manifest.json", scale)
        assert cfg["device"] == "cuda" and cfg["precision"] == "bf16"
        assert cfg["model"].get("target_mode") == "online" and cfg["model"]["latent_dim"] == 192
        assert cfg["train"]["eval_every"] == cfg["train"]["checkpoint_every"] == cfg["train"]["steps"] == 12
        assert not cfg["checkpoint"]["enabled"] and cfg["tracking"]["mode"] == "disabled"
        assert 1 < settings[scale]["unique_total_parameters"] <= 1_000_000_000
        assert not settings[scale]["architecture_matched_across_scales"]
    assert settings["small"]["model"]["vision_pool"] == "attention"
    assert settings["medium"]["model"]["vision_pool"] == settings["confirmation"]["model"]["vision_pool"] == "flatten"
    assert settings["small"]["unique_total_parameters"] < settings["medium"]["unique_total_parameters"] < settings["confirmation"]["unique_total_parameters"]


def test_cpu_is_rejected_without_output_or_data_access(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is required"):
        profile.run_suite(tmp_path / "missing.json", tmp_path / "scratch", tmp_path / "metadata")
    assert not list(tmp_path.iterdir())


def test_failed_scale_is_recorded_and_next_scale_uses_new_process_without_shrink(tmp_path, monkeypatch):
    monkeypatch.setattr(profile, "require_cuda", lambda precision: None)
    monkeypatch.setattr(profile, "manifest_preflight", lambda *args, **kwargs: {"manifest_sha256": "a" * 64})
    calls = []
    def run(command, stdout, stderr, timeout):
        calls.append(command)
        job = json.loads(Path(command[command.index("--config") + 1]).read_text())
        destination = Path(command[command.index("--output") + 1])
        assert job["settings"]["microbatch"] == job["config"]["train"]["batch_size"] == 4
        scale = job["settings"]["scale"]
        status = {"passed": scale != "small", "status": "failed" if scale == "small" else "complete",
                  "settings": job["settings"], "failure_kind": "oom" if scale == "small" else None,
                  "automatic_shrink_attempted": False}
        profile.write_metadata(destination / "status.json", status)
        return SimpleNamespace(returncode=2 if scale == "small" else 0)
    monkeypatch.setattr(profile.subprocess, "run", run)
    report = profile.run_suite(tmp_path / "input.json", tmp_path / "scratch", tmp_path / "metadata",
                                scales=("small", "medium"))
    assert len(calls) == 2 and calls[0] != calls[1]
    assert report["attempts"][0]["failure_kind"] == "oom"
    assert report["attempts"][1]["passed"] and not report["all_passed"]
    assert len(list((tmp_path / "scratch").glob("*_config.json"))) == 2
    assert not list((tmp_path / "metadata").rglob("*_config.json"))
    assert not list((tmp_path / "metadata").rglob("*.safetensors"))


def test_existing_or_nested_outputs_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(profile, "require_cuda", lambda precision: None)
    with pytest.raises(ValueError, match="non-nested"):
        profile.run_suite(tmp_path / "input.json", tmp_path / "spool", tmp_path / "spool" / "metadata")
    existing = tmp_path / "existing"
    existing.mkdir()
    keep = existing / "keep.txt"
    keep.write_text("preserved")
    with pytest.raises(FileExistsError):
        profile.run_suite(tmp_path / "input.json", existing, tmp_path / "metadata")
    assert keep.read_text() == "preserved"
