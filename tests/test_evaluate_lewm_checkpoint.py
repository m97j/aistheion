"""Offline tests for the official checkpoint's provenance and evaluation boundary."""
import copy
import hashlib
import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluate_lewm_checkpoint.py"
spec = importlib.util.spec_from_file_location("official_lewm_checkpoint_test", SCRIPT)
checkpoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checkpoint)


@pytest.mark.parametrize("change", ["target", "extra", "missing", "shape", "type", "nested_target"])
def test_config_rejects_unreviewed_schema_and_constructor_changes(change):
    cfg = copy.deepcopy(checkpoint.EXPECTED_CONFIG)
    checkpoint.validate_config(cfg)
    if change == "target":
        cfg["_target_"] = "unreviewed.module.Factory"
    elif change == "extra":
        cfg["encoder"]["trust_remote_code"] = True
    elif change == "missing":
        del cfg["predictor"]["depth"]
    elif change == "shape":
        cfg["encoder"]["image_size"] = 96
    elif change == "type":
        cfg["encoder"]["pretrained"] = 0
    else:
        cfg["projector"]["norm_fn"]["_target_"] = "torch.nn.LayerNorm"
    with pytest.raises(ValueError, match="config"):
        checkpoint.validate_config(cfg)


@pytest.mark.parametrize("change", ["keys", "shape", "dtype", "nan", "inf", "object", "sparse"])
def test_complete_state_validation_rejects_corruption(change):
    reference = {"weight": torch.ones(2, 3), "counter": torch.tensor(2, dtype=torch.int64)}
    state = {key: value.clone() for key, value in reference.items()}
    assert checkpoint.validate_state_dict(state, reference)["tensors"] == 2
    if change == "keys":
        state["extra"] = torch.zeros(1)
    elif change == "shape":
        state["weight"] = torch.ones(3, 2)
    elif change == "dtype":
        state["weight"] = state["weight"].half()
    elif change in {"nan", "inf"}:
        state["weight"][0, 0] = float(change)
    elif change == "object":
        state["weight"] = object()
    else:
        state["weight"] = state["weight"].to_sparse()
    with pytest.raises(ValueError, match="checkpoint"):
        checkpoint.validate_state_dict(state, reference)


def test_same_sized_modified_file_fails_hash_before_deserialization(tmp_path, monkeypatch):
    path = tmp_path / "weights.pt"
    path.write_bytes(b"abcd")
    monkeypatch.setattr(checkpoint, "FILES", {"weights.pt": (4, hashlib.sha256(b"abcd").hexdigest())})
    assert checkpoint.verify_file(path, "weights.pt")["bytes"] == 4
    path.write_bytes(b"abce")
    with pytest.raises(ValueError, match="SHA256"):
        checkpoint.verify_file(path, "weights.pt")


def test_download_is_exact_public_revision_and_remote_local_dir(tmp_path, monkeypatch):
    config = json.dumps(checkpoint.EXPECTED_CONFIG).encode()
    files = {"config.json": config, "weights.pt": b"non-tensor offline fixture"}
    pins = {name: (len(value), hashlib.sha256(value).hexdigest()) for name, value in files.items()}
    monkeypatch.setattr(checkpoint, "FILES", pins)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.write_bytes(files[kwargs["filename"]])
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    directory, receipt = checkpoint.acquire_checkpoint(tmp_path)
    assert directory.parent == tmp_path
    assert receipt["revision"] == checkpoint.MODEL_REVISION
    assert len(calls) == 2
    for call in calls:
        assert call["token"] is False
        assert call["revision"] == checkpoint.MODEL_REVISION
        assert call["repo_type"] == "model"
        assert call["repo_id"] == "quentinll/lewm-pusht"
        assert Path(call["cache_dir"]).is_relative_to(tmp_path)


def test_downloader_cannot_return_an_unexpected_local_destination(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=lambda **kwargs: str(tmp_path / "elsewhere")))
    with pytest.raises(ValueError, match="unexpected path"):
        checkpoint.acquire_checkpoint(tmp_path)


def test_loader_uses_weights_only_and_does_not_follow_hydra_targets(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps(checkpoint.EXPECTED_CONFIG))
    (tmp_path / "weights.pt").write_bytes(b"intercepted fixture")
    model = torch.nn.Linear(2, 3)
    original = {key: value.clone() for key, value in model.state_dict().items()}
    monkeypatch.setattr(checkpoint, "verify_file", lambda *args: {})
    monkeypatch.setattr(checkpoint, "build_author_model", lambda *args: (model, None, None))
    calls = []

    def load(path, **kwargs):
        calls.append(kwargs)
        return original

    monkeypatch.setattr(torch, "load", load)
    report = SimpleNamespace(data={})
    result, state = checkpoint.load_verified_model(tmp_path, tmp_path, report)
    assert calls == [{"map_location": "cpu", "weights_only": True}]
    assert result is model and state is original
    assert not result.training and not any(p.requires_grad for p in result.parameters())
    assert report.data["model"]["downloaded_hydra_targets_executed"] is False
    assert report.data["model"]["optimizer_created"] is False


def test_corrupt_config_stops_before_model_construction(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text('{"_target_": "untrusted"}')
    monkeypatch.setattr(checkpoint, "verify_file", lambda *args: {})
    def forbidden(*args):
        pytest.fail("constructor must not run before config validation")
    monkeypatch.setattr(checkpoint, "build_author_model", forbidden)
    with pytest.raises(ValueError, match="config"):
        checkpoint.load_verified_model(tmp_path, tmp_path, SimpleNamespace(data={}))


def test_evaluation_count_does_not_relax_cem_or_source_goal_contract():
    cfg = SimpleNamespace(plan_config=dict(horizon=5, receding_horizon=5, action_block=5),
        solver=dict(batch_size=1, num_samples=300, var_scale=1.0, n_steps=30, topk=30, device="cuda", seed=42),
        eval=SimpleNamespace(goal_offset_steps=25, eval_budget=50, img_size=224, num_eval=50), seed=42)
    checkpoint.assert_eval_config(cfg, 50)
    assert cfg.eval.num_eval == 50
    cfg.solver["num_samples"] = 8
    with pytest.raises(ValueError, match="CEM"):
        checkpoint.assert_eval_config(cfg, 50)
    cfg.solver["num_samples"] = 300
    cfg.eval.goal_offset_steps = 24
    with pytest.raises(ValueError, match="evaluation contract"):
        checkpoint.assert_eval_config(cfg, 50)


def test_cli_requires_new_separate_artifacts_and_explicit_evaluation_data(tmp_path):
    args = SimpleNamespace(mode="load-only", num_eval=2, max_seconds=300,
        scratch=tmp_path / "remote", metadata=tmp_path / "metadata.json", hdf5=None, acquisition_report=None)
    checkpoint.validate_arguments(args)
    args.mode = "eval"
    with pytest.raises(ValueError, match="requires hdf5"):
        checkpoint.validate_arguments(args)
    args.mode = "load-only"
    args.metadata = args.scratch / "metrics.json"
    with pytest.raises(ValueError, match="separate"):
        checkpoint.validate_arguments(args)
    args.metadata = tmp_path / "metadata.json"
    args.scratch.mkdir()
    with pytest.raises(ValueError, match="new absolute"):
        checkpoint.validate_arguments(args)


def test_remote_cuda_guard_rejects_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="remote POSIX CUDA"):
        checkpoint.require_remote_cuda()


def test_external_exception_text_never_reaches_logs_or_receipt(tmp_path, monkeypatch, capsys):
    sensitive = "https://example.invalid/download?Signature=do-not-print"
    monkeypatch.setattr(checkpoint, "require_remote_cuda", lambda: None)
    monkeypatch.setattr(checkpoint, "bounded_wall_time", lambda seconds: nullcontext())
    def failure(*args):
        raise RuntimeError(sensitive)
    monkeypatch.setattr(checkpoint, "run", failure)
    metadata = tmp_path / "result.json"
    result = checkpoint.main(["--source-dir", str(tmp_path / "source"),
        "--scratch", str(tmp_path / "remote"), "--metadata", str(metadata)])
    assert result == 2
    output = capsys.readouterr()
    assert sensitive not in output.out + output.err + metadata.read_text()
    receipt = json.loads(metadata.read_text())
    assert receipt["status"] == "official_checkpoint_failed"
    assert receipt["events"][-1]["error_type"] == "RuntimeError"
