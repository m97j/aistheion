import json
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aistheion.training.checkpoints import (
    HubSyncConfig, download_snapshot, export_inference, load_snapshot, load_weights,
    public_config, save_snapshot, sync_snapshot, verify_snapshot,
)


def payload(model, optimizer=None, step=3):
    return {"schema_version": 1, "step": step, "contract": {"width": 3, "dataset_hash": "abc"},
            "optimizer": optimizer.state_dict() if optimizer else {}, "scaler": {},
            "sampler": {"cursor": 2, "order": torch.tensor([2, 0, 1])},
            "rng": {"torch": torch.get_rng_state()}}


@pytest.fixture
def saved(tmp_path):
    model = torch.nn.Linear(3, 2)
    state = payload(model)
    path = save_snapshot(tmp_path / "spool", step=3, model=model, trainer_state=state,
                         config=state["contract"])
    return path, model, state


def test_snapshot_files_tensors_and_safe_trainer_state(saved):
    path, model, state = saved
    assert path.name == "step_00000003"
    assert {p.name for p in path.iterdir()} == {"model.safetensors", "trainer_state.pt", "config.json", "manifest.json"}
    target = torch.nn.Linear(3, 2)
    result = load_snapshot(path, target, trusted=True, expected_config=state["contract"])
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(target.state_dict()[key], tensor, rtol=0, atol=0)
    assert result["sampler"]["cursor"] == 2
    torch.testing.assert_close(result["rng"]["torch"], state["rng"]["torch"])
    assert torch.load(path / "trainer_state.pt", weights_only=True)["step"] == 3


def test_roundtrip_optimizer_and_rng_exact_continuation(tmp_path):
    torch.manual_seed(293)
    first = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(.25), torch.nn.Linear(5, 2))
    optim = torch.optim.AdamW(first.parameters(), lr=.01)
    def step(model, optimizer):
        optimizer.zero_grad()
        x = torch.randn(4, 3)
        loss = model(x).square().mean()
        loss.backward()
        optimizer.step()
        return loss.detach()
    step(first, optim)
    state = payload(first, optim, 1)
    snapshot = save_snapshot(tmp_path, step=1, model=first, trainer_state=state, config=state["contract"])
    expected = step(first, optim)
    second = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(.25), torch.nn.Linear(5, 2))
    second_optim = torch.optim.AdamW(second.parameters(), lr=.01)
    restored = load_snapshot(snapshot, second, trusted=True, expected_config=state["contract"])
    second_optim.load_state_dict(restored["optimizer"])
    torch.set_rng_state(restored["rng"]["torch"])
    actual = step(second, second_optim)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for key, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)


def test_trust_and_contract_guard_before_model_mutation(saved):
    path, _, _ = saved
    target = torch.nn.Linear(3, 2)
    before = {k: v.clone() for k, v in target.state_dict().items()}
    with pytest.raises(ValueError, match="trusted"):
        load_snapshot(path, target)
    with pytest.raises(ValueError, match="config differs"):
        load_snapshot(path, target, trusted=True, expected_config={"width": 99})
    for key, value in before.items():
        torch.testing.assert_close(target.state_dict()[key], value, rtol=0, atol=0)


def test_snapshot_refuses_overwrite(saved):
    path, model, state = saved
    before = (path / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        save_snapshot(path.parent, step=3, model=model, trainer_state=state, config=state["contract"])
    assert before == (path / "manifest.json").read_bytes()


def test_publish_recovers_one_transient_windows_sharing_error(tmp_path, monkeypatch):
    from aistheion.training import checkpoints
    original = Path.rename
    attempts, waits = [], []
    def sharing_once(self, target):
        attempts.append(target)
        if len(attempts) == 1:
            error = PermissionError("simulated transient Windows sharing violation")
            error.winerror = 32
            raise error
        return original(self, target)
    monkeypatch.setattr(Path, "rename", sharing_once)
    monkeypatch.setattr(checkpoints.time, "sleep", waits.append)
    model = torch.nn.Linear(3, 2)
    path = export_inference(tmp_path, step=1, model=model, config={"width": 3})
    assert verify_snapshot(path)["step"] == 1
    assert len(attempts) == 2 and waits == [.05]


@pytest.mark.parametrize("name", ["model.safetensors", "config.json", "trainer_state.pt"])
def test_integrity_failure_rejects_corrupted_snapshot(saved, name):
    path, _, _ = saved
    with (path / name).open("ab") as handle:
        handle.write(b"broken")
    with pytest.raises(ValueError, match="integrity mismatch"):
        verify_snapshot(path)


def test_manifest_cannot_add_arbitrary_upload_file(saved):
    path, _, _ = saved
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["files"]["../secret"] = {"sha256": "x", "bytes": 1}
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="allowlist"):
        verify_snapshot(path)


def test_inference_export_and_tied_weights(tmp_path):
    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Linear(3, 3, bias=False)
            self.second = torch.nn.Linear(3, 3, bias=False)
            self.second.weight = self.first.weight
    model, target = Tied(), Tied()
    path = export_inference(tmp_path, step=2, model=model, config={"kind": "tied"})
    assert not (path / "trainer_state.pt").exists()
    assert load_weights(path, target) == {"kind": "tied"}
    assert target.first.weight is target.second.weight
    torch.testing.assert_close(model.first.weight, target.first.weight)
    with pytest.raises(ValueError, match="inference exports"):
        load_snapshot(path, target, trusted=True)


@pytest.mark.parametrize("config", [
    {"api_key": "x"}, {"nested": {"hf_token": "x"}}, {"value": "hf_01234567890123456789"},
    {"dataset_path": "relative/raw.json"}, {"description": "C:/Users/example/data"},
    {"description": "/home/example/data"}, {"lr": float("nan")},
])
def test_public_metadata_rejects_secrets_paths_nonfinite(config):
    with pytest.raises((ValueError, TypeError)):
        public_config(config)


def test_model_tokenization_metadata_is_not_a_secret():
    cfg = {"tokens": 196, "tokenizer": "patch", "token_dim": 128, "code_sha256": {"models/core.py": "abc"}}
    assert public_config(cfg) == cfg


def test_raw_data_not_allowed_in_trainer_payload(tmp_path):
    with pytest.raises(ValueError, match="allowlist"):
        save_snapshot(tmp_path, step=1, model=torch.nn.Linear(3, 2), config={},
                      trainer_state={"step": 1, "data": torch.ones(100)})


def test_mismatched_contract_cannot_create_unresumable_snapshot(tmp_path):
    model = torch.nn.Linear(3, 2)
    state = payload(model)
    with pytest.raises(ValueError, match="contract differs"):
        save_snapshot(tmp_path / "new", step=3, model=model, trainer_state=state, config={"width": 99})
    assert not (tmp_path / "new").exists()


class FakeApi:
    def __init__(self, *, private=True, existing=(), failure=False):
        self.private, self.existing, self.failure = private, existing, failure
        self.calls = []
    def create_repo(self, **kwargs):
        self.calls.append(("create_repo", kwargs))
    def repo_info(self, **kwargs):
        self.calls.append(("repo_info", kwargs))
        return SimpleNamespace(private=self.private, sha="a" * 40)
    def list_repo_files(self, **kwargs):
        self.calls.append(("list_repo_files", kwargs))
        return list(self.existing)
    def create_commit(self, **kwargs):
        self.calls.append(("create_commit", kwargs))
        if self.failure:
            raise ConnectionError("simulated upload failure")
        return SimpleNamespace(oid="b" * 40)


def test_hub_is_disabled_without_sdk_or_network(saved):
    path, _, _ = saved
    api = FakeApi()
    assert sync_snapshot(path, HubSyncConfig(), api=api) is None
    assert api.calls == []


def test_atomic_allowlisted_hub_commit_and_receipt(saved, monkeypatch):
    path, _, _ = saved
    (path / "private-notes.txt").write_text("must stay local")
    monkeypatch.setenv("TEST_HF_TOKEN", "dummy-test-credential")
    api = FakeApi()
    config = HubSyncConfig(enabled=True, repo_id="example/research", token_env="TEST_HF_TOKEN", path_prefix="runs/ab")
    receipt = sync_snapshot(path, config, refs=("latest", "best", "final"), api=api)
    commits = [args for name, args in api.calls if name == "create_commit"]
    assert len(commits) == 1
    args = commits[0]
    assert args["parent_commit"] == "a" * 40 and args["run_as_future"] is False
    paths = {op.path_in_repo for op in args["operations"]}
    expected = {f"runs/ab/{path.name}/{name}" for name in ["model.safetensors", "trainer_state.pt", "config.json", "manifest.json"]}
    expected |= {f"runs/ab/refs/{name}.json" for name in ["latest", "best", "final"]}
    expected.add("runs/ab/run_contract.json")
    assert paths == expected
    assert receipt["commit_oid"] == "b" * 40
    assert (path / f"hub_receipt_{'b' * 40}.json").is_file()
    assert "dummy-test-credential" not in json.dumps(receipt)
    assert (path / "private-notes.txt").exists()


def test_hub_failure_keeps_local_spool_without_receipt(saved, monkeypatch):
    path, _, _ = saved
    monkeypatch.setenv("TEST_HF_TOKEN", "dummy")
    cfg = HubSyncConfig(enabled=True, repo_id="example/research", token_env="TEST_HF_TOKEN")
    with pytest.raises(ConnectionError):
        sync_snapshot(path, cfg, api=FakeApi(failure=True))
    assert not list(path.glob("hub_receipt*"))
    assert verify_snapshot(path)["step"] == 3


def test_private_repo_and_remote_overwrite_guards(saved, monkeypatch):
    path, _, _ = saved
    monkeypatch.setenv("TEST_HF_TOKEN", "dummy")
    cfg = HubSyncConfig(enabled=True, repo_id="example/research", token_env="TEST_HF_TOKEN")
    api = FakeApi(private=False)
    with pytest.raises(ValueError, match="private"):
        sync_snapshot(path, cfg, api=api)
    assert not any(name == "create_commit" for name, _ in api.calls)
    api = FakeApi(existing=[f"runs/default/{path.name}/manifest.json"])
    with pytest.raises(FileExistsError):
        sync_snapshot(path, cfg, api=api)
    assert not any(name == "create_commit" for name, _ in api.calls)


@pytest.mark.parametrize("kind", ["missing", "different", "same"])
def test_hub_namespace_cannot_replace_another_contract(saved, tmp_path, monkeypatch, kind):
    path, _, _ = saved
    monkeypatch.setenv("TEST_HF_TOKEN", "dummy")
    prefix = "runs/owned"
    cfg = HubSyncConfig(enabled=True, repo_id="example/research", token_env="TEST_HF_TOKEN", path_prefix=prefix)
    existing = [f"{prefix}/step_00000001/manifest.json", f"{prefix}/refs/latest.json"]
    digest = hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
    marker = tmp_path / "remote_contract.json"
    marker.write_text(json.dumps({"schema_version": 1, "config_sha256": digest if kind == "same" else "c" * 64}))
    if kind != "missing":
        existing.append(f"{prefix}/run_contract.json")
    api = FakeApi(existing=existing)
    reads = []
    def download_file(**kwargs):
        reads.append(kwargs)
        return marker
    if kind == "same":
        result = sync_snapshot(path, cfg, api=api, download_file=download_file)
        assert result["config_sha256"] == digest
        commit = [kwargs for name, kwargs in api.calls if name == "create_commit"][0]
        assert f"{prefix}/run_contract.json" not in {op.path_in_repo for op in commit["operations"]}
    else:
        with pytest.raises(ValueError, match="contract"):
            sync_snapshot(path, cfg, api=api, download_file=download_file)
        assert not any(name == "create_commit" for name, _ in api.calls)
        assert not list(path.glob("hub_receipt*"))
    if kind != "missing":
        assert reads[0]["revision"] == "a" * 40
        assert reads[0]["filename"] == f"{prefix}/run_contract.json"


@pytest.mark.parametrize("prefix", ["../elsewhere", "/absolute", "runs/../secret", "runs\\ab", "runs//ab"])
def test_hub_path_validation_before_network(saved, monkeypatch, prefix):
    path, _, _ = saved
    api = FakeApi()
    with pytest.raises(ValueError, match="remote path"):
        sync_snapshot(path, HubSyncConfig(enabled=True, repo_id="example/research", path_prefix=prefix), api=api)
    assert api.calls == []


def test_download_requires_pinned_commit_then_checks_hashes(saved, tmp_path):
    path, _, _ = saved
    calls = []
    def fake_download(**kwargs):
        calls.append(kwargs)
        return str(path.parent)
    with pytest.raises(ValueError, match="immutable"):
        download_snapshot(repo_id="example/research", commit_oid="main", remote_path=path.name,
                          cache_dir=tmp_path, download=fake_download)
    assert calls == []
    result = download_snapshot(repo_id="example/research", commit_oid="a" * 40, remote_path=path.name,
                               cache_dir=tmp_path, download=fake_download)
    assert result == path and calls[0]["revision"] == "a" * 40
    assert all(item.startswith(path.name + "/") for item in calls[0]["allow_patterns"])
    (path / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="integrity mismatch"):
        download_snapshot(repo_id="example/research", commit_oid="a" * 40, remote_path=path.name,
                          cache_dir=tmp_path, download=fake_download)


class HeadMovedApi(FakeApi):
    """A repository shared with other writers: the first ``conflicts`` commits fail with 412 (head moved) or 409
    (another commit in progress), alternating."""
    def __init__(self, conflicts, statuses=(412, 409)):
        super().__init__()
        self.conflicts = conflicts
        self.statuses = statuses
        self.heads = iter("abcdefgh")
    def repo_info(self, **kwargs):
        self.calls.append(("repo_info", kwargs))
        return SimpleNamespace(private=True, sha=next(self.heads) * 40)
    def create_commit(self, **kwargs):
        self.calls.append(("create_commit", kwargs))
        if self.conflicts:
            status = self.statuses[self.conflicts % len(self.statuses)]
            self.conflicts -= 1
            error = RuntimeError(f"{status} Client Error")
            error.response = SimpleNamespace(status_code=status)
            raise error
        return SimpleNamespace(oid="9" * 40)


def test_hub_commit_retries_once_per_moved_head_with_a_fresh_parent(saved, monkeypatch):
    path, _, _ = saved
    monkeypatch.setenv("TEST_HF_TOKEN", "dummy")
    monkeypatch.setattr("aistheion.training.checkpoints.time.sleep", lambda seconds: None)
    api = HeadMovedApi(conflicts=2)
    cfg = HubSyncConfig(enabled=True, repo_id="example/research", token_env="TEST_HF_TOKEN", path_prefix="runs/ab")
    receipt = sync_snapshot(path, cfg, api=api)
    commits = [args for name, args in api.calls if name == "create_commit"]
    assert [args["parent_commit"] for args in commits] == ["a" * 40, "b" * 40, "c" * 40]
    assert receipt["commit_oid"] == "9" * 40 and (path / f"hub_receipt_{'9' * 40}.json").is_file()


def test_hub_commit_gives_up_after_bounded_conflicts_and_other_errors_are_not_retried(saved, monkeypatch):
    path, _, _ = saved
    monkeypatch.setenv("TEST_HF_TOKEN", "dummy")
    monkeypatch.setattr("aistheion.training.checkpoints.time.sleep", lambda seconds: None)
    cfg = HubSyncConfig(enabled=True, repo_id="example/research", token_env="TEST_HF_TOKEN", path_prefix="runs/ab")
    api = HeadMovedApi(conflicts=99)
    with pytest.raises(RuntimeError, match="409|412"):
        sync_snapshot(path, cfg, api=api)
    assert sum(name == "create_commit" for name, _ in api.calls) == 6
    api = HeadMovedApi(conflicts=1, statuses=(500,))
    with pytest.raises(RuntimeError, match="500"):
        sync_snapshot(path, cfg, api=api)
    assert sum(name == "create_commit" for name, _ in api.calls) == 1
    assert not list(path.glob("hub_receipt*"))
    api = FakeApi(failure=True)
    with pytest.raises(ConnectionError):
        sync_snapshot(path, cfg, api=api)
    assert sum(name == "create_commit" for name, _ in api.calls) == 1


def test_resume_across_runtimes_ignores_only_the_runtime_entry(saved):
    path, _, state = saved
    other = dict(state["contract"]); other["runtime"] = {**(state["contract"].get("runtime") or {}), "device_name": "another host", "platform": "elsewhere"}
    target = torch.nn.Linear(3, 2)
    with pytest.raises(ValueError, match="resume config differs"):
        load_snapshot(path, target, trusted=True, expected_config=other)
    restored = load_snapshot(path, target, trusted=True, expected_config=other, ignore_runtime=True)
    assert restored["step"] == 3 and restored["runtime_change"]["current"]["device_name"] == "another host"
    different = dict(other); different["width"] = 99
    with pytest.raises(ValueError, match="resume config differs"):
        load_snapshot(path, target, trusted=True, expected_config=different, ignore_runtime=True)


def test_resume_mismatch_names_the_differing_paths_without_values(saved):
    from aistheion.training.checkpoints import config_difference
    path, _, state = saved
    other = dict(state["contract"]); other["width"] = 99; other["extra"] = {"nested": {"a": 1}}
    assert config_difference(state["contract"], other) == ["extra", "width"]
    assert config_difference({"a": {"b": 1, "c": 2}}, {"a": {"b": 1, "c": 3}}) == ["a.c"]
    with pytest.raises(ValueError, match="resume config differs at \['extra', 'width'\]"):
        load_snapshot(path, torch.nn.Linear(3, 2), trusted=True, expected_config=other)


@pytest.mark.parametrize("case", ["runtime_free_match", "no_snapshots_rewrite", "snapshots_remain"])
def test_namespace_contract_can_ignore_the_runtime_of_a_continued_session(saved, tmp_path, monkeypatch, case):
    from aistheion.training.checkpoints import without_runtime, _json_bytes
    path, _, _ = saved
    monkeypatch.setenv("TEST_HF_TOKEN", "dummy")
    prefix = "runs/owned"
    cfg = HubSyncConfig(enabled=True, repo_id="example/research", token_env="TEST_HF_TOKEN", path_prefix=prefix, namespace_contract="ignore_runtime")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    runtime_free = hashlib.sha256(_json_bytes(without_runtime(config))).hexdigest()
    existing = [f"{prefix}/run_contract.json", f"{prefix}/refs/latest.json"] + ([f"{prefix}/step_00000001/manifest.json"] if case == "snapshots_remain" else [])
    marker = tmp_path / "remote_contract.json"
    prior = {"schema_version": 1, "config_sha256": "c" * 64}
    if case == "runtime_free_match":
        prior["config_without_runtime_sha256"] = runtime_free
    marker.write_text(json.dumps(prior))
    api = FakeApi(existing=existing)
    if case == "snapshots_remain":
        with pytest.raises(ValueError, match="contract"):
            sync_snapshot(path, cfg, api=api, download_file=lambda **kwargs: marker)
        return
    result = sync_snapshot(path, cfg, api=api, download_file=lambda **kwargs: marker)
    assert result["config_sha256"] == hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
    commit = [kwargs for name, kwargs in api.calls if name == "create_commit"][0]
    contract_ops = [op for op in commit["operations"] if op.path_in_repo == f"{prefix}/run_contract.json"]
    if case == "no_snapshots_rewrite":
        assert len(contract_ops) == 1 and json.loads(contract_ops[0].path_or_fileobj)["config_without_runtime_sha256"] == runtime_free
    else:
        assert not contract_ops
    strict = HubSyncConfig(enabled=True, repo_id="example/research", token_env="TEST_HF_TOKEN", path_prefix=prefix)
    with pytest.raises(ValueError, match="contract"):
        sync_snapshot(path, strict, api=FakeApi(existing=existing), download_file=lambda **kwargs: marker)
