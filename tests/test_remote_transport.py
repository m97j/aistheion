import io
import json
import os
from pathlib import Path
import stat
import subprocess
import tarfile

import pytest

from aistheion.remote import bundle, colab, metadata


def put(root, name, content):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    put(root, "pyproject.toml", '[project]\nname="test-repo"\n')
    put(root, "src/example/__init__.py", "")
    put(root, "src/example/model.py", "def forward(x): return x\n")
    put(root, "scripts/train.py", "print('explicit launch only')\n")
    put(root, "configs/train.yaml", "steps: 1\n")
    return root


@pytest.fixture
def built(repo, tmp_path):
    out = tmp_path / "bundle"
    receipt = bundle.create_bundle(repo, out, job={"job_id": "trial-1", "entrypoint": "scripts/train.py", "overrides": ["train.steps=1"]})
    return out, receipt


def test_reproducible_bundle_excludes_private_and_weight_files(repo, tmp_path):
    excluded = ["work/research/notes.py", "src/_scratch/notes.py", ".git/config", "src/example/.env", "configs/secrets.yaml",
                "scripts/model.pt", "src/example/optimizer.safetensors", "data/private.npz",
                "src/example/__pycache__/model.pyc", "scripts/archive.zip"]
    for name in excluded:
        put(repo, name, b"private-binary-or-secret")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode) for p in repo.rglob("*") if p.is_file()}
    one, two = tmp_path / "one", tmp_path / "two"
    first = bundle.create_bundle(repo, one)
    second = bundle.create_bundle(repo, two)
    assert first == second
    assert (one / "source.tar").read_bytes() == (two / "source.tar").read_bytes()
    manifest, payload = bundle.verify_bundle(one / "source.tar", first["archive_sha256"])
    assert not set(excluded) & set(payload)
    assert "pyproject.toml" in payload and "src/example/model.py" in payload
    for path, record in before.items():
        assert (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_mode) == record


def test_bundle_and_extraction_never_overwrite(built, repo, tmp_path):
    out, receipt = built
    original = (out / "source.tar").read_bytes()
    with pytest.raises(FileExistsError):
        bundle.create_bundle(repo, out)
    target = tmp_path / "remote-source"
    result = bundle.extract_bundle(out / "source.tar", target, receipt["archive_sha256"])
    assert result["state"] == "source-verified-not-launched"
    assert bundle.verify_extracted(target)["kind"] == "source"
    assert not (target / "src/example/model.py").stat().st_mode & stat.S_IWUSR
    with pytest.raises(FileExistsError):
        bundle.extract_bundle(out / "source.tar", target, receipt["archive_sha256"])
    assert (out / "source.tar").read_bytes() == original


@pytest.mark.parametrize("name", ["../escape.py", "/absolute.py", "C:/drive.py", "src/../escape.py", "src\\bad.py", "src//bad.py", "src/CON.py"])
def test_malicious_archive_paths_rejected_before_destination(built, tmp_path, name):
    archive = tmp_path / "malicious.tar"
    with tarfile.open(archive, "w", format=tarfile.USTAR_FORMAT) as tar:
        info = tarfile.TarInfo(name)
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    target = tmp_path / "not-created"
    with pytest.raises(ValueError):
        bundle.extract_bundle(archive, target, bundle.sha256_bytes(archive.read_bytes()))
    assert not target.exists()
    assert not (tmp_path / "escape.py").exists()


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.CHRTYPE, tarfile.FIFOTYPE])
def test_archive_special_entries_rejected(tmp_path, kind):
    archive = tmp_path / "special.tar"
    with tarfile.open(archive, "w") as tar:
        entry = tarfile.TarInfo("src/special.py")
        entry.type, entry.linkname = kind, "../../private"
        tar.addfile(entry)
    with pytest.raises(ValueError, match="links, special"):
        bundle.verify_bundle(archive, bundle.sha256_bytes(archive.read_bytes()))


def test_archive_duplicates_and_weights_rejected(tmp_path):
    for index, names in enumerate([["src/a.py", "src/a.py"], ["src/model.safetensors"]]):
        archive = tmp_path / f"bad-{index}.tar"
        with tarfile.open(archive, "w") as tar:
            for name in names:
                entry = tarfile.TarInfo(name)
                entry.size = 1
                tar.addfile(entry, io.BytesIO(b"x"))
        with pytest.raises(ValueError):
            bundle.verify_bundle(archive, bundle.sha256_bytes(archive.read_bytes()))


def test_archive_digest_and_changed_extracted_code_rejected(built, tmp_path):
    out, receipt = built
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        bundle.verify_bundle(out / "source.tar", "0" * 64)
    target = tmp_path / "extracted"
    bundle.extract_bundle(out / "source.tar", target, receipt["archive_sha256"])
    source = target / "src/example/model.py"
    source.chmod(0o644)
    source.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        bundle.verify_extracted(target)


@pytest.mark.parametrize("content", ['api_key = "sensitive-value"', '"hf_token": "sensitive-value"', '-----BEGIN PRIVATE KEY-----', "hf_" + "A" * 30])
def test_secret_content_is_rejected_not_silently_uploaded(repo, tmp_path, content):
    put(repo, "configs/connection.yaml", content)
    with pytest.raises(ValueError, match="credential-like"):
        bundle.create_bundle(repo, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_source_symlink_is_rejected(repo, tmp_path):
    target = put(tmp_path, "private.py", "sensitive")
    try:
        (repo / "src/example/link.py").symlink_to(target)
    except OSError:
        pytest.skip("host does not permit creating symlinks")
    with pytest.raises(ValueError, match="symlink"):
        bundle.create_bundle(repo, tmp_path / "new")


@pytest.mark.parametrize("override", ["HF_TOKEN=private", "x=C:/Users/person/data", "train.steps=1\nprint('bad')"])
def test_job_freeze_rejects_secrets_local_paths_and_controls(repo, tmp_path, override):
    with pytest.raises(ValueError):
        bundle.create_bundle(repo, tmp_path / "new", job={"job_id": "a", "entrypoint": "scripts/train.py", "overrides": [override]})


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "remote-run"
    put(root, "metrics.jsonl", '{"step":1,"loss":0.4}\n')
    put(root, "profile.json", '{"unique_total_parameters":123,"contract":{"model":{"width":32}}}')
    put(root, "training.log", "training complete\n")
    put(root, "checkpoints/step_00000001/hub_receipt_" + "a" * 40 + ".json", '{"commit_oid":"' + "a" * 40 + '"}')
    put(root, "checkpoints/step_00000001/model.safetensors", b"weights-do-not-copy")
    put(root, "checkpoints/step_00000001/trainer_state.pt", b"optimizer-do-not-copy")
    put(root, "results.zip", b"weights-in-archive")
    put(root, "resolved_config.json", '{"private_local_config":true}')
    return root


def test_metadata_only_staging_and_collection_preserve_weights(run, tmp_path):
    staged, collected = tmp_path / "staged", tmp_path / "collected"
    manifest = metadata.stage_metadata(run, staged)
    assert len(manifest["files"]) == 4
    assert not any(name.endswith((".pt", ".safetensors", ".zip")) for name in manifest["files"])
    assert "resolved_config.json" not in manifest["files"]
    assert metadata.collect_staged(staged, collected) == manifest
    assert metadata.verify_collection(collected) == manifest
    assert (run / "checkpoints/step_00000001/model.safetensors").read_bytes() == b"weights-do-not-copy"
    with pytest.raises(FileExistsError):
        metadata.collect_staged(staged, collected)


@pytest.mark.parametrize("name", ["../profile.json", "model.safetensors", "trainer_state.pt", "results.tar", "/tmp/profile.json"])
def test_metadata_selection_rejects_paths_weights_archives(run, tmp_path, name):
    with pytest.raises(ValueError):
        metadata.stage_metadata(run, tmp_path / "new", selected=[name])
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("data", [b"PK\x03\x04\x00fake-weight-zip", b'{"weights":[1,2,3]}', b'{"api_key":"secret"}'])
def test_metadata_rejects_disguised_binary_weights_and_secrets(run, tmp_path, data):
    put(run, "profile.json", data)
    with pytest.raises(ValueError):
        metadata.stage_metadata(run, tmp_path / "new")


def test_runtime_probe_and_optimizer_settings_are_metadata_not_state(run, tmp_path):
    put(run, "runtime_probe.json", '{"cuda_available":false,"device_count":0}')
    put(run, "profile.json", '{"optimizer":{"name":"adamw","lr":0.001,"betas":[0.9,0.99]}}')
    manifest = metadata.stage_metadata(run, tmp_path / "approved")
    assert "runtime_probe.json" in manifest["files"]
    put(run, "profile.json", '{"optimizer":{"state":{"0":{"exp_avg":[1,2]}}}}')
    with pytest.raises(ValueError, match="optimizer state"):
        metadata.stage_metadata(run, tmp_path / "rejected")


def test_unquoted_secret_in_log_is_rejected(run, tmp_path):
    put(run, "training.log", "WANDB_API_KEY=0123456789abcdef0123456789abcdef\n")
    with pytest.raises(ValueError, match="credential-like"):
        metadata.stage_metadata(run, tmp_path / "rejected")


def test_metadata_integrity_failure(run, tmp_path):
    staged = tmp_path / "staged"
    metadata.stage_metadata(run, staged)
    (staged / "profile.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="integrity"):
        metadata.collect_staged(staged, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_metadata_symlink_cannot_read_outside_run(run, tmp_path):
    (run / "profile.json").unlink()
    outside = put(tmp_path, "private.json", '{"private":true}')
    try:
        (run / "profile.json").symlink_to(outside)
    except OSError:
        pytest.skip("host does not permit creating symlinks")
    with pytest.raises(ValueError, match="symlink"):
        metadata.stage_metadata(run, tmp_path / "new")


def test_upload_plan_has_no_allocation_install_launch_or_delete(built, tmp_path):
    source, receipt = built
    plan_dir = tmp_path / "plan"
    plan = colab.upload_plan(source, plan_dir, session="already-running")
    assert [cmd[1] for cmd in plan["commands"]] == ["ls", "exec", "upload", "exec", "download"]
    assert all(cmd[2:4] == ["-s", "already-running"] for cmd in plan["commands"])
    calls = []
    def fake_runner(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if cmd[1] == "download":
            Path(cmd[-1]).write_bytes(bundle.json_bytes({"archive_sha256": plan["archive_sha256"],
                                                       "state": "source-verified-not-launched"}))
    colab.execute_upload_plan(plan_dir / "upload_plan.json", session="already-running", runner=fake_runner)
    assert len(calls) == 5 and all(not kwargs["shell"] for _, kwargs in calls)
    assert not plan["training_started"]
    assert receipt["archive_sha256"][:16] in plan["remote_source"]
    namespace = {}
    exec(colab._bootstrap(bundle, metadata), namespace)
    assert namespace["_mod"].metadata_name("profile.json")


def test_explicit_session_and_plan_integrity_guards(built, tmp_path):
    source, _ = built
    with pytest.raises(ValueError, match="explicit"):
        colab.upload_plan(source, tmp_path / "bad", session="")
    out = tmp_path / "plan"
    colab.upload_plan(source, out, session="session-a")
    with pytest.raises(ValueError, match="session"):
        colab.execute_upload_plan(out / "upload_plan.json", session="session-b")
    (out / "verify_extract.py").write_text("print('modified after review')")
    calls = []
    with pytest.raises(ValueError, match="changed"):
        colab.execute_upload_plan(out / "upload_plan.json", session="session-a", runner=lambda *a, **kw: calls.append(a))
    assert not calls


def test_missing_session_stops_before_upload(built, tmp_path):
    source, _ = built
    out = tmp_path / "plan"
    colab.upload_plan(source, out, session="missing")
    calls = []
    def fail(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(1, cmd)
    with pytest.raises(subprocess.CalledProcessError):
        colab.execute_upload_plan(out / "upload_plan.json", session="missing", runner=fail)
    assert len(calls) == 1 and calls[0][1] == "ls"


def test_kernel_failure_cannot_be_reported_as_upload_success(built, tmp_path):
    source, _ = built
    out = tmp_path / "plan"
    colab.upload_plan(source, out, session="existing")
    # Some Jupyter clients surface a Python exception in output but exit zero.
    # Without the extraction acknowledgement this must still fail locally.
    with pytest.raises(FileNotFoundError):
        colab.execute_upload_plan(out / "upload_plan.json", session="existing", runner=lambda *a, **kw: None)


def test_colab_collect_downloads_only_manifest_approved_metadata(run, tmp_path):
    server_export = tmp_path / "server-export"
    calls = []
    def fake_runner(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "exec":
            metadata.stage_metadata(run, server_export)
        if cmd[1] == "download":
            relative = "/".join(cmd[4].split("/")[3:])
            Path(cmd[5]).write_bytes((server_export / relative).read_bytes())
    result = colab.collect_colab(session="existing", remote_run="/content/runs/trial", output_dir=tmp_path / "return", runner=fake_runner)
    assert result["file_count"] == 4 and result["weights_downloaded"] is False
    downloads = [cmd[4] for cmd in calls if cmd[1] == "download"]
    assert len(downloads) == 5
    assert all(name.endswith((".json", ".jsonl", ".log")) for name in downloads)
    assert metadata.verify_collection(tmp_path / "return/metadata")["kind"] == "metadata-only"


def test_malicious_remote_manifest_rejected_before_weight_download(tmp_path):
    calls = []
    def malicious(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "download":
            Path(cmd[5]).write_bytes(bundle.json_bytes({"schema_version": 1, "kind": "metadata-only",
                "files": {"model.safetensors": {"sha256": "a" * 64, "bytes": 1}}}))
    with pytest.raises(ValueError, match="disallowed"):
        colab.collect_colab(session="existing", remote_run="/content/runs/trial", output_dir=tmp_path / "return", runner=malicious)
    assert len([cmd for cmd in calls if cmd[1] == "download"]) == 1


def test_status_and_logs_never_implicitly_allocate():
    calls = []
    runner = lambda command, **kwargs: calls.append(command)
    colab.session_status(session="existing", runner=runner)
    colab.session_log(session="existing", lines=12, runner=runner)
    assert [cmd[1] for cmd in calls] == ["status", "log"]
    assert all(cmd[2:4] == ["-s", "existing"] for cmd in calls)
