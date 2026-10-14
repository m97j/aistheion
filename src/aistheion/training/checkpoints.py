"""Immutable local snapshots with explicit, opt-in Hub durability.

Weights are safetensors; exact training continuation also needs a trusted,
weights-only-compatible PyTorch state file. No network operation occurs on import.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import time
import uuid

import torch


_FILES = {"model.safetensors", "config.json", "trainer_state.pt"}
_SECRET_KEYS = {"token", "password", "secret", "api_key", "access_token",
                "credential", "credentials", "authorization", "hf_token", "wandb_api_key"}
_PATH_KEYS = {"path", "local_path", "manifest_path", "dataset_path", "output_dir",
              "cache_dir", "local_dir", "resume_path", "data_dir", "spool_dir"}
_COMMIT = re.compile(r"[0-9a-f]{40}")
_COMMIT_ATTEMPTS = 6  # concurrent-writer (HTTP 409 / 412) retries when parallel sessions share one repository


def _http_status(error):
    """The HTTP status carried by a Hub client error, or None."""
    return getattr(getattr(error, "response", None), "status_code", None)
_TRAIN_STATE_KEYS = {"schema_version", "step", "contract", "optimizer", "scaler", "sampler",
                     "rng", "scheduler", "tracking"}


def _check_string(value, location):
    if re.match(r"^(?:[A-Za-z]:[\\/]|/|\\\\|~/|file:)", value):
        raise ValueError(f"local/absolute path is not public metadata: {location}")
    if re.search(r"(?:hf_[A-Za-z0-9]{12,}|Bearer\s+\S+|sk-[A-Za-z0-9]{12,})", value):
        raise ValueError(f"credential-like content is not public metadata: {location}")


def public_config(value, location="config"):
    """Validate JSON metadata without silently deleting resume-relevant values.

Callers must select a technical allowlist before calling this function. Raw
dataset manifests, host paths, environment dumps and credentials are excluded.
This validation is defense in depth, not a general-purpose secret detector.
"""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"metadata keys must be strings: {location}")
            lowered = key.lower()
            if lowered in _SECRET_KEYS or lowered.endswith(("_password", "_secret", "_api_key")):
                raise ValueError(f"secret field is not public metadata: {location}.{key}")
            if lowered in _PATH_KEYS and item is not None:
                raise ValueError(f"local path field is not public metadata: {location}.{key}")
            result[key] = public_config(item, f"{location}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [public_config(item, f"{location}[]") for item in value]
    if isinstance(value, str):
        _check_string(value, location)
        return value
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise TypeError(f"metadata must contain finite JSON primitives: {location}")


def _check_state(value, location="trainer_state"):
    """Restrict torch.save payload to tensors and weights_only-safe primitives."""
    if isinstance(value, torch.Tensor):
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if type(key) not in (str, int):
                raise TypeError(f"unsupported state key: {location}")
            if isinstance(key, str):
                lowered = key.lower()
                if lowered in _SECRET_KEYS or lowered.endswith(("_password", "_secret", "_api_key")):
                    raise ValueError(f"secret state field: {location}.{key}")
                if lowered in _PATH_KEYS and item is not None:
                    raise ValueError(f"local path state field: {location}.{key}")
            _check_state(item, f"{location}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_state(item, f"{location}[]")
        return
    if isinstance(value, str):
        _check_string(value, location)
        return
    if value is None or type(value) in (bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    raise TypeError(f"unsupported or nonfinite trainer state: {location}")


def _check_trainer_state(state):
    if not isinstance(state, dict) or not set(state).issubset(_TRAIN_STATE_KEYS):
        raise ValueError("trainer state must use the optimizer/scaler/sampler/RNG metadata allowlist")
    _check_state(state)


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write(path, content):
    with path.open("xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _publish(partial, target):
    # Windows virus scanners/indexers can briefly retain a just-written file.
    # Retry only those sharing/access errors, never replace an existing result.
    for attempt in range(5):
        if target.exists():
            raise FileExistsError(target)
        try:
            partial.rename(target)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 4:
                raise
            time.sleep(.05 * (attempt + 1))


def _save(root, *, step, model, trainer_state, config):
    if type(step) is not int or step < 0:
        raise ValueError("step must be a nonnegative integer")
    metadata = public_config(config)
    if trainer_state is not None:
        if "model" in trainer_state:
            raise ValueError("trainer_state must not duplicate model weights")
        _check_trainer_state(trainer_state)
        if trainer_state.get("step") != step:
            raise ValueError("trainer state step differs from snapshot step")
        if "contract" in trainer_state and public_config(trainer_state["contract"]) != metadata:
            raise ValueError("trainer contract differs from config.json")
    from safetensors.torch import save_file
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"step_{step:08d}"
    lock = root / f".step_{step:08d}.lock"
    # Exclusive lock prevents two writers from replacing an empty destination.
    with lock.open("xb"):
        pass
    try:
        if target.exists():
            raise FileExistsError(target)
        partial = root / f".step_{step:08d}.{uuid.uuid4().hex}.partial"
        partial.mkdir()
        # Clone snapshots to CPU: tied tensors are represented by equal values;
        # target architecture recreates parameter tying during load_state_dict.
        weights = {key: tensor.detach().cpu().contiguous().clone()
                   for key, tensor in model.state_dict().items()}
        save_file(weights, str(partial / "model.safetensors"), metadata={"format": "pt"})
        _write(partial / "config.json", _json_bytes(metadata))
        names = ["model.safetensors", "config.json"]
        if trainer_state is not None:
            with (partial / "trainer_state.pt").open("xb") as handle:
                torch.save(trainer_state, handle)
                handle.flush()
                os.fsync(handle.fileno())
            names.append("trainer_state.pt")
        with (partial / "model.safetensors").open("r+b") as handle:
            os.fsync(handle.fileno())
        manifest = {"schema_version": 1, "step": step,
                    "kind": "training" if trainer_state is not None else "inference",
                    "files": {name: {"sha256": _sha256(partial / name),
                                     "bytes": (partial / name).stat().st_size} for name in names}}
        _write(partial / "manifest.json", _json_bytes(manifest))
        _publish(partial, target)
        return target
    finally:
        # Only the lock created by this call is removed. Failed partial snapshots
        # remain recoverable and are never mistaken for completed snapshots.
        lock.unlink()


def save_snapshot(root, *, step, model, trainer_state, config):
    """Create one complete snapshot; existing steps are never overwritten."""
    if not isinstance(trainer_state, dict):
        raise TypeError("trainer_state must be a dictionary")
    return _save(root, step=step, model=model, trainer_state=trainer_state, config=config)


def export_inference(root, *, step, model, config):
    """Export weights/config only; does not claim resumable training state."""
    return _save(root, step=step, model=model, trainer_state=None, config=config)


def verify_snapshot(snapshot):
    """Check schema, exact payload allowlist, size and SHA256 before loading."""
    snapshot = Path(snapshot)
    if snapshot.is_symlink() or not snapshot.is_dir():
        raise ValueError("snapshot must be a real directory")
    manifest_path = snapshot / "manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("symlink manifest is not allowed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("kind") not in {"training", "inference"}:
        raise ValueError("unsupported checkpoint manifest")
    if type(manifest.get("step")) is not int or manifest["step"] < 0:
        raise ValueError("invalid manifest step")
    expected = _FILES if manifest["kind"] == "training" else _FILES - {"trainer_state.pt"}
    if set(manifest.get("files", {})) != expected:
        raise ValueError("checkpoint payload differs from exact file allowlist")
    for name, entry in manifest["files"].items():
        path = snapshot / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing/nonregular checkpoint payload: {name}")
        if path.stat().st_size != entry.get("bytes") or _sha256(path) != entry.get("sha256"):
            raise ValueError(f"checkpoint integrity mismatch: {name}")
    public_config(json.loads((snapshot / "config.json").read_text(encoding="utf-8")))
    return manifest


def load_weights(snapshot, model):
    """Load inference tensors after hash checks; no trainer pickle is opened."""
    from safetensors.torch import load_file
    verify_snapshot(snapshot)
    snapshot = Path(snapshot)
    model.load_state_dict(load_file(str(snapshot / "model.safetensors")), strict=True)
    return json.loads((snapshot / "config.json").read_text(encoding="utf-8"))


def config_difference(left, right, prefix=""):
    """The dotted paths at which two public configs differ (keys only, never values: the message may be logged)."""
    if isinstance(left, dict) and isinstance(right, dict):
        paths = []
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                paths.append(f"{prefix}{key}")
            elif left[key] != right[key]:
                paths += config_difference(left[key], right[key], f"{prefix}{key}.")
        return paths
    return [prefix.rstrip(".") or "<root>"]


def without_runtime(config):
    """A contract or public config with its ``runtime`` entry (host platform, device name, thread count) removed."""
    if not isinstance(config, dict):
        return config
    return {key: value for key, value in config.items() if key != "runtime"}


def load_snapshot(snapshot, model, *, trusted=False, expected_config=None, ignore_runtime=False):
    """Load own trusted training state with weights_only=True and strict config.

SHA256 detects corruption; it does not authenticate an untrusted uploader.
The caller restores optimizer/scaler/sampler/RNG after validating its contract.
``ignore_runtime=True`` lets a session continue on another host of the same kind: the contract is compared without its
``runtime`` entry, and the two runtime descriptions are returned under ``state["runtime_change"]`` for the record.
"""
    if not trusted:
        raise ValueError("full resume requires trusted=True for an owned/verified snapshot")
    manifest = verify_snapshot(snapshot)
    if manifest["kind"] != "training":
        raise ValueError("inference exports cannot resume training")
    snapshot = Path(snapshot)
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    compare = without_runtime if ignore_runtime else (lambda value: value)
    if expected_config is not None and compare(config) != compare(public_config(expected_config)):
        raise ValueError(f"resume config differs at {config_difference(compare(config), compare(public_config(expected_config)))}")
    state = torch.load(snapshot / "trainer_state.pt", map_location="cpu", weights_only=True)
    _check_trainer_state(state)
    if not isinstance(state, dict) or state.get("step") != manifest["step"]:
        raise ValueError("trainer state step differs from manifest")
    if "contract" in state and public_config(state["contract"]) != config:
        raise ValueError("trainer contract differs from config.json")
    if ignore_runtime and expected_config is not None:
        state["runtime_change"] = {"snapshot": config.get("runtime"), "current": public_config(expected_config).get("runtime")}
    load_weights(snapshot, model)
    return state


@dataclass(frozen=True)
class HubSyncConfig:
    enabled: bool = False
    repo_id: str | None = None
    revision: str = "main"
    path_prefix: str = "runs/default"
    token_env: str = "HF_TOKEN"
    private_required: bool = True
    create_repo: bool = False
    # "strict": a run namespace accepts only snapshots whose config.json hash equals the namespace contract's.
    # "ignore_runtime": also accepts a config that differs only in its runtime entry (a session continued on another
    # host); a namespace whose contract predates that identity and holds no snapshot any more is re-established.
    namespace_contract: str = "strict"


def _remote_path(value):
    if (not value or "\\" in value or any(part in {"", ".", ".."} for part in value.split("/"))
            or PurePosixPath(value).is_absolute() or ":" in value):
        raise ValueError("remote path must be a relative, traversal-free POSIX path")
    return value


def sync_snapshot(snapshot, config, *, refs=("latest",), api=None, download_file=None):
    """Upload an explicit snapshot and refs in one synchronous Hub commit.

No broad folder upload, background job, credential discovery or local retention.
Failures leave the completed local spool intact for a deliberate retry.
"""
    if not config.enabled:
        return None
    if not config.repo_id or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", config.repo_id):
        raise ValueError("enabled Hub sync requires an explicit namespace/repository")
    prefix = _remote_path(config.path_prefix)
    if not config.revision or config.revision.startswith("refs/"):
        raise ValueError("specify an explicit ordinary Hub branch")
    if not set(refs).issubset({"latest", "best", "final"}):
        raise ValueError("supported snapshot refs: latest, best, final")
    snapshot = Path(snapshot)
    manifest = verify_snapshot(snapshot)
    if snapshot.name != f"step_{manifest['step']:08d}":
        raise ValueError("snapshot directory must match its declared step")
    # Revalidate trainer metadata before any network call; tensors never contain
    # input examples here, only explicitly selected optimizer/sampler/RNG state.
    if manifest["kind"] == "training":
        _check_trainer_state(torch.load(snapshot / "trainer_state.pt", map_location="cpu", weights_only=True))
    token = os.environ.get(config.token_env)
    if not token:
        raise ValueError(f"Hub token environment variable is unset: {config.token_env}")
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    if api is None:
        api = HfApi(token=token)
    if config.create_repo:
        api.create_repo(repo_id=config.repo_id, repo_type="model", private=config.private_required,
                        exist_ok=True, token=token)
    remote = f"{prefix}/{snapshot.name}"
    contract_path = f"{prefix}/run_contract.json"
    contract_sha256 = _sha256(snapshot / "config.json")
    if config.namespace_contract not in {"strict", "ignore_runtime"}:
        raise ValueError("namespace_contract must be strict or ignore_runtime")
    runtime_free_sha256 = hashlib.sha256(_json_bytes(without_runtime(json.loads((snapshot / "config.json").read_text(encoding="utf-8"))))).hexdigest()
    attempt = 0
    while True:
        attempt += 1
        # The commit is pinned to the branch head read here. Sessions that share the repository (one per
        # seed, in parallel) can move the head while this snapshot uploads; the Hub then rejects the commit
        # with 412 and the head is re-read and the whole check repeated, a bounded number of times.
        info = api.repo_info(repo_id=config.repo_id, repo_type="model", revision=config.revision, token=token)
        if config.private_required and not info.private:
            raise ValueError("Hub sync requires a private repository")
        parent_commit = info.sha
        # An immutable run/step path cannot silently replace somebody else's result.
        existing = set(api.list_repo_files(repo_id=config.repo_id, repo_type="model",
                                           revision=parent_commit, token=token))
        if any(name.startswith(remote + "/") for name in existing):
            if attempt > 1 and f"{remote}/manifest.json" in existing:
                # A retried commit whose first attempt was applied by the Hub although its reply failed: the same
                # snapshot (byte-identical manifest) is already at this path, so the upload is complete.
                if download_file is None:
                    download_file = hf_hub_download
                remote_manifest = Path(download_file(repo_id=config.repo_id, repo_type="model", filename=f"{remote}/manifest.json",
                                                     revision=parent_commit, token=token))
                if _sha256(remote_manifest) == _sha256(snapshot / "manifest.json"):
                    receipt = {"schema_version": 1, "repo_id": config.repo_id, "commit_oid": parent_commit, "snapshot": remote,
                               "manifest_sha256": _sha256(snapshot / "manifest.json"), "config_sha256": contract_sha256,
                               "refs": sorted(set(refs)), "applied_by_an_earlier_attempt": True}
                    _write(snapshot / f"hub_receipt_{parent_commit}.json", _json_bytes(receipt))
                    return receipt
            raise FileExistsError(f"remote snapshot already exists: {remote}")
        owned_namespace = {name for name in existing if name.startswith(prefix + "/")}
        rewrite_contract = False
        if owned_namespace:
            if contract_path not in existing:
                raise ValueError("existing Hub run namespace has no verified contract; choose a new path_prefix")
            if download_file is None:
                download_file = hf_hub_download
            prior_path = Path(download_file(repo_id=config.repo_id, repo_type="model", filename=contract_path,
                                            revision=parent_commit, token=token))
            prior = json.loads(prior_path.read_text(encoding="utf-8"))
            prior_ok = prior.get("schema_version") == 1 and prior.get("config_sha256") == contract_sha256
            if not prior_ok and prior.get("schema_version") == 1 and config.namespace_contract == "ignore_runtime":
                if prior.get("config_without_runtime_sha256") == runtime_free_sha256:
                    prior_ok = True
                elif not any(name.startswith(prefix + "/step_") for name in existing):
                    # The namespace's contract predates the runtime-free identity and no snapshot is left to compare
                    # against (pruned before a fresh restart): the contract is re-established with both identities.
                    prior_ok = rewrite_contract = True
            if not prior_ok:
                raise ValueError("Hub run namespace belongs to a different training contract; choose a new path_prefix")
        operations = [CommitOperationAdd(path_in_repo=f"{remote}/{name}", path_or_fileobj=str(snapshot / name))
                      for name in sorted(set(manifest["files"]) | {"manifest.json"})]
        if not owned_namespace or rewrite_contract:
            operations.append(CommitOperationAdd(path_in_repo=contract_path, path_or_fileobj=_json_bytes(
                {"schema_version": 1, "config_sha256": contract_sha256, "config_without_runtime_sha256": runtime_free_sha256})))
        ref = {"schema_version": 1, "snapshot": remote, "step": manifest["step"],
               "manifest_sha256": _sha256(snapshot / "manifest.json"), "config_sha256": contract_sha256}
        operations += [CommitOperationAdd(path_in_repo=f"{prefix}/refs/{name}.json", path_or_fileobj=_json_bytes(ref))
                       for name in sorted(set(refs))]
        try:
            result = api.create_commit(repo_id=config.repo_id, repo_type="model", revision=config.revision,
                                       operations=operations, commit_message=f"Checkpoint step {manifest['step']}",
                                       parent_commit=parent_commit, token=token, run_as_future=False)
            break
        except Exception as error:  # noqa: BLE001 - only the two concurrent-writer conflicts are retried
            # 412: the branch head moved under this commit. 409: the Hub is still applying another
            # writer's commit ("another commit operation is in progress"). Both are transient when
            # parallel sessions share one repository; everything else is raised unchanged.
            if _http_status(error) not in (409, 412) or attempt >= _COMMIT_ATTEMPTS:
                raise
            time.sleep(min(30., 2. ** attempt + random.uniform(0., 1.)))
    oid = result.oid
    if not isinstance(oid, str) or not _COMMIT.fullmatch(oid):
        raise RuntimeError("Hub upload did not return an immutable commit receipt")
    receipt = {"schema_version": 1, "repo_id": config.repo_id, "commit_oid": oid,
               "snapshot": remote, "manifest_sha256": ref["manifest_sha256"],
               "config_sha256": contract_sha256, "refs": sorted(set(refs))}
    _write(snapshot / f"hub_receipt_{oid}.json", _json_bytes(receipt))
    return receipt


def download_snapshot(*, repo_id, commit_oid, remote_path, cache_dir, token_env="HF_TOKEN", download=None):
    """Fetch only checkpoint files at an immutable commit, then verify hashes.

Downloading a checkpoint is distinct from authorizing trusted full resume.
"""
    if not _COMMIT.fullmatch(commit_oid):
        raise ValueError("remote resume must pin a full immutable 40-character commit hash")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id):
        raise ValueError("explicit namespace/repository is required")
    remote_path = _remote_path(remote_path)
    from huggingface_hub import snapshot_download
    if download is None:
        download = snapshot_download
    root = Path(download(repo_id=repo_id, repo_type="model", revision=commit_oid,
                         cache_dir=str(cache_dir), token=os.environ.get(token_env) or False,
                         allow_patterns=[f"{remote_path}/{name}" for name in sorted(_FILES | {"manifest.json"})]))
    snapshot = root / remote_path
    # Hub cache materializes files as symlinks on some OSes. Copying to an own
    # staging directory is required before verification/loading in that case.
    if any((snapshot / name).is_symlink() for name in _FILES | {"manifest.json"}):
        import shutil
        staging = Path(cache_dir) / f"verified_{commit_oid}_{uuid.uuid4().hex}"
        staging.mkdir(parents=True, exist_ok=False)
        for name in _FILES | {"manifest.json"}:
            source = snapshot / name
            if source.is_file():
                shutil.copyfile(source, staging / name)
        snapshot = staging
    verify_snapshot(snapshot)
    return snapshot


# Store continuity for interrupted sessions: listing a run's snapshots and ledger slices, pruning superseded snapshots
# and keeping the per-step ledger continuous across runtimes (a resumed session starts a new ledger file).
_STEP_DIR = re.compile(r"step_(\d{8})$")
_LEDGER_SLICE = re.compile(r"metrics_upto_(\d{8})\.jsonl$")


def list_store_run(repo_id, prefix, *, api, revision="main", token_env="HF_TOKEN"):
    """The snapshots and ledger slices of one run namespace on the store at the branch head.

Returns ``{"head": commit, "snapshots": {step: remote_dir}, "ledgers": {step: remote_file}}``; nothing is downloaded.
"""
    prefix = _remote_path(prefix)
    token = os.environ.get(token_env)
    info = api.repo_info(repo_id=repo_id, repo_type="model", revision=revision, token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="model", revision=info.sha, token=token)
    snapshots, ledgers = {}, {}
    for name in files:
        if not name.startswith(prefix + "/"):
            continue
        parts = name[len(prefix) + 1:].split("/")
        if len(parts) == 2 and parts[1] == "manifest.json" and _STEP_DIR.fullmatch(parts[0]):
            snapshots[int(parts[0][5:])] = f"{prefix}/{parts[0]}"
        elif len(parts) == 2 and parts[0] == "ledgers" and _LEDGER_SLICE.fullmatch(parts[1]):
            ledgers[int(parts[1][13:21])] = name
    return {"head": info.sha, "snapshots": snapshots, "ledgers": ledgers}


def resumable_step(listing, total_steps, *, require_ledger=True):
    """Where a stage can continue from: ``("complete", total_steps)`` when the final snapshot exists, ``("resume", step)``
for the latest earlier snapshot (with a ledger slice when required), ``("fresh", 0)`` when nothing usable exists."""
    steps = sorted(listing["snapshots"])
    if total_steps in steps:
        return "complete", total_steps
    candidates = [s for s in steps if 0 < s < total_steps and (not require_ledger or s in listing["ledgers"])]
    return ("resume", candidates[-1]) if candidates else ("fresh", 0)


def _commit_with_retry(api, *, repo_id, revision, operations, message, token):
    attempt = 0
    while True:
        attempt += 1
        try:
            return api.create_commit(repo_id=repo_id, repo_type="model", revision=revision, operations=operations,
                                     commit_message=message, token=token, run_as_future=False)
        except Exception as error:  # noqa: BLE001 - only the two concurrent-writer conflicts are retried
            if _http_status(error) not in (409, 412) or attempt >= _COMMIT_ATTEMPTS:
                raise
            time.sleep(min(30., 2. ** attempt + random.uniform(0., 1.)))


def prune_store_snapshots(repo_id, prefix, *, keep_steps=(), keep_latest=2, api, revision="main", token_env="HF_TOKEN", listing=None):
    """Delete the run namespace's snapshot directories except ``keep_steps`` and the latest ``keep_latest`` other steps,
in one commit (retried on concurrent-writer conflicts). Returns the deleted steps. The repository's history keeps the
blobs until it is squashed; pruning bounds what the branch head lists."""
    from huggingface_hub import CommitOperationDelete
    prefix = _remote_path(prefix)
    token = os.environ.get(token_env)
    if listing is None:
        listing = list_store_run(repo_id, prefix, api=api, revision=revision, token_env=token_env)
    steps = sorted(listing["snapshots"])
    others = [s for s in steps if s not in set(keep_steps)]
    keep = set(keep_steps) | set(others[len(others) - keep_latest:] if keep_latest else [])
    delete = [s for s in steps if s not in keep]
    if not delete:
        return []
    operations = [CommitOperationDelete(path_in_repo=listing["snapshots"][s] + "/", is_folder=True) for s in delete]
    _commit_with_retry(api, repo_id=repo_id, revision=revision, operations=operations,
                       message=f"Prune {len(delete)} superseded snapshots under {prefix}", token=token)
    return delete


def ledger_rows_upto(ledger_path, step):
    """The per-step ledger lines whose step is at most ``step``; the last one must be ``step`` itself."""
    rows = [line for line in Path(ledger_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = [line for line in rows if json.loads(line).get("step", 0) <= step]
    if not kept or json.loads(kept[-1]).get("step") != step:
        raise ValueError("ledger does not reach the requested step")
    return kept


def upload_ledger_slice(ledger_path, repo_id, prefix, step, *, api, revision="main", token_env="HF_TOKEN"):
    """Upload the ledger rows up to ``step`` as ``prefix/ledgers/metrics_upto_<step>.jsonl``, so that a session resumed
from that step's snapshot on another runtime can continue the ledger without a gap. Returns the remote path."""
    from huggingface_hub import CommitOperationAdd
    prefix = _remote_path(prefix)
    token = os.environ.get(token_env)
    kept = ledger_rows_upto(ledger_path, step)
    remote = f"{prefix}/ledgers/metrics_upto_{step:08d}.jsonl"
    operations = [CommitOperationAdd(path_in_repo=remote, path_or_fileobj=("\n".join(kept) + "\n").encode("utf-8"))]
    _commit_with_retry(api, repo_id=repo_id, revision=revision, operations=operations,
                       message=f"Ledger slice to step {step} under {prefix}", token=token)
    return remote
