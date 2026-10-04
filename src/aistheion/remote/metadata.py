"""Metadata-only export and collection; checkpoint bytes remain remote/HF."""
import json
import math
from pathlib import Path, PurePosixPath
import re

from .bundle import (json_bytes, sha256_bytes, safe_relative, no_symlink_chain,
                     validate_text, _read_regular)


MAX_METADATA_FILE = 8 * 1024 * 1024
MAX_METADATA_TOTAL = 32 * 1024 * 1024
MAX_METADATA_FILES = 256
COLLECTION_MANIFEST = "collection_manifest.json"
KNOWN_METADATA = {"metrics.json", "metrics.jsonl", "profile.json", "status.json", "run.json",
                  "runtime_probe.json", "extraction_receipt.json",
                  "environment_manifest.json", "data_manifest.json", "dataset_manifest.json",
                  "code_manifest.json", "config_hashes.json", "job_receipt.json", "exit_status.json",
                  "evaluation.json", "evaluation_summary.json", "stdout.log", "stderr.log", "training.log"}
FORBIDDEN_KEYS = {"weights", "model_weights", "optimizer_state", "trainer_state",
                  "state_dict", "parameter_values", "tensor_data", "model_state", "raw_data",
                  "password", "secret", "api_key", "access_token", "hf_token", "wandb_api_key"}


def metadata_name(name):
    safe_relative(name)
    parts = name.split("/")
    if any(part.startswith(".") or part.lower() in {"secrets", "credentials", "wandb", "data"} for part in parts):
        return False
    leaf = PurePosixPath(name).name
    if leaf in KNOWN_METADATA:
        return True
    return bool(re.fullmatch(r"(?:checkpoint_receipt_\d{8}|hub_receipt_[0-9a-f]{40})\.json", leaf))


def _metadata_value(value, depth=0):
    if depth > 20:
        raise ValueError("metadata nesting exceeds limit")
    if isinstance(value, dict):
        if len(value) > 5000:
            raise ValueError("oversized metadata object")
        for key, item in value.items():
            if not isinstance(key, str) or key.lower() in FORBIDDEN_KEYS:
                raise ValueError("secret, training tensor state or raw data is not metadata")
            if key.lower() == "optimizer" and not (isinstance(item, str) or (
                    isinstance(item, dict) and set(item).issubset({"name", "lr", "learning_rate", "weight_decay",
                        "clip_norm", "grouped_weight_decay", "betas", "eps"}))):
                raise ValueError("optimizer hyperparameters are metadata; optimizer state is not")
            _metadata_value(item, depth + 1)
    elif isinstance(value, list):
        if len(value) > 10000:
            raise ValueError("raw arrays are not metadata")
        for item in value:
            _metadata_value(item, depth + 1)
    elif isinstance(value, str):
        if len(value) > 16384:
            raise ValueError("oversized metadata string")
    elif value is None or type(value) in (bool, int):
        return
    elif type(value) is float and math.isfinite(value):
        return
    else:
        raise ValueError("metadata must be finite JSON primitives")


def validate_metadata(data, name):
    if not metadata_name(name) or len(data) > MAX_METADATA_FILE:
        raise ValueError("file is outside metadata allowlist or size budget")
    text = validate_text(data, name)
    if name.endswith(".json"):
        _metadata_value(json.loads(text))
    elif name.endswith(".jsonl"):
        for line in text.splitlines():
            if line.strip():
                _metadata_value(json.loads(line))
    else:
        # Text logs are bounded and checked for binary/credential-like contents.
        if any(len(line) > 16384 for line in text.splitlines()):
            raise ValueError("oversized log line may contain dumped tensors or raw data")
    return data


def stage_metadata(run_root, destination, *, selected=None):
    """On the training host, copy validated small files into a fresh export dir."""
    root = no_symlink_chain(run_root)
    if not root.is_dir():
        raise ValueError("run_root must be an existing directory")
    out = no_symlink_chain(destination)
    if out == root or root in out.parents:
        raise ValueError("metadata staging must be outside the source run")
    if selected is None:
        names = []
        for path in root.rglob("*"):
            relative = path.relative_to(root).as_posix()
            if metadata_name(relative) and (path.is_file() or path.is_symlink()):
                names.append(relative)
    else:
        names = list(selected)
    if not names or len(names) > MAX_METADATA_FILES or len(set(names)) != len(names):
        raise ValueError("select a nonempty unique bounded metadata file list")
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("case-colliding metadata paths")
    payload = {}
    for name in sorted(names):
        if not metadata_name(name):
            raise ValueError("requested file is not approved metadata")
        data = _read_regular(root / name, MAX_METADATA_FILE)
        payload[name] = validate_metadata(data, name)
    if sum(map(len, payload.values())) > MAX_METADATA_TOTAL:
        raise ValueError("metadata transfer exceeds total size budget")
    manifest = {"schema_version": 1, "kind": "metadata-only", "files": {
        name: {"sha256": sha256_bytes(data), "bytes": len(data)} for name, data in payload.items()}}
    out.mkdir(parents=True, exist_ok=False)
    for name, data in payload.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)
    with (out / COLLECTION_MANIFEST).open("xb") as handle:
        handle.write(json_bytes(manifest))
    return manifest


def read_collection_manifest(path):
    manifest = json.loads(_read_regular(Path(path), 256 * 1024))
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "metadata-only":
        raise ValueError("unsupported metadata manifest")
    records = manifest.get("files")
    if not isinstance(records, dict) or not 0 < len(records) <= MAX_METADATA_FILES:
        raise ValueError("invalid metadata manifest file count")
    if len({name.casefold() for name in records}) != len(records):
        raise ValueError("case-colliding metadata paths")
    total = 0
    for name, record in records.items():
        if not metadata_name(name) or not isinstance(record, dict) or set(record) != {"bytes", "sha256"}:
            raise ValueError("remote manifest requests a disallowed file")
        if type(record["bytes"]) is not int or not 0 <= record["bytes"] <= MAX_METADATA_FILE:
            raise ValueError("invalid metadata size")
        if not isinstance(record["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"]):
            raise ValueError("metadata requires SHA256")
        total += record["bytes"]
    if total > MAX_METADATA_TOTAL:
        raise ValueError("metadata manifest exceeds transfer budget")
    return manifest


def verify_collection(directory):
    root = no_symlink_chain(directory)
    manifest = read_collection_manifest(root / COLLECTION_MANIFEST)
    for name, record in manifest["files"].items():
        data = _read_regular(root / name, MAX_METADATA_FILE)
        validate_metadata(data, name)
        if len(data) != record["bytes"] or sha256_bytes(data) != record["sha256"]:
            raise ValueError("collected metadata integrity mismatch")
    return manifest


def collect_staged(source, destination):
    """Portable local transport contract, also usable after reviewed SSH copies."""
    source = no_symlink_chain(source)
    manifest = verify_collection(source)
    target = no_symlink_chain(destination)
    target.mkdir(parents=True, exist_ok=False)
    for name in [*manifest["files"], COLLECTION_MANIFEST]:
        out = target / name
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as handle:
            handle.write(_read_regular(source / name, MAX_METADATA_FILE))
    verify_collection(target)
    return manifest
