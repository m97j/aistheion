"""Reproducible public-code bundles and defensive, exclusive extraction.

This module deliberately uses only the standard library so the exact local
extractor can be sent as a reviewed bootstrap before installing any package.
"""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import time
import uuid


MAX_FILE_BYTES = 4 * 1024 * 1024
MAX_BUNDLE_BYTES = 64 * 1024 * 1024
MAX_FILES = 2000
ROOTS = {"src": {".py"}, "scripts": {".py", ".sh", ".ps1"},
         "configs": {".yaml", ".yml", ".json"}, "requirements": {".txt", ".lock"}}
TOP_FILES = {"pyproject.toml", "LICENSE"}
BLOCKED_PARTS = {"work", ".git", "__pycache__", ".venv", "venv",
                 "node_modules", "artifacts", "evidence", "runs", "checkpoints", "outputs", "wandb",
                 "secrets", ".secrets", "credentials", "dist", "build"}
WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".pkl", ".pickle",
                   ".npz", ".npy", ".h5", ".hdf5", ".zip", ".tar", ".gz", ".7z"}
MANIFEST_NAME = "BUNDLE_MANIFEST.json"
SECRET_LITERAL = re.compile(
    r"(?:-----BEGIN [A-Z ]*PRIVATE KEY-----|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|"
    r"(?i:authorization\s*[:=]\s*[\"']?Bearer\s+\S+)|"
    r"(?i:[\"']?(?:api_key|access_token|password|hf_token|wandb_api_key)[\"']?\s*[:=]\s*[\"'])"
    r"(?![\"']|(?:HF_TOKEN|WANDB_API_KEY|REPLACE|YOUR_|\$\{|<))[^\"'\r\n]{4,}[\"'])"
)
UNQUOTED_SECRET = re.compile(
    r"(?i:\b(?:HF_TOKEN|WANDB_API_KEY|api_key|access_token|password)\s*[:=]\s*)"
    r"(?!os\.|REPLACE|YOUR_)[A-Za-z0-9_+/=.-]{8,}"
)


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def safe_relative(name):
    if (not isinstance(name, str) or not name or "\\" in name or ":" in name
            or any(ord(ch) < 32 for ch in name) or PurePosixPath(name).is_absolute()
            or any(part in {"", ".", ".."} for part in name.split("/"))):
        raise ValueError("path must be a traversal-free relative POSIX path")
    if any(part.endswith((" ", ".")) for part in name.split("/")):
        raise ValueError("ambiguous filesystem path")
    devices = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if any(part.split(".")[0].upper() in devices for part in name.split("/")):
        raise ValueError("reserved filesystem device name")
    return name


def no_symlink_chain(path):
    path = Path(path).absolute()
    for item in (path, *path.parents):
        if item.is_symlink() or (hasattr(item, "is_junction") and item.is_junction()):
            raise ValueError("symlink/junction paths are not allowed")
    return path


def allowed_source(name):
    name = safe_relative(name)
    parts = name.split("/")
    if any(part.lower() in BLOCKED_PARTS or part.startswith(".") for part in parts):
        return False
    if any(part.startswith("_") for part in parts[:-1]):  # underscore-prefixed folders hold private working files
        return False
    leaf = PurePosixPath(name)
    if leaf.suffix.lower() in WEIGHT_SUFFIXES or leaf.stem.lower() in {"secret", "secrets", "credentials", "token", "id_rsa", "id_ed25519"}:
        return False
    return name in TOP_FILES or (len(parts) > 1 and parts[0] in ROOTS and leaf.suffix.lower() in ROOTS[parts[0]])


def validate_text(data, name):
    if b"\x00" in data:
        raise ValueError(f"binary content is not permitted: {name}")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"non-UTF8 source/metadata: {name}") from exc
    if SECRET_LITERAL.search(text) or UNQUOTED_SECRET.search(text):
        raise ValueError(f"credential-like content in {name}; remove it before bundling")
    return text


def _read_regular(path, limit=MAX_FILE_BYTES):
    no_symlink_chain(path)
    metadata = path.stat()
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > limit:
        raise ValueError("nonregular or oversized input file")
    data = path.read_bytes()
    if len(data) > limit:
        raise ValueError("input grew beyond size limit")
    return data


def _job_payload(job, names):
    if job is None:
        return None
    if not isinstance(job, dict) or set(job) != {"job_id", "entrypoint", "overrides"}:
        raise ValueError("job requires exactly job_id, entrypoint, overrides; no environment or shell command")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", job["job_id"]):
        raise ValueError("invalid job_id")
    entrypoint = safe_relative(job["entrypoint"])
    if not entrypoint.startswith("scripts/") or not entrypoint.endswith(".py") or entrypoint not in names:
        raise ValueError("job entrypoint must be a bundled Python script")
    if not isinstance(job["overrides"], list) or not all(isinstance(v, str) for v in job["overrides"]):
        raise ValueError("job overrides must be string arguments")
    for value in job["overrides"]:
        if "\n" in value or "\r" in value or "\x00" in value:
            raise ValueError("job arguments cannot contain controls")
        if re.search(r"(?i)(?:token|password|secret|api_key)\s*=", value):
            raise ValueError("credentials must be provided on the remote host, not job arguments")
        if re.search(r"[A-Za-z]:[\\/]|/Users/|/home/[^/]+/\.config/", value):
            raise ValueError("local personal paths cannot enter a remote job")
    result = json_bytes(job)
    validate_text(result, "job.json")
    return result


def create_bundle(repo_root, output_dir, *, job=None):
    """Read only allowed public inputs; create a fresh deterministic tar and receipt."""
    root = no_symlink_chain(repo_root)
    if not root.is_dir():
        raise ValueError("repository root must exist")
    payload = {}
    for directory in sorted(ROOTS):
        base = root / directory
        if not base.exists():
            continue
        no_symlink_chain(base)
        for current, directories, files in os.walk(base, followlinks=False):
            kept = []
            for name in sorted(directories):
                child = Path(current) / name
                if name.lower() in BLOCKED_PARTS or name.startswith("."):
                    continue
                no_symlink_chain(child)
                kept.append(name)
            directories[:] = kept
            for name in sorted(files):
                path = Path(current) / name
                relative = path.relative_to(root).as_posix()
                if allowed_source(relative):
                    data = _read_regular(path)
                    validate_text(data, relative)
                    payload[relative] = data
    for name in sorted(TOP_FILES):
        path = root / name
        if path.exists():
            data = _read_regular(path)
            validate_text(data, name)
            payload[name] = data
    if "pyproject.toml" not in payload or not any(name.startswith("src/") for name in payload):
        raise ValueError("bundle requires pyproject.toml and source files")
    job_data = _job_payload(job, payload)
    if job_data is not None:
        payload["job.json"] = job_data
    if len(payload) > MAX_FILES or sum(map(len, payload.values())) > MAX_BUNDLE_BYTES:
        raise ValueError("source bundle exceeds bounded transport size")
    if len({name.casefold() for name in payload}) != len(payload):
        raise ValueError("case-colliding source paths")
    manifest = {"schema_version": 1, "kind": "source", "files": {
        name: {"sha256": sha256_bytes(data), "bytes": len(data)} for name, data in sorted(payload.items())}}
    payload[MANIFEST_NAME] = json_bytes(manifest)
    out = no_symlink_chain(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    archive = out / "source.tar"
    with archive.open("xb") as handle, tarfile.open(fileobj=handle, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in sorted(payload.items()):
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode, entry.mtime = len(data), 0o444, 0
            entry.uid = entry.gid = 0
            entry.uname = entry.gname = ""
            tar.addfile(entry, io.BytesIO(data))
    receipt = {"schema_version": 1, "archive": "source.tar", "archive_sha256": sha256_bytes(archive.read_bytes()),
               "manifest_sha256": sha256_bytes(payload[MANIFEST_NAME]), "file_count": len(manifest["files"]),
               "source_bytes": sum(info["bytes"] for info in manifest["files"].values()),
               "job_id": job["job_id"] if job else None}
    (out / "bundle_receipt.json").write_bytes(json_bytes(receipt))
    (out / "manifest.json").write_bytes(payload[MANIFEST_NAME])
    return receipt


def verify_bundle(archive, expected_sha256):
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("full archive SHA256 is required")
    raw = _read_regular(Path(archive), MAX_BUNDLE_BYTES + MAX_FILES * 1024 + 10240)
    if sha256_bytes(raw) != expected_sha256:
        raise ValueError("archive SHA256 mismatch")
    payload = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tar:
        for entry in tar:
            name = safe_relative(entry.name)
            if (not entry.isfile() or entry.type != tarfile.REGTYPE or entry.pax_headers
                    or name.casefold() in {key.casefold() for key in payload}):
                raise ValueError("archive contains links, special entries, duplicate paths or extensions")
            if name not in {MANIFEST_NAME, "job.json"} and not allowed_source(name):
                raise ValueError("archive entry outside source allowlist")
            if entry.size > MAX_FILE_BYTES or entry.size < 0 or len(payload) >= MAX_FILES + 1:
                raise ValueError("oversized archive member")
            content = tar.extractfile(entry)
            data = content.read(MAX_FILE_BYTES + 1)
            if len(data) != entry.size:
                raise ValueError("truncated or oversized archive member")
            validate_text(data, name)
            payload[name] = data
            if sum(map(len, payload.values())) > MAX_BUNDLE_BYTES:
                raise ValueError("archive expands beyond size limit")
    if MANIFEST_NAME not in payload:
        raise ValueError("missing bundle manifest")
    manifest = json.loads(payload[MANIFEST_NAME])
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "source":
        raise ValueError("unsupported bundle manifest")
    if set(manifest.get("files", {})) != set(payload) - {MANIFEST_NAME}:
        raise ValueError("manifest file allowlist differs from archive")
    for name, record in manifest["files"].items():
        if record != {"sha256": sha256_bytes(payload[name]), "bytes": len(payload[name])}:
            raise ValueError("bundle payload integrity mismatch")
    if "job.json" in payload:
        _job_payload(json.loads(payload["job.json"]), payload)
    return manifest, payload


def extract_bundle(archive, destination, expected_sha256):
    """Verify every member before writing any file; never call extractall."""
    manifest, payload = verify_bundle(archive, expected_sha256)
    target = no_symlink_chain(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.parent / ("." + target.name + ".extract.lock")
    with lock.open("xb"):
        pass
    try:
        if target.exists():
            raise FileExistsError(target)
        partial = target.parent / ("." + target.name + "." + uuid.uuid4().hex + ".partial")
        partial.mkdir()
        for name, data in sorted(payload.items()):
            output = partial / name
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as handle:
                handle.write(data)
            output.chmod(0o444)
        # Read-only inputs are an operational guard; root can bypass Unix modes.
        for directory in sorted((p for p in partial.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            directory.chmod(0o555)
        partial.chmod(0o555)
        for attempt in range(5):
            if target.exists():
                raise FileExistsError(target)
            try:
                partial.rename(target)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 4:
                    raise
                time.sleep(.05 * (attempt + 1))
        return {"schema_version": 1, "archive_sha256": expected_sha256,
                "file_count": len(manifest["files"]), "state": "source-verified-not-launched"}
    finally:
        lock.unlink()


def verify_extracted(source_dir):
    root = no_symlink_chain(source_dir)
    manifest = json.loads(_read_regular(root / MANIFEST_NAME))
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "source":
        raise ValueError("unsupported extracted source manifest")
    actual = set()
    for path in root.rglob("*"):
        no_symlink_chain(path)
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != set(manifest.get("files", {})) | {MANIFEST_NAME}:
        raise ValueError("extracted job gained or lost files")
    for name, record in manifest["files"].items():
        safe_relative(name)
        if name != "job.json" and not allowed_source(name):
            raise ValueError("source manifest contains a disallowed file")
        data = _read_regular(root / name)
        if record != {"sha256": sha256_bytes(data), "bytes": len(data)}:
            raise ValueError("extracted job source/config changed")
    return manifest
