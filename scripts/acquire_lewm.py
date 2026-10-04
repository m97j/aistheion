"""Explicit acquisition of the pinned public LeWM HDF5 recipe and optional data.

Network access happens only when this CLI is invoked. No installation or training.
Default: download only 12 SHA-pinned recipe files. --download-data additionally
fetches the public archive anonymously, verifies it and streams one HDF5 output.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import urllib.request
import uuid

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import lewm_fidelity as fidelity

BLOCK = 1 << 20
PROGRESS_BYTES = 256 << 20
DATA_FREE_BYTES = 70 << 30
MAX_SOURCE_BYTES = 2 << 20
HDF5_NAME = "pusht_expert_train.h5"


class Progress:
    """A newly owned metadata file; atomically replace only our own updates."""
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.data = {"schema_version": 1, "status": "created", "events": [],
                     "scientific_reproduction_complete": False, "training_executed": False}
        with path.open("x", encoding="utf-8") as stream:
            json.dump(self.data, stream)
        self.emit("created")

    def emit(self, status: str, **fields):
        event = {"utc": datetime.now(timezone.utc).isoformat(), "status": status, **fields}
        self.data["status"] = status
        self.data["events"].append(event)
        temporary = self.path.with_name(self.path.name + "." + uuid.uuid4().hex + ".partial")
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(self.data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, self.path)
        print(json.dumps(event), flush=True)


def existing_parent(path: Path) -> Path:
    while not path.exists():
        if path == path.parent:
            raise ValueError("cannot find existing filesystem parent")
        path = path.parent
    return path


def preflight(root: Path, metadata: Path, download_data: bool, reference_check: bool = False) -> dict:
    if root.exists() or root.is_symlink():
        raise FileExistsError("output root must be new")
    if metadata.exists() or metadata.is_symlink():
        raise FileExistsError("metadata file must be new")
    if metadata.resolve().is_relative_to(root.resolve()):
        raise ValueError("metadata must be outside the acquisition root")
    free = shutil.disk_usage(existing_parent(root.parent)).free
    required = DATA_FREE_BYTES if download_data else MAX_SOURCE_BYTES * 12
    if free < required:
        raise ValueError("insufficient free disk space for the requested acquisition")
    required_modules = set()
    if download_data:
        # The pinned author pixels use HDF5 Blosc, independently of outer Zstd.
        required_modules.update(("huggingface_hub", "zstandard", "h5py", "numpy", "hdf5plugin"))
    if reference_check:
        required_modules.update(("torch", "einops", "numpy"))
    if required_modules:
        missing = [name for name in sorted(required_modules)
                   if importlib.util.find_spec(name) is None]
        if missing:
            raise ValueError("missing acquisition dependencies: " + ", ".join(missing))
    return {"free_bytes": free, "required_free_bytes": required}


def publish_without_replace(partial: Path, destination: Path):
    """Publish a completed owned file without overwriting a concurrent file."""
    if partial.parent.resolve() != destination.parent.resolve():
        raise ValueError("publication must stay within one owned directory")
    os.link(partial, destination)  # FileExistsError preserves any existing destination.
    partial.unlink()  # Remove only our completed temporary hard link.


def checked_relative_name(name: str) -> PurePosixPath:
    relative = PurePosixPath(name)
    if (not name or name.startswith(("/", "\\")) or ".." in relative.parts or
            ":" in name or "\\" in name):
        raise ValueError("unsafe archive/source member path")
    return relative


def acquire_source(root: Path, progress: Progress, *, opener=None) -> dict:
    opener = opener or urllib.request.urlopen
    root.mkdir(parents=True, exist_ok=False)
    records = []
    for relative, expected in fidelity.SOURCE_HASHES["hdf5"].items():
        checked_relative_name(relative)
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.resolve().is_relative_to(root.resolve()):
            raise ValueError("source destination escaped owned root")
        partial = destination.with_name(destination.name + ".partial")
        url = ("https://raw.githubusercontent.com/lucas-maes/le-wm/" +
               fidelity.PINS["hdf5"] + "/" + relative)
        request = urllib.request.Request(url, headers={"User-Agent": "LeWM-fidelity-acquisition"})
        h, total = hashlib.sha256(), 0
        with opener(request, timeout=30) as response, partial.open("xb") as stream:
            while True:
                block = response.read(min(BLOCK, MAX_SOURCE_BYTES - total + 1))
                if not block:
                    break
                total += len(block)
                if total > MAX_SOURCE_BYTES:
                    raise ValueError("source file exceeds bounded download size")
                h.update(block)
                stream.write(block)
        if h.hexdigest() != expected:
            raise ValueError("pinned source SHA256 mismatch: " + relative)
        publish_without_replace(partial, destination)
        records.append({"path": relative, "bytes": total, "sha256": h.hexdigest()})
        progress.emit("source_file_verified", path=relative, bytes=total, sha256=h.hexdigest())
    audit = fidelity.audit_source(root, "hdf5")
    if not audit["verified_recipe_files"]:
        raise ValueError("completed minimal source failed fidelity audit")
    return {"scope": "12 pinned PushT recipe files, not the full upstream repository/assets",
            "commit": fidelity.PINS["hdf5"], "files": records, "audit": audit,
            "full_executable_environment_verified": False}


def verify_archive(path: Path, progress: Progress) -> dict:
    if path.stat().st_size != fidelity.DATASET_COMPRESSED_BYTES:
        raise ValueError("compressed archive byte size does not match pinned source")
    h, total, next_event = hashlib.sha256(), 0, PROGRESS_BYTES
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            total += len(block)
            h.update(block)
            if total >= next_event:
                progress.emit("archive_hash_progress", bytes=total)
                next_event += PROGRESS_BYTES
    if h.hexdigest() != fidelity.DATASET_SHA256:
        raise ValueError("compressed archive SHA256 mismatch")
    with path.open("rb") as stream:
        header = fidelity.zstd_header(stream.read(32))
    if header["declared_frame_content_bytes"] != fidelity.DATASET_DECLARED_BYTES:
        raise ValueError("archive frame declares an unexpected decoded byte size")
    return {"filename": path.name, "bytes": total, "sha256": h.hexdigest(),
            "pinned_identity_verified": True, "header": header}


class LimitedReader:
    """Count decoded bytes, cap every read and reject expansion past the ceiling."""
    def __init__(self, stream, limit: int, callback=None):
        if limit < 1:
            raise ValueError("positive decoded byte ceiling required")
        self.stream, self.limit, self.callback = stream, limit, callback
        self.count, self.next_event = 0, PROGRESS_BYTES

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            raise ValueError("unbounded decoded reads are not allowed")
        block = self.stream.read(min(size, BLOCK, self.limit - self.count + 1))
        self.count += len(block)
        if self.count > self.limit:
            raise ValueError("decoded archive exceeds the byte ceiling")
        if self.callback and self.count >= self.next_event:
            self.callback(self.count)
            self.next_event += PROGRESS_BYTES
        return block


class PrefixReader:
    def __init__(self, prefix: bytes, remainder):
        self.prefix, self.remainder = io.BytesIO(prefix), remainder

    def read(self, size: int = -1):
        if size < 0:
            raise ValueError("unbounded payload reads are not allowed")
        size = min(size, BLOCK)
        prefix = self.prefix.read(size)
        return prefix + self.remainder.read(size - len(prefix))


def read_prefix(stream, size: int) -> bytes:
    output = bytearray()
    while len(output) < size:
        chunk = stream.read(size - len(output))
        if not chunk:
            break
        output.extend(chunk)
    return bytes(output)


def copy_hdf5(stream, partial: Path, limit: int) -> dict:
    prefix = read_prefix(stream, len(fidelity.HDF5_MAGIC))
    if prefix != fidelity.HDF5_MAGIC:
        raise ValueError("selected payload does not begin with an HDF5 signature")
    h, written = hashlib.sha256(), 0
    reader = PrefixReader(prefix, stream)
    with partial.open("xb") as output:
        while True:
            block = reader.read(BLOCK)
            if not block:
                break
            written += len(block)
            if written > limit:
                raise ValueError("HDF5 payload exceeds decoded byte ceiling")
            h.update(block)
            output.write(block)
    return {"bytes": written, "sha256": h.hexdigest(), "sha256_computed_during_write": True}


def extract_decoded_stream(stream, destination: Path, *, decoded_bytes: int,
                           callback=None) -> dict:
    """Stream raw HDF5 or tar into one fixed filename; no tar paths are extracted."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("HDF5 destination already exists")
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists() or partial.is_symlink():
        raise FileExistsError("HDF5 partial already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    reader = LimitedReader(stream, decoded_bytes, callback)
    prefix = read_prefix(reader, 512)
    kind = fidelity.payload_header(prefix)["kind"]
    prefixed = PrefixReader(prefix, reader)
    selected = None
    if kind == "hdf5":
        result = copy_hdf5(prefixed, partial, decoded_bytes)
    elif kind == "tar":
        # ignore_zeros traverses concatenated tar sections instead of silently
        # accepting a second HDF5 hidden after an earlier end-of-archive marker.
        with tarfile.open(fileobj=prefixed, mode="r|", ignore_zeros=True) as archive:
            for member in archive:
                checked_relative_name(member.name)
                if not member.isdir() and not member.isfile():
                    raise ValueError("tar links, devices and nonregular members are forbidden")
                if member.size < 0 or member.size > decoded_bytes:
                    raise ValueError("tar member exceeds byte ceiling")
                if member.isfile() and member.name.lower().endswith(".h5"):
                    if selected is not None:
                        raise ValueError("archive contains multiple HDF5 candidates")
                    selected = member.name
                    with archive.extractfile(member) as payload:
                        result = copy_hdf5(payload, partial, decoded_bytes)
                    if result["bytes"] != member.size:
                        raise ValueError("tar HDF5 size mismatch")
        if selected is None:
            raise ValueError("archive does not contain exactly one regular .h5 file")
    else:
        raise ValueError("decoded payload is neither raw HDF5 nor recognized tar")
    # Drain to decoder EOF so frame/checksum errors and appended bytes are seen.
    while reader.read(BLOCK):
        pass
    if reader.count != decoded_bytes:
        raise ValueError("actual decoded size differs from the pinned declared size")
    publish_without_replace(partial, destination)
    return {**result, "filename": destination.name, "container": kind,
            "selected_tar_member": selected, "decoded_stream_bytes": reader.count,
            "decoded_size_verified": True, "original_archive_preserved": True}


def acquire_dataset(root: Path, progress: Progress, *, downloader=None) -> dict:
    if downloader is None:
        from huggingface_hub import hf_hub_download
        downloader = hf_hub_download
    import zstandard
    download_dir = root / "downloads"
    download_dir.mkdir(parents=True, exist_ok=False)
    progress.emit("dataset_download_started", expected_bytes=fidelity.DATASET_COMPRESSED_BYTES)
    path = Path(downloader(repo_id="quentinll/lewm-pusht", repo_type="dataset",
                           revision=fidelity.DATASET_REVISION, filename=fidelity.DATASET_FILE,
                           local_dir=str(download_dir), token=False))
    if (not path.resolve().is_relative_to(download_dir.resolve()) or
            path.name != fidelity.DATASET_FILE or path.is_symlink()):
        raise ValueError("dataset downloader returned a path outside the owned download directory")
    archive = verify_archive(path, progress)
    progress.emit("dataset_archive_verified", bytes=archive["bytes"], sha256=archive["sha256"])
    destination = root / "data" / HDF5_NAME
    with path.open("rb") as compressed:
        with zstandard.ZstdDecompressor().stream_reader(compressed, read_across_frames=True) as decoded:
            output = extract_decoded_stream(
                decoded, destination, decoded_bytes=fidelity.DATASET_DECLARED_BYTES,
                callback=lambda count: progress.emit("decompression_progress", decoded_bytes=count))
    progress.emit("dataset_hdf5_written", bytes=output["bytes"], sha256=output["sha256"])
    audit = fidelity.audit_hdf5(destination, full_hash=False)
    if not audit["upstream_schema_valid"]:
        progress.data["hdf5_audit"] = audit
        raise ValueError("decoded HDF5 failed the bounded schema/sample audit")
    return {"repo_id": "quentinll/lewm-pusht", "revision": fidelity.DATASET_REVISION,
            "anonymous_download": True, "archive": archive, "hdf5": output, "audit": audit}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True, help="new owned acquisition directory")
    parser.add_argument("--metadata", type=Path, required=True, help="new JSON path outside output root")
    parser.add_argument("--download-data", action="store_true", help="explicitly acquire and decode the 13.1GB public archive")
    parser.add_argument("--reference-check", action="store_true", help="also run the pinned CPU SIGReg value/gradient check")
    args = parser.parse_args(argv)
    try:
        disk = preflight(args.output_root, args.metadata, args.download_data, args.reference_check)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    progress = Progress(args.metadata)
    progress.data["disk_preflight"] = disk
    progress.data["download_data_requested"] = args.download_data
    try:
        args.output_root.mkdir(parents=True, exist_ok=False)
        progress.emit("source_acquisition_started", commit=fidelity.PINS["hdf5"])
        source = args.output_root / "source"
        progress.data["source"] = acquire_source(source, progress)
        progress.emit("source_verified", files=len(progress.data["source"]["files"]))
        if args.download_data:
            progress.data["dataset"] = acquire_dataset(args.output_root, progress)
            progress.emit("data_audited")
        if args.reference_check:
            progress.data["reference_check"] = fidelity.compare_sigreg(source)
            if not progress.data["reference_check"]["passed"]:
                raise ValueError("pinned CPU SIGReg reference check failed")
            progress.emit("reference_checked")
        progress.data["commands"] = fidelity.prepare_commands(source, args.output_root / "data")
        progress.emit("acquisition_complete", training_ready=False)
        return 0
    except Exception as exc:
        # Do not copy signed URLs, authentication headers or dependency tracebacks
        # into metadata. Owned partials and original files remain for inspection.
        progress.data["failure"] = {"type": type(exc).__name__, "stage": progress.data["status"],
                                    "partial_files_preserved": True}
        if isinstance(exc, ValueError):
            progress.data["failure"]["reason"] = str(exc)
        progress.emit("failed", error_type=type(exc).__name__)
        return 2


if __name__ == "__main__":
    sys.exit(main())
