"""Acquisition tests use only local bytes and mocked network/decompression clients."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "acquire_lewm_script", Path(__file__).parents[1] / "scripts" / "acquire_lewm.py")
acquire = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(acquire)


@pytest.fixture(autouse=True)
def forbid_real_network(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("tests must never access a network")
    monkeypatch.setattr(acquire.urllib.request, "urlopen", denied)


def raw_hdf_bytes():
    stream = io.BytesIO()
    with h5py.File(stream, "w") as source:
        source["ep_len"] = np.array([24, 24, 24], dtype=np.int64)
        source["ep_offset"] = np.array([0, 24, 48], dtype=np.int64)
        source["pixels"] = np.zeros((72, 8, 8, 3), dtype=np.uint8)
        for key, dim in (("action", 2), ("proprio", 2), ("state", 5)):
            source[key] = np.zeros((72, dim), dtype=np.float32)
    return stream.getvalue()


def tar_bytes(members):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name, data, kind in members:
            info = tarfile.TarInfo(name)
            info.type = kind
            if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                info.linkname = "outside"
                archive.addfile(info)
            else:
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    return stream.getvalue()


def test_raw_hdf_is_hashed_while_writing_and_published_once(tmp_path):
    payload = raw_hdf_bytes()
    destination = tmp_path / "data" / acquire.HDF5_NAME
    report = acquire.extract_decoded_stream(io.BytesIO(payload), destination, decoded_bytes=len(payload))
    assert report["container"] == "hdf5" and report["decoded_size_verified"]
    assert report["sha256_computed_during_write"]
    assert report["sha256"] == hashlib.sha256(payload).hexdigest()
    assert destination.read_bytes() == payload
    assert not destination.with_name(destination.name + ".partial").exists()


def test_safe_tar_uses_fixed_destination_without_extracting_other_members(tmp_path):
    hdf = raw_hdf_bytes()
    payload = tar_bytes([("README.txt", b"metadata", tarfile.REGTYPE),
                         ("nested/source-name.h5", hdf, tarfile.REGTYPE)])
    destination = tmp_path / acquire.HDF5_NAME
    report = acquire.extract_decoded_stream(io.BytesIO(payload), destination, decoded_bytes=len(payload))
    assert report["container"] == "tar"
    assert report["selected_tar_member"] == "nested/source-name.h5"
    assert destination.read_bytes() == hdf
    assert sorted(p.name for p in tmp_path.iterdir()) == [acquire.HDF5_NAME]


@pytest.mark.parametrize("name,kind", [
    ("../outside.h5", tarfile.REGTYPE),
    ("/outside.h5", tarfile.REGTYPE),
    ("C:/outside.h5", tarfile.REGTYPE),
    ("nested\\outside.h5", tarfile.REGTYPE),
    ("link.h5", tarfile.SYMTYPE),
    ("link.h5", tarfile.LNKTYPE),
    ("device.h5", tarfile.CHRTYPE),
])
def test_tar_traversal_links_and_devices_never_publish(tmp_path, name, kind):
    payload = tar_bytes([(name, raw_hdf_bytes(), kind)])
    destination = tmp_path / acquire.HDF5_NAME
    with pytest.raises(ValueError):
        acquire.extract_decoded_stream(io.BytesIO(payload), destination, decoded_bytes=len(payload))
    assert not destination.exists()


@pytest.mark.parametrize("concatenated", [False, True])
def test_multiple_hdf_candidates_rejected_even_after_tar_end_marker(tmp_path, concatenated):
    hdf = raw_hdf_bytes()
    one, two = ("a.h5", hdf, tarfile.REGTYPE), ("b.h5", hdf, tarfile.REGTYPE)
    payload = tar_bytes([one]) + tar_bytes([two]) if concatenated else tar_bytes([one, two])
    destination = tmp_path / acquire.HDF5_NAME
    with pytest.raises(ValueError, match="multiple HDF5"):
        acquire.extract_decoded_stream(io.BytesIO(payload), destination, decoded_bytes=len(payload))
    assert not destination.exists()
    assert destination.with_name(destination.name + ".partial").exists()


def test_tar_without_hdf_is_rejected(tmp_path):
    payload = tar_bytes([("README.txt", b"text", tarfile.REGTYPE)])
    with pytest.raises(ValueError, match="exactly one"):
        acquire.extract_decoded_stream(io.BytesIO(payload), tmp_path / acquire.HDF5_NAME,
                                       decoded_bytes=len(payload))


@pytest.mark.parametrize("difference", [-1, 1])
def test_decoded_size_mismatch_preserves_partial_without_publishing(tmp_path, difference):
    payload = raw_hdf_bytes()
    destination = tmp_path / acquire.HDF5_NAME
    with pytest.raises(ValueError):
        acquire.extract_decoded_stream(io.BytesIO(payload), destination,
                                       decoded_bytes=len(payload) + difference)
    assert not destination.exists()
    assert destination.with_name(destination.name + ".partial").exists()


def test_existing_hdf_is_preserved(tmp_path):
    destination = tmp_path / acquire.HDF5_NAME
    destination.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        acquire.extract_decoded_stream(io.BytesIO(raw_hdf_bytes()), destination, decoded_bytes=100)
    assert destination.read_bytes() == b"original"


def test_publish_race_never_overwrites_destination(tmp_path):
    partial, destination = tmp_path / "owned.partial", tmp_path / "existing.h5"
    partial.write_bytes(b"new")
    destination.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        acquire.publish_without_replace(partial, destination)
    assert partial.read_bytes() == b"new" and destination.read_bytes() == b"original"


def test_unbounded_reads_and_expansion_rejected():
    reader = acquire.LimitedReader(io.BytesIO(b"0123456789"), 4)
    with pytest.raises(ValueError, match="unbounded"):
        reader.read()
    with pytest.raises(ValueError, match="ceiling"):
        reader.read(10)


def test_source_is_pinned_minimal_and_hash_checked(tmp_path, monkeypatch):
    files = {"LICENSE": b"license", "train.py": b"original source"}
    monkeypatch.setitem(acquire.fidelity.SOURCE_HASHES, "hdf5",
                        {name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    calls = []
    def opener(request, timeout):
        calls.append(request.full_url)
        assert acquire.fidelity.PINS["hdf5"] in request.full_url
        return io.BytesIO(files[request.full_url.rsplit("/", 1)[-1]])
    progress = acquire.Progress(tmp_path / "metadata.json")
    result = acquire.acquire_source(tmp_path / "source", progress, opener=opener)
    assert len(calls) == 2 and result["audit"]["verified_recipe_files"]
    assert not result["full_executable_environment_verified"]
    assert not any("tar.gz" in url for url in calls)


def test_source_hash_failure_keeps_partial_and_does_not_publish(tmp_path, monkeypatch):
    monkeypatch.setitem(acquire.fidelity.SOURCE_HASHES, "hdf5", {"train.py": "0" * 64})
    progress = acquire.Progress(tmp_path / "metadata.json")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        acquire.acquire_source(tmp_path / "source", progress, opener=lambda *a, **k: io.BytesIO(b"changed"))
    assert not (tmp_path / "source/train.py").exists()
    assert (tmp_path / "source/train.py.partial").read_bytes() == b"changed"


def test_metadata_requires_new_file(tmp_path):
    path = tmp_path / "existing.json"
    path.write_text("original")
    with pytest.raises(FileExistsError):
        acquire.Progress(path)
    assert path.read_text() == "original"


def test_disk_preflight_happens_before_network_or_output_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(acquire.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    with pytest.raises(ValueError, match="disk space"):
        acquire.preflight(tmp_path / "new", tmp_path / "metadata.json", True)
    assert list(tmp_path.iterdir()) == []


def test_metadata_cannot_be_inside_acquisition_root(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        acquire.preflight(tmp_path / "new", tmp_path / "new/meta.json", False)


def test_default_cli_does_not_acquire_data_or_train(tmp_path, monkeypatch):
    monkeypatch.setattr(acquire.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 << 30))
    def source(root, progress):
        root.mkdir()
        return {"files": [], "audit": {"verified_recipe_files": True}}
    monkeypatch.setattr(acquire, "acquire_source", source)
    monkeypatch.setattr(acquire, "acquire_dataset", lambda *a, **k: pytest.fail("data must be explicit"))
    path = tmp_path / "meta.json"
    assert acquire.main(["--output-root", str(tmp_path / "new"), "--metadata", str(path)]) == 0
    result = json.loads(path.read_text())
    assert result["status"] == "acquisition_complete"
    assert not result["training_executed"] and not result["scientific_reproduction_complete"]
    assert not result["download_data_requested"]


def test_anonymous_pinned_download_and_single_stream_decode(tmp_path, monkeypatch):
    payload = raw_hdf_bytes()
    archive = acquire.fidelity.ZSTD_MAGIC + b"\xa0" + len(payload).to_bytes(4, "little") + b"fixture"
    monkeypatch.setattr(acquire.fidelity, "DATASET_COMPRESSED_BYTES", len(archive))
    monkeypatch.setattr(acquire.fidelity, "DATASET_DECLARED_BYTES", len(payload))
    monkeypatch.setattr(acquire.fidelity, "DATASET_SHA256", hashlib.sha256(archive).hexdigest())
    decompressions = []
    class Decoder:
        def stream_reader(self, compressed, *, read_across_frames):
            assert read_across_frames is True
            decompressions.append(compressed.read())
            return io.BytesIO(payload)
    monkeypatch.setitem(sys.modules, "zstandard", SimpleNamespace(ZstdDecompressor=Decoder))
    def downloader(**kwargs):
        assert kwargs["token"] is False
        assert kwargs["repo_type"] == "dataset"
        assert kwargs["revision"] == acquire.fidelity.DATASET_REVISION
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.write_bytes(archive)
        return str(path)
    progress = acquire.Progress(tmp_path / "meta.json")
    result = acquire.acquire_dataset(tmp_path / "owned", progress, downloader=downloader)
    assert decompressions == [archive]
    assert result["archive"]["pinned_identity_verified"]
    assert result["audit"]["upstream_schema_valid"]
    assert result["hdf5"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert not result["audit"]["full_hash_computed"]
    assert (tmp_path / "owned/downloads" / acquire.fidelity.DATASET_FILE).read_bytes() == archive


def test_failure_metadata_preserves_stage_without_tracebacks(tmp_path, monkeypatch):
    monkeypatch.setattr(acquire.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 << 30))
    def fail(*args):
        raise RuntimeError("sensitive dependency traceback must not be copied")
    monkeypatch.setattr(acquire, "acquire_source", fail)
    path = tmp_path / "meta.json"
    assert acquire.main(["--output-root", str(tmp_path / "new"), "--metadata", str(path)]) == 2
    report = json.loads(path.read_text())
    assert report["failure"]["stage"] == "source_acquisition_started"
    assert report["failure"]["partial_files_preserved"]
    assert "sensitive" not in path.read_text()
