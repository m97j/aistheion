"""Offline guards for bounded upstream execution; no CUDA evidence is inferred."""
from pathlib import Path
import hashlib
import importlib.util
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/validate_lewm_upstream.py"
spec = importlib.util.spec_from_file_location("lewm_upstream_validation", SCRIPT)
upstream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upstream)


def arguments(tmp_path, **updates):
    values = dict(stop_after=48, batch_size=128, num_workers=0, max_seconds=1200,
                  scratch=tmp_path / "remote", metadata=tmp_path / "metadata.json", resume=None)
    values.update(updates)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("updates", [{"stop_after": 0}, {"stop_after": 129},
    {"batch_size": 1}, {"batch_size": 129}, {"num_workers": 7}, {"max_seconds": 3601}])
def test_rejects_unbounded_or_degenerate_execution(tmp_path, updates):
    with pytest.raises(ValueError):
        upstream.validate_arguments(arguments(tmp_path, **updates))


def test_retains_existing_results_and_separates_tensor_collection(tmp_path):
    target = tmp_path / "remote"
    with pytest.raises(ValueError, match="separate"):
        upstream.validate_arguments(arguments(tmp_path, metadata=target / "metrics.json"))
    target.mkdir()
    marker = target / "existing"
    marker.write_text("preserve")
    with pytest.raises(ValueError, match="new directory"):
        upstream.validate_arguments(arguments(tmp_path))
    assert marker.read_text() == "preserve"


def test_verified_source_copy_does_not_copy_unlisted_files(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    payload = b"# Known public source\n"
    (source / "train.py").write_bytes(payload)
    (source / "unlisted.txt").write_text("private")
    hashes = {"train.py": hashlib.sha256(payload).hexdigest()}
    monkeypatch.setattr(upstream.fidelity, "SOURCE_HASHES", {"hdf5": hashes})
    result = upstream.copy_verified_source(source, tmp_path / "copy")
    assert result["verified_recipe_files"]
    assert sorted(path.name for path in (tmp_path / "copy").iterdir()) == ["train.py"]
    (source / "train.py").write_text("changed")
    with pytest.raises(ValueError, match="pinned source"):
        upstream.copy_verified_source(source, tmp_path / "rejected")


def test_stop_bound_has_no_dependency_on_nominal_training_horizon():
    assert upstream.bounded_stop_reason(23, 48, 10, 1200) is None
    assert upstream.bounded_stop_reason(48, 48, 100, 1200) == "requested_optimizer_step"
    assert upstream.bounded_stop_reason(23, 48, 1201, 1200) == "wall_clock_bound"


def test_report_distinguishes_scheduler_metadata_from_manual_execution():
    scheduler = SimpleNamespace(last_epoch=12, warmup_steps=100, max_steps=10000,
                                get_last_lr=lambda: [0.000006])
    trainer = SimpleNamespace(lr_scheduler_configs=[SimpleNamespace(scheduler=scheduler, interval="epoch")])
    result = upstream.scheduler_record(trainer)[0]
    assert result["configured_interval"] == "epoch"
    assert result["actual_step_path"] == "SPT manual training_step steps each optimizer update"
    assert result["last_epoch"] == 12 and result["max_steps"] == 10000


def test_update_timing_partitions_full_interval_and_rejects_clock_corruption():
    result = upstream.update_timing(10.0, 10.25, 10.5, 10.625)
    assert result == {"interbatch_wait_transfer_and_trainer_seconds": 0.25,
                      "compute_and_instrumentation_seconds": 0.25,
                      "batch_end_metadata_seconds": 0.125,
                      "end_to_end_training_interval_seconds": 0.625}
    assert sum(value for key, value in result.items() if not key.startswith("end_to_end")) == 0.625
    with pytest.raises(ValueError, match="monotonic"):
        upstream.update_timing(10.0, 9.0, 11.0, 12.0)
    with pytest.raises(ValueError, match="finite"):
        upstream.update_timing(10.0, 11.0, float("inf"), float("inf"))
