"""Analytic payload checks, not measured hardware-fit tests."""
import importlib.util
import json
from pathlib import Path

import pytest


_SPEC = importlib.util.spec_from_file_location(
    "estimate_memory", Path(__file__).resolve().parents[1] / "scripts" / "estimate_memory.py"
)
estimate_memory = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(estimate_memory)


def estimate(trainable=1_000_000_000, frozen=0, **changes):
    assumptions = dict(estimate_memory.STATE_LAYOUTS["fp32-adamw-autocast"])
    assumptions.update(trainable_parameters=trainable, frozen_parameters=frozen,
                       frozen_parameter_dtype="fp32")
    assumptions.update(changes)
    return estimate_memory.estimate_static_memory(**assumptions)


def test_autocast_does_not_halve_fp32_parameters_or_adam_state():
    report = estimate()
    assert report["payload_bytes"] == {
        "trainable_weights": 4_000_000_000, "gradients": 4_000_000_000,
        "optimizer_state": 8_000_000_000, "master_weights": 0, "frozen_weights": 0,
    }
    assert report["static_tensor_payload_gib"] == pytest.approx(14.901161193847656)
    assert report["measured"] is False
    assert report["peak_device_bytes"] is None and report["fits_device"] is None
    assert "autocast weight cache" in " ".join(report["excluded"])


def test_independent_target_weights_count_without_optimizer_and_gradient():
    report = estimate(trainable=500_000_000, frozen=500_000_000)
    assert report["unique_resident_parameters"] == 1_000_000_000
    assert report["payload_bytes"]["frozen_weights"] == 2_000_000_000
    assert report["payload_bytes"]["optimizer_state"] == 4_000_000_000
    assert report["static_tensor_payload_bytes"] == 10_000_000_000


def test_explicit_master_copy_is_not_free():
    report = estimate_memory.estimate_static_memory(
        trainable_parameters=1_000, frozen_parameters=0, frozen_parameter_dtype="bf16",
        **estimate_memory.STATE_LAYOUTS["bf16-adamw-fp32-master"],
    )
    assert report["payload_bytes"]["master_weights"] == 4_000
    assert report["static_tensor_payload_bytes"] == 16_000


def test_weights_only_residency_has_no_optimizer_payload():
    report = estimate(trainable=0, frozen=1_000_000_000, frozen_parameter_dtype="bf16")
    assert report["static_tensor_payload_bytes"] == 2_000_000_000
    assert report["payload_bytes"]["gradients"] == 0


@pytest.mark.parametrize("field", ["trainable_parameters", "frozen_parameters", "optimizer_state_tensors"])
@pytest.mark.parametrize("invalid", [-1, 1.5, True, float("nan"), "1000"])
def test_invalid_counts_cannot_be_reported_as_memory(field, invalid):
    with pytest.raises(ValueError, match="nonnegative integer"):
        estimate(**{field: invalid})


@pytest.mark.parametrize("field", ["parameter_dtype", "gradient_dtype", "optimizer_state_dtype",
                                  "master_weight_dtype", "frozen_parameter_dtype"])
def test_unknown_dtype_is_rejected(field):
    with pytest.raises(ValueError, match=field):
        estimate(**{field: "automatic"})


def test_cli_requires_explicit_state_layout_and_reports_unmeasured(capsys):
    with pytest.raises(SystemExit):
        estimate_memory.main(["--trainable-parameters", "1000"])
    estimate_memory.main(["--trainable-parameters", "1000", "--state-layout", "fp32-adamw-autocast"])
    report = json.loads(capsys.readouterr().out)
    assert report["parameter_count_source"] == "caller_supplied"
    assert report["static_tensor_payload_bytes"] == 16_000
    assert report["peak_device_bytes"] is None
