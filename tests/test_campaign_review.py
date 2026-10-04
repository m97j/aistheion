"""Synthetic gate unit tests, never GPU measurements or campaign evidence.

The hypothetical public-data CUDA profile below exercises validation only. It
does not establish throughput, cost feasibility, scientific results, or approval
to rent hardware. No GPU, network request, training, or paid job is used here.
"""
from copy import deepcopy

import pytest

from aistheion.campaign import assess_campaign
from aistheion.engine import digest_json


def seal_profile(profile):
    """Keep the synthetic hash valid so numerical checks are tested directly."""
    profile["profile_hash"] = digest_json(
        {key: value for key, value in profile.items() if key != "profile_hash"}
    )


@pytest.fixture
def hypothetical_campaign():
    contract = {
        "model": {"temporal": "hybrid", "width": 64},
        "dataset_hash": "synthetic-dataset-hash-for-unit-test-only",
        "context_length": 16,
        "batch_size": 8,
        "normalize": False,
        "precision": "bf16",
        "device": "cuda:0",
        "runtime": {"device": "cuda:0", "device_name": "SYNTHETIC GPU A"},
    }
    profile = {
        "synthetic_gate_unit_test": True,
        "status": "run-complete",
        "scope": "single-process-eager",
        "evidence_tier": "public_data",
        "runtime": deepcopy(contract["runtime"]),
        "contract": contract,
        "mean_step_seconds": 1.0,
        "measured_steps": 30,
        "unique_total_parameters": 1_000_000,
    }
    seal_profile(profile)
    job = {
        "job_id": "synthetic-job",
        "profile_id": "synthetic-profile",
        "execution_contract": deepcopy(contract),
        "model": deepcopy(contract["model"]),
        "dataset_hash": contract["dataset_hash"],
        "rate_krw_per_gpu_hour": 1_000,
        "optimizer_steps": 3_600,
        "gpus": 1,
        "overhead_hours": 0.0,
        "month_index": 0,
        "price_source": "synthetic gate unit test; no vendor quote",
        "price_checked_at": "2026-09-09",
    }
    campaign = {
        "factorial_count": 1,
        "shared_ceiling_krw_by_month": [250_000] * 4,
        "other_projects_reserved_krw_by_month": [100_000] * 4,
        "evaluation_and_retry_budget_included": True,
        "jobs": [job],
    }
    return campaign, {"synthetic-profile": profile}


def assert_blocked(case, reason):
    result = assess_campaign(*case)
    assert result["status"] == "not-frozen"
    assert any(reason in item for item in result["blocking_reasons"]), result
    assert "does not authorize" in result["authorization"]


def test_hypothetical_valid_profile_is_only_ready_for_review(hypothetical_campaign):
    result = assess_campaign(*hypothetical_campaign)
    assert result["status"] == "ready-for-review"
    assert result["blocking_reasons"] == []
    assert result["project_estimated_krw_by_month"] == [1_000, 0, 0, 0]
    assert result["shared_ceiling_krw_by_month"] == [250_000] * 4
    assert result["estimated_job_costs"] == [
        {"job_id": "synthetic-job", "wall_hours": 1.0, "cost_krw": 1_000.0}
    ]
    assert "does not authorize rental, payment or training launch" == result["authorization"]


@pytest.mark.parametrize("field", [
    "rate_krw_per_gpu_hour", "optimizer_steps", "gpus", "overhead_hours", "month_index",
])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"), True, False])
def test_nonfinite_and_boolean_costs_fail_closed(hypothetical_campaign, field, invalid):
    hypothetical_campaign[0]["jobs"][0][field] = invalid
    assert_blocked(hypothetical_campaign, "finite costs and integer")


@pytest.mark.parametrize("field", ["optimizer_steps", "gpus", "month_index"])
@pytest.mark.parametrize("invalid", [1.5, 1.0, "1"])
def test_integer_fields_reject_noninteger_types(hypothetical_campaign, field, invalid):
    hypothetical_campaign[0]["jobs"][0][field] = invalid
    assert_blocked(hypothetical_campaign, "finite costs and integer")


@pytest.mark.parametrize("invalid", [True, False, 0, -1])
def test_invalid_step_duration_is_not_measurement(hypothetical_campaign, invalid):
    profile = hypothetical_campaign[1]["synthetic-profile"]
    profile["mean_step_seconds"] = invalid
    seal_profile(profile)
    assert_blocked(hypothetical_campaign, "invalid measured step duration")


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_profile_is_rejected_at_canonical_hash_boundary(hypothetical_campaign, invalid):
    profile = hypothetical_campaign[1]["synthetic-profile"]
    profile["mean_step_seconds"] = invalid
    # No valid canonical profile hash can exist for these non-JSON numbers.
    # A direct caller must receive an error, never a ready-for-review result.
    with pytest.raises(ValueError, match="JSON compliant"):
        assess_campaign(*hypothetical_campaign)


@pytest.mark.parametrize("field,value", [
    ("precision", "fp32"), ("context_length", 32), ("batch_size", 16),
    ("device", "cuda:1"), ("normalize", True),
    ("runtime", {"device": "cuda:0", "device_name": "SYNTHETIC GPU B"}),
])
def test_changed_execution_contract_requires_new_profile(hypothetical_campaign, field, value):
    hypothetical_campaign[0]["jobs"][0]["execution_contract"][field] = value
    assert_blocked(hypothetical_campaign, "exact measured execution contract required")


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"), True, False, -1])
def test_invalid_shared_reservation_fails_closed(hypothetical_campaign, invalid):
    hypothetical_campaign[0]["other_projects_reserved_krw_by_month"][2] = invalid
    assert_blocked(hypothetical_campaign, "four nonnegative shared reservations required")


@pytest.mark.parametrize("reserved", [None, [], [0, 0, 0], [0, 0, 0, 0, 0]])
def test_four_month_shared_reservation_required(hypothetical_campaign, reserved):
    hypothetical_campaign[0]["other_projects_reserved_krw_by_month"] = reserved
    assert_blocked(hypothetical_campaign, "reservation")


def test_missing_shared_ceiling_fails_closed(hypothetical_campaign):
    del hypothetical_campaign[0]["shared_ceiling_krw_by_month"]
    assert_blocked(hypothetical_campaign, "shared_ceiling_krw_by_month requires")
    assert assess_campaign(*hypothetical_campaign)["shared_ceiling_krw_by_month"] is None


@pytest.mark.parametrize("ceilings", [
    None, [], [1, 1, 1], [1, 1, 1, 1, 1], 250_000, True,
    "250000", {"0": 250_000, "1": 250_000, "2": 250_000, "3": 250_000},
])
def test_malformed_shared_ceiling_fails_closed(hypothetical_campaign, ceilings):
    hypothetical_campaign[0]["shared_ceiling_krw_by_month"] = ceilings
    assert_blocked(hypothetical_campaign, "four positive finite shared monthly ceilings")
    assert assess_campaign(*hypothetical_campaign)["shared_ceiling_krw_by_month"] is None


@pytest.mark.parametrize("invalid", [
    float("nan"), float("inf"), -float("inf"), True, False, 0, -1, "250000", None,
])
def test_invalid_shared_ceiling_entry_fails_closed(hypothetical_campaign, invalid):
    hypothetical_campaign[0]["shared_ceiling_krw_by_month"][2] = invalid
    assert_blocked(hypothetical_campaign, "four positive finite shared monthly ceilings")


@pytest.mark.parametrize("month", range(4))
def test_shared_cap_accepts_boundary_and_rejects_one_krw_excess(hypothetical_campaign, month):
    campaign, profiles = hypothetical_campaign
    campaign["jobs"][0]["month_index"] = month
    # Unequal ceilings verify that each month uses its own configured allowance.
    campaign["shared_ceiling_krw_by_month"] = [200_000, 250_000, 300_000, 350_000]
    ceiling = campaign["shared_ceiling_krw_by_month"][month]
    campaign["other_projects_reserved_krw_by_month"][month] = ceiling - 1_000
    result = assess_campaign(campaign, profiles)
    assert result["status"] == "ready-for-review"
    assert result["shared_ceiling_krw_by_month"] == campaign["shared_ceiling_krw_by_month"]
    campaign["other_projects_reserved_krw_by_month"][month] += 1
    assert_blocked(hypothetical_campaign, f"month {month}: shared {ceiling:g} KRW cap exceeded")


def test_multiple_jobs_share_one_monthly_cap(hypothetical_campaign):
    campaign, _ = hypothetical_campaign
    second = deepcopy(campaign["jobs"][0])
    second["job_id"] = "synthetic-second-job"
    campaign["jobs"].append(second)
    campaign["other_projects_reserved_krw_by_month"][0] = 248_001
    assert_blocked(hypothetical_campaign, "shared 250000 KRW cap exceeded")


@pytest.mark.parametrize("field,value,reason", [
    ("measured_steps", 29, "fewer than 30"),
    ("measured_steps", 30.0, "fewer than 30"),
    ("measured_steps", True, "fewer than 30"),
    ("unique_total_parameters", True, "unique total exceeds 1B"),
    ("unique_total_parameters", 1_000_000_001, "unique total exceeds 1B"),
    ("evidence_tier", "fixture", "public-data throughput not measured"),
    ("runtime", {"device": "cpu"}, "CPU profile cannot price GPU training"),
])
def test_unsupported_evidence_cannot_be_promoted(hypothetical_campaign, field, value, reason):
    profile = hypothetical_campaign[1]["synthetic-profile"]
    profile[field] = value
    seal_profile(profile)
    assert_blocked(hypothetical_campaign, reason)
