"""Fail-closed campaign freeze checks, no spending or job submission."""
import math
from .engine import digest_json


def assess_campaign(campaign, profiles):
    """Review measured jobs against four explicitly supplied shared monthly caps."""
    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)
    problems = []
    ceilings = campaign.get("shared_ceiling_krw_by_month")
    valid_ceilings = (
        isinstance(ceilings, (list, tuple)) and len(ceilings) == 4
        and all(finite(value) and value > 0 for value in ceilings)
    )
    if not valid_ceilings:
        problems.append("shared_ceiling_krw_by_month requires four positive finite shared monthly ceilings")
    ids = [j["job_id"] for j in campaign.get("jobs", [])]
    if not ids:
        problems.append("no concrete jobs")
    if len(ids) != len(set(ids)):
        problems.append("duplicate job_id: shared parents must be charged once")
    if campaign.get("factorial_count") != 1:
        problems.append("select exactly one primary factorial")
    if not campaign.get("other_projects_reserved_krw_by_month"):
        problems.append("shared budget reservation for other projects missing")
    totals = [0.] * 4
    measurements = []
    for job in campaign.get("jobs", []):
        name = job["job_id"]
        p = profiles.get(job.get("profile_id"))
        if p is None:
            problems.append(f"{name}: measured profile missing")
            continue
        if p.get("profile_hash") != digest_json({k:v for k,v in p.items() if k != "profile_hash"}):
            problems.append(f"{name}: profile hash mismatch")
        if p.get("status") != "run-complete" or p.get("scope") != "single-process-eager":
            problems.append(f"{name}: unsupported or incomplete measured execution")
        if job.get("execution_contract") != p.get("contract") or not job.get("execution_contract"):
            problems.append(f"{name}: exact measured execution contract required (batch/context/precision/device/normalization)")
        if job.get("gpus") != 1:
            problems.append(f"{name}: single-process profile only supports exactly one GPU")
        duration = p.get("mean_step_seconds")
        if not finite(duration) or duration <= 0:
            problems.append(f"{name}: invalid measured step duration")
            continue
        if p.get("runtime", {}).get("device", "").split(":")[0] != "cuda":
            problems.append(f"{name}: CPU profile cannot price GPU training")
        if p.get("evidence_tier") != "public_data":
            problems.append(f"{name}: public-data throughput not measured")
        if type(p.get("measured_steps")) is not int or p["measured_steps"] < 30:
            problems.append(f"{name}: fewer than 30 steady-state steps")
        if job.get("model") != p.get("contract", {}).get("model"):
            problems.append(f"{name}: model/profile mismatch; no scale extrapolation freeze")
        if job.get("dataset_hash") != p.get("contract", {}).get("dataset_hash"):
            problems.append(f"{name}: dataset/profile mismatch")
        if type(p.get("unique_total_parameters")) is not int or not 0 < p["unique_total_parameters"] <= 1_000_000_000:
            problems.append(f"{name}: unique total exceeds 1B")
        cost_fields = ("rate_krw_per_gpu_hour", "optimizer_steps", "gpus", "overhead_hours", "month_index")
        if any(job.get(k) is None for k in cost_fields):
            problems.append(f"{name}: price/step/GPU/overhead/month assumptions missing")
            continue
        if not job.get("price_source") or not job.get("price_checked_at"):
            problems.append(f"{name}: dated price source missing")
        if any(not finite(job[k]) for k in cost_fields) or any(type(job[k]) is not int for k in ("optimizer_steps", "gpus", "month_index")):
            problems.append(f"{name}: finite costs and integer steps/GPU/month required")
            continue
        if job["optimizer_steps"] <= 0 or job["gpus"] <= 0 or job["rate_krw_per_gpu_hour"] <= 0 or job["overhead_hours"] < 0:
            problems.append(f"{name}: invalid cost values")
            continue
        month = job["month_index"]
        if month not in range(4):
            problems.append(f"{name}: month outside shared four-month envelope")
            continue
        hours = job["optimizer_steps"] * p["mean_step_seconds"] / 3600 + job["overhead_hours"]
        price = hours * job["gpus"] * job["rate_krw_per_gpu_hour"]
        totals[month] += price
        measurements.append({"job_id":name,"wall_hours":hours,"cost_krw":price})
        for parent in job.get("parents", []):
            if parent not in ids:
                problems.append(f"{name}: missing parent job {parent}")
    reserved = campaign.get("other_projects_reserved_krw_by_month") or [0]*4
    if len(reserved) != 4 or any(not finite(v) or v < 0 for v in reserved):
        problems.append("four nonnegative shared reservations required")
    elif valid_ceilings:
        for i, value in enumerate(totals):
            if value+reserved[i] > ceilings[i]:
                problems.append(f"month {i}: shared {ceilings[i]:g} KRW cap exceeded")
    if not campaign.get("evaluation_and_retry_budget_included", False):
        problems.append("evaluation/rollout/storage/checkpoint/retry costs not fully measured")
    return {"status": "ready-for-review" if not problems else "not-frozen", "blocking_reasons": problems,
            "estimated_job_costs": measurements, "project_estimated_krw_by_month": totals,
            "shared_ceiling_krw_by_month": list(ceilings) if valid_ceilings else None,
            "authorization": "does not authorize rental, payment or training launch"}
