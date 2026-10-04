"""Validate the bounded endpoint-balance proposal without importing a trainer.

This checks contract consistency and pinned historical evidence. It cannot launch
training, qualify a model, open prediction arrays, or declare scientific success.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_proposal(p):
    require(p["schema"] == "aistheion.endpoint-balance-proposal.v1", "unknown proposal schema")
    require(p["unit"] == "T66" and p["status"] == "proposal_not_executed", "proposal status changed")
    require(p["training_launch_permitted"] is False and p["training_entrypoint"] is None, "proposal cannot authorize a launch")
    arms = p["contrast"]
    require(set(arms) == {"base", "endpoint"}, "one matched two-arm experiment required")
    for arm, coefficient in (("base", 0.0), ("endpoint", 100.0)):
        expected = dict(base_weight=1.0, centered_weight=coefficient, mean_weight=coefficient)
        require(arms[arm] == expected, "fixed equal-coefficient contrast changed")
    s, d, e, b = (p[k] for k in ("shared", "data", "evaluation", "budget"))
    require(s["seeds"] == [5114, 5115] and s["updates_per_arm"] == 200, "fixed seeds or endpoint changed")
    require(s["trainable"] == ["transition", "latent_predictor"], "trainable coordinate contract changed")
    require((s["horizon"], s["prefix_observations"], s["decision_index"], s["target_index"]) == (4, 3, 2, 6), "causal H4 window mismatch")
    require(s["checkpoint_selection"] is False and s["optimizer"]["fresh_state_each_arm"] is True, "selection or optimizer carryover forbidden")
    sampler = s["sampler"]
    require((sampler["source_rows"], sampler["native_group_draws"], sampler["candidates_per_draw"]) == (32, 7, 7), "paired T56 sampler changed")
    require(all(sampler[k] is True for k in ("groups_with_replacement", "candidates_without_replacement", "matched_indices", "reuse_T56_stream")), "sampler identity required")
    batch = sampler["source_rows"] + sampler["native_group_draws"] * sampler["candidates_per_draw"]
    require(sampler["batch_rows"] == batch, "batch accounting mismatch")
    require(d["fit_roles"] == ["fit"] and d["evaluation_roles"] == ["calibration"] and d["selection_roles"] == [], "data-role leakage or selection")
    require(d["candidate_descendants_share_group"] is True, "candidate-family split leakage")
    require(all(d[k] is False for k in ("original_dev_test_access", "audit_prediction_access", "new_simulation_or_rollouts", "new_fresh_holdout_claim")), "forbidden data access or fresh-holdout claim")
    sizes = d["native_bank_sizes"]
    require(sum(sizes.values()) == d["fit_native_groups"] == 48, "native group count mismatch")
    require(sum(int(size) * count for size, count in sizes.items()) == d["fit_native_valid_endpoints"] == 2351, "native endpoint count mismatch")
    require(d["legacy_case_count"] == 12, "legacy case budget changed")
    require(e["all_conditions_both_seeds"] is True and e["between_seed_aggregation_can_rescue_failure"] is False, "seed selection forbidden")
    require(e["per_step_local_guards_required"] is False and e["scientific_adoption_allowed"] is False, "gate scope conflation")
    require(e["bootstrap"]["confirmatory_significance_claim"] is False, "reused developer data cannot confirm")
    require(e["prediction_checks"] == dict(displacement_mse_gain_min=.10, centered_mse_gain_min=.10, actual_vs_zero_centered_gain_min=.10, paired_bootstrap_lower_min_exclusive=0., displacement_rms_max_persistence_ratio=.8), "endpoint routing thresholds changed")
    require(e["legacy_action_penalty"] == .001, "legacy cost changed")
    for value in e["endpoint_safeguards"].values():
        require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0, "invalid safeguard")
    require(e["endpoint_safeguards"] == dict(native_endpoint_rms_max_base_ratio=1.10, source_endpoint_rms_max_base_ratio=1.10, source_latent_mse_max_base_ratio=1.05, native_latent_mse_max_base_ratio=1.05, source_proprio_mse_max_base_ratio=1.05, native_proprio_mse_max_base_ratio=1.05, legacy_mean_regret_max_base_plus=1e-8), "fixed endpoint safeguards changed")
    n = len(arms) * len(s["seeds"]) * s["updates_per_arm"]
    require(b["research_arms"] == len(arms) and b["paired_seeds"] == len(s["seeds"]), "arm budget mismatch")
    require(b["primary_total_updates"] == n == b["primary_new_treatment_updates"] + b["primary_base_replay_updates"], "primary update accounting mismatch")
    require(b["primary_row_presentations"] == n * batch, "primary exposure mismatch")
    require(b["fresh_exact_repeats"] == 1, "repeat budget changed")
    require(b["total_pair_updates_with_repeat"] == 2*n and b["total_pair_row_presentations_with_repeat"] == 2*n*batch, "repeat accounting mismatch")
    q = b["qualification_optimizer_step_cap"]
    require(q == 24 and b["qualification_row_presentation_cap"] == q*batch, "qualification cap mismatch")
    require(b["total_optimizer_step_cap"] == 2*n+q and b["total_row_presentation_cap"] == (2*n+q)*batch, "total accounting mismatch")
    require(b["cpu_wall_cap_seconds"] == 900 and b["gpu_hours"] == b["additional_paid_budget_krw"] == b["new_checkpoint_files"] == 0, "resource boundary changed")
    r = p["execution_readiness"]
    require(r["proposal_review_complete"] is True and all(r[k] is False for k in ("actual_model_qualification_complete", "training_runner_implemented", "training_or_evaluation_executed")), "unearned execution status")
    require(all(p["stop_rules"][k] is True for k in ("no_neighbor_alpha_search", "no_outcome_driven_weight_changes", "no_winning_seed_selection")), "bounded stop rule changed")
    require(p["protocol"] == dict(id="sensorimotor-v1", revision="draft-2026-09-11.8", modified=False, main_campaign_frozen=False, PO_utility_established=False), "main protocol boundary changed")
    return {"proposal_consistency": "PASS", "primary_updates": n, "total_update_cap": 2*n+q,
            "primary_row_presentations": n*batch, "total_row_cap": (2*n+q)*batch,
            "trainable_parameters": s["trainable_parameters"],
            "owned_model_plus_readout_parameters": s["owned_model_parameters"] + s["external_readout_parameters"],
            "training_executed": False, "scientific_adoption": False}


def audit(proposal_path, registration_path):
    p = read(proposal_path)
    summary = validate_proposal(p)
    reg = read(registration_path)
    require(reg["unit"] == "T65", "T65 evidence registration required")
    require(reg["proposal_sha256"] == sha(proposal_path), "proposal changed after evidence registration")
    for name, digest in reg["pins"].items():
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT), "pin outside project")
        require(sha(path) == digest, "historical/source pin mismatch: " + name)
    records = []
    for name in reg["public_evidence"]:
        value = read(ROOT/name)
        records.append({"path": name, "sha256": sha(ROOT/name), "unit": value["unit"], "status": value["status"]})
    t56 = read(ROOT/"docs/results/diverse_h4_20260914.json")
    t57 = read(ROOT/"docs/results/mean_control_h4_20260914.json")
    t64 = read(ROOT/"docs/results/single_candidate_20260914.json")
    require(all(not v["adoption_passed"] for v in t56["comparisons"].values()), "T56 failure history changed")
    require(all(not v["adoption_passed"] for v in t57["comparisons_against_T56_base"].values()), "T57 failure history changed")
    require(t64["status"]["route_passed"] is False and t64["status"]["coverage_branch"] == "STOPPED", "T64 stop history changed")
    return {"schema": "aistheion.learning-gate-review.v1", "unit": "T65", "date": "2026-09-14",
            "status": "review_and_proposal_validated_not_training", "validation": summary,
            "unchanged_pins": len(reg["pins"]), "proposal_sha256": sha(proposal_path),
            "evidence": records, "historical_failures_preserved": True,
            "limitations": ["Contract validation is not actual-model qualification or training.",
                            "The local step-search branch stays stopped.",
                            "Repeatedly inspected calibration and legacy cases are exploratory.",
                            "Main v1, fresh confirmation and PO/control utility remain open."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.proposal, args.registration)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"unit": "T65", **result["validation"], "unchanged_pins": result["unchanged_pins"]}))


if __name__ == "__main__":
    main()
