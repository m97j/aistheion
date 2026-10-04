"""Fail closed when a reviewed proposal changes data roles, scope or budget."""
import importlib.util
import json
from copy import deepcopy
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gate_review", ROOT/"scripts/review_learning_gates.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def proposal():
    return json.loads((ROOT/"configs/experiments/endpoint_balance_v1.json").read_text())


def test_reviewed_budget_includes_controls_repetition_and_qualification():
    result = module.validate_proposal(proposal())
    assert result["primary_updates"] == 800
    assert result["total_update_cap"] == 1624
    assert result["total_row_cap"] == 131544
    assert not result["training_executed"] and not result["scientific_adoption"]


@pytest.mark.parametrize("keys,value", [
    (("data", "fit_roles"), ["fit", "calibration"]),
    (("data", "audit_prediction_access"), True),
    (("data", "new_fresh_holdout_claim"), True),
    (("data", "candidate_descendants_share_group"), False),
    (("data", "fit_native_valid_endpoints"), 2352),
    (("shared", "sampler", "matched_indices"), False),
    (("shared", "target_index"), 5),
    (("shared", "seeds"), [5115]),
    (("shared", "optimizer", "fresh_state_each_arm"), False),
    (("contrast", "endpoint", "mean_weight"), 3.0),
    (("evaluation", "legacy_action_penalty"), 0.0),
    (("evaluation", "endpoint_safeguards", "native_proprio_mse_max_base_ratio"), float("nan")),
    (("evaluation", "scientific_adoption_allowed"), True),
    (("evaluation", "between_seed_aggregation_can_rescue_failure"), True),
    (("budget", "total_pair_updates_with_repeat"), 800),
    (("budget", "primary_row_presentations"), 64000),
    (("budget", "gpu_hours"), 1),
    (("execution_readiness", "training_or_evaluation_executed"), True),
    (("training_launch_permitted",), True),
])
def test_changed_contract_is_rejected(keys, value):
    p = deepcopy(proposal())
    current = p
    for key in keys[:-1]:
        current = current[key]
    current[keys[-1]] = value
    with pytest.raises(ValueError):
        module.validate_proposal(p)


def test_proposal_digest_must_match_prior_registration(tmp_path):
    p = tmp_path/"proposal.json"
    p.write_text(json.dumps(proposal()))
    r = tmp_path/"registration.json"
    r.write_text(json.dumps(dict(unit="T65", proposal_sha256="0"*64, pins={})))
    with pytest.raises(ValueError, match="proposal changed"):
        module.audit(p, r)
