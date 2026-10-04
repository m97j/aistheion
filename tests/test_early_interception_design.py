"""Static design integrity only; these tests never import a physics backend."""
import copy
import json
from pathlib import Path

import pytest

from aistheion.diagnostics.early_interception_design import DesignError, compile_design

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inputs():
    def read(name):
        return json.loads((ROOT / "configs/evaluation" / name).read_text(encoding="utf-8"))
    return read("early_interception_v1.json"), read("early_interception_t86_plan_v1.json")


def test_design_has_complete_disjoint_reserved_pairs(inputs):
    out = compile_design(*inputs)
    assert out["native_execution"] is False and out["scientific_admission"] is False
    assert len(out["t86_allowed_case_ids"]) == 4 and out["reserved_case_count"] == 12
    assert out["analytic_no_contact_exit_seconds"] == pytest.approx(.95)
    assert out["t86_maximum"] == dict(resets=840, control_actions=16800, space_steps=169680)
    cases = out["cases"]
    for minus, plus in zip(cases[::2], cases[1::2]):
        assert minus["sign"] == -1 and plus["sign"] == 1
        assert minus["family_id"] == plus["family_id"]
        assert minus["split"] == plus["split"] and minus["seed"] == plus["seed"]
        for key in ("goal_center", "boundary_axis", "native_goal_state7"):
            assert minus[key] == plus[key]
        assert minus["state7"][:2] == plus["state7"][:2]
        assert minus["velocity"] == [-v for v in plus["velocity"]]
        assert minus["analytic_fork_block_origin"] == pytest.approx(plus["analytic_fork_block_origin"])


@pytest.mark.parametrize("path,value", [
    (("scientific_admission",), True), (("status",), "COMPLETE_NATIVE"),
    (("main_protocol_changed",), True), (("t85_budget","resets"), 1),
    (("t85_budget","resets"), False), (("timing","reveal_tick"), 9),
    (("timing","blackout_observation_ticks"), [3, 11]),
    (("actions","bounds"), [-1, 1]), (("actions","clip"), True),
    (("initialization","signs"), [1]), (("initialization","damping"), 0),
    (("initialization","shape_friction"), 1), (("initialization","snapshot_restore"), True),
    (("event","longitudinal_half_width"), 40),
    (("success","terminal_linear_speed_max"), 40),
    (("evidence","old_loader_support"), True),
    (("observation","learning_actor_allowlist"), ["masked_rgb","sign"]),
    (("initialization","block_speed"), float("nan")),
])
def test_contract_drift_fails_closed(inputs, path, value):
    contract, plan = copy.deepcopy(inputs)
    node = contract
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(DesignError):
        compile_design(contract, plan)


@pytest.mark.parametrize("field", ["id","theta","seed"])
def test_cross_split_alias_is_rejected(inputs, field):
    contract, plan = copy.deepcopy(inputs)
    contract["families"][2][field] = contract["families"][0][field]
    with pytest.raises(DesignError):
        compile_design(contract, plan)


def test_reserved_family_cannot_be_promoted_in_place(inputs):
    contract, plan = copy.deepcopy(inputs)
    contract["families"][2]["split"] = "development"
    with pytest.raises(DesignError):
        compile_design(contract, plan)


@pytest.mark.parametrize("path,value", [
    (("limits","space_steps"), 168000), (("limits","native_resets"), 841),
    (("limits","reserved_family_resets"), 1), (("limits","gpu_hours"), 1),
    (("search","no_restarts"), False), (("search","segments"), [[2, 20]]),
    (("search","population"), 64), (("status",), "EXECUTED"),
])
def test_plan_expansion_or_underaccounting_fails(inputs, path, value):
    contract, plan = copy.deepcopy(inputs)
    node = plan
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(DesignError):
        compile_design(contract, plan)


def test_duplicate_stage_is_not_silently_collapsed(inputs):
    contract, plan = copy.deepcopy(inputs)
    plan["stages"].append(copy.deepcopy(plan["stages"][-1]))
    with pytest.raises(DesignError):
        compile_design(contract, plan)


def test_cli_runs_from_source_checkout_without_install(inputs, tmp_path):
    import os
    import subprocess
    import sys
    output = tmp_path / "design.json"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    args = [sys.executable, str(ROOT / "scripts/check_early_interception_design.py"),
            "--contract", str(ROOT / "configs/evaluation/early_interception_v1.json"),
            "--plan", str(ROOT / "configs/evaluation/early_interception_t86_plan_v1.json"),
            "--output", str(output)]
    run = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert json.loads(output.read_text(encoding="utf-8"))["native_backend_imported"] is False
    before = output.read_bytes()
    again = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert again.returncode != 0
    assert output.read_bytes() == before
