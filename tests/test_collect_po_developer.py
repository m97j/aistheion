from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

from aistheion.environments.po_audit import POAuditContract
from aistheion.po_manifest import build_developer_manifest, make_family_record


SCRIPT = Path(__file__).parents[1] / "scripts" / "collect_po_developer.py"
spec = importlib.util.spec_from_file_location("po_developer_collector_test", SCRIPT)
collector = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = collector
spec.loader.exec_module(collector)


@pytest.fixture
def inputs(monkeypatch):
    sources = {name: "a" * 64 for name in collector.SOURCE_FILES}
    runtime = {name: "test-only" for name in collector.RUNTIME_PACKAGES}
    monkeypatch.setattr(collector, "source_identity", lambda: sources)
    monkeypatch.setattr(collector, "runtime_identity", lambda: runtime)
    # This fixture isolates artifact joins; native witness execution is separate.
    def check_witness(value, *, expected_recipe, expected_seed):
        if value["seed"] != expected_seed:
            raise ValueError("witness seed differs")
    monkeypatch.setattr(collector, "validate_constructed_family", check_witness)
    family = make_family_record(family_id="explicit-physical-name", initial_state=[80, 80, 240, 240, 0, 0, 0],
        targets=[[380, 80, 240, 240, 0, 0, 0], [80, 380, 240, 240, 0, 0, 0]],
        prefix_commands=np.zeros((18, 2)), native_source_sha256=collector.SOURCE_HASHES["stable_worldmodel/envs/pusht/env.py"],
        producer_sha256=collector.canonical_hash(sources), cue_assets_sha256=["c" * 64, "d" * 64], family_seed=141)
    manifest = build_developer_manifest([family], treatments={
        "retained": POAuditContract(cue_roi=(0, 64, 0, 64)),
        "conflict": POAuditContract(cue_roi=(0, 64, 0, 64), cue_windows=((0, 2), (4, 6)))},
        split_counts={"train": 1, "dev": 0, "test": 0}, split_seed=29, cue_root=1207)
    common = {"status": "passed", "task_id": collector.TASK_ID, "family_recipe": collector.FAMILY_RECIPE,
              "source_sha256": sources, "runtime": runtime, "python": sys.version,
              "native_source": {"package": "stable-worldmodel", "version": collector.SWM_VERSION,
                                "verified_source_sha256": collector.SOURCE_HASHES},
              "native_contract": {"horizon": 500}, "config": {"test_fixture": True}}
    target_hash = collector.canonical_hash(family["targets"])
    construction = {**copy.deepcopy(common), "mode": "construct", "families": [
        {"family_index": 82, "status": "passed", "construction": {
            "recipe": {"initial_state": family["initial_state"]}, "targets": family["targets"],
            "seed": family["family_seed"], "target_sha256": target_hash}}]}
    conditions = []
    for name, contract in manifest["treatments"].items():
        cues = [{"requested_state": target, "rendered_state": target,
                 "full_resolution_rgb_sha256": digest, "native_goal_asset_sha256": digest,
                 "target_correspondence": "exact_native_reset_state_and_render"}
                for target, digest in zip(family["targets"], family["cue_assets_sha256"])]
        trials = [{"route_index": route, "side": side, "status": "passed",
                   "reset_evidence": {"mode": "common_neutral_reset_then_goal_assignment",
                                      "assignment_invariance_checked": True},
                   "prefix_records": [{"applied_command": command} for command in family["prefix_commands"]]}
                  for route in (0, 1) for side in (0, 1)]
        conditions.append({"condition": name, "contract": contract, "plan": {"family_seed": 141},
            "family_target_sha256": target_hash, "native_correct_and_wrong_endings_validated": True,
            "physical_script_reachability_validated": True, "cue_evidence": cues, "trials": trials})
    validation = {**copy.deepcopy(common), "mode": "validate", "construction_file_sha256": "e" * 64,
                  "native_correct_and_wrong_endings_validated": True, "physical_script_reachability_validated": True,
                  "fresh_process_replay_exact": True,
                  "families": [{"family_index": 82, "status": "passed", "target_sha256": target_hash,
                                "conditions": conditions}]}
    validation["replay_signature_sha256"] = collector.replay_signature(validation["families"])
    return manifest, construction, validation


def validate(values):
    return collector.validate_inputs(*values, construction_file_sha256="e" * 64)


def test_matches_physical_values_not_family_name_or_index_position(inputs):
    matched = validate(inputs)
    assert matched["explicit-physical-name"]["family_index"] == 82


@pytest.mark.parametrize("fault", ["construction_sha", "source", "runtime", "native", "duplicate_physics",
                                  "targets", "seed", "cue", "prefix", "reset", "missing_trial",
                                  "missing_condition", "fresh_process", "signature"])
def test_incompatible_physical_evidence_is_rejected(inputs, fault):
    manifest, construction, validation = copy.deepcopy(inputs)
    condition = validation["families"][0]["conditions"][0]
    if fault == "construction_sha":
        validation["construction_file_sha256"] = "f" * 64
    elif fault == "source":
        validation["source_sha256"][collector.PRODUCER] = "f" * 64
    elif fault == "runtime":
        validation["runtime"]["numpy"] = "different"
    elif fault == "native":
        validation["native_source"]["version"] = "unknown"
    elif fault == "duplicate_physics":
        construction["families"].append(copy.deepcopy(construction["families"][0]))
    elif fault == "targets":
        construction["families"][0]["construction"]["targets"][0][0] += 1
    elif fault == "seed":
        construction["families"][0]["construction"]["seed"] += 1
    elif fault == "cue":
        condition["cue_evidence"][0]["full_resolution_rgb_sha256"] = "f" * 64
    elif fault == "prefix":
        condition["trials"][0]["prefix_records"][0]["applied_command"] = [0.5, 0]
    elif fault == "reset":
        condition["trials"][0]["reset_evidence"]["mode"] = "historical_required_goal_reset"
    elif fault == "missing_trial":
        condition["trials"].pop()
    elif fault == "missing_condition":
        validation["families"][0]["conditions"].pop()
    elif fault == "fresh_process":
        validation["fresh_process_replay_exact"] = False
    if fault != "signature":
        validation["replay_signature_sha256"] = collector.replay_signature(validation["families"])
    else:
        validation["replay_signature_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        validate((manifest, construction, validation))


def test_descriptor_plan_consumes_assignments_without_inventing_rng_seed(inputs):
    manifest, _, _ = inputs
    pair_id = manifest["episodes"][0]["pair_id"]
    plan = collector.descriptor_plan(manifest, pair_id, construction_index=82)
    descriptors = [row for row in manifest["episodes"] if row["pair_id"] == pair_id]
    assert plan.cue_values == tuple(tuple(row["cue_values"]) for row in descriptors)
    assert plan.cue_seed is None
    assert plan.pair_index == 82
    assert plan.family_seed == 141
    assert plan.manifest_sha256 == manifest["manifest_sha256"]
    assert plan.assignment_policy == manifest["cue_assignment_policy"]
    with pytest.raises(ValueError):
        collector.descriptor_plan(manifest, "unknown", construction_index=82)


def packets():
    return [{"rgb": np.zeros((3, 288, 224), dtype=np.uint8),
             "goal_rgb": np.zeros((3, 288, 224), dtype=np.uint8),
             "proprio": np.array([1, 2, 3, 4], dtype=np.float64), "timestamp": index * .1,
             "hidden_state": np.full(7, 123), "episode_id": "evaluator-only-extra"}
            for index in range(3)]


def test_episode_arrays_allowlist_excludes_privileged_fields_and_preserves_rgb(tmp_path):
    raw = packets()
    arrays = collector.episode_arrays(raw, [[0, 0], [.5, -.5]],
        [{"terminated": False, "truncated": False}, {"terminated": True, "truncated": False}])
    assert set(arrays) == set(collector.ARRAY_KEYS)
    assert arrays["rgb"].shape == (3, 3, 288, 224)
    assert arrays["proprio"].dtype == np.float32
    path = tmp_path / "episode.npz"
    np.savez_compressed(path, **arrays)
    assert set(collector.load_episode(path, 2)) == set(collector.ARRAY_KEYS)
    assert "hidden_state" not in arrays and "episode_id" not in arrays and "goal_rgb" not in arrays


@pytest.mark.parametrize("fault", ["nan", "clock", "goal", "resize", "action", "early_end", "deadline"])
def test_invalid_arrays_and_non_success_teacher_endings_rejected(fault):
    raw = packets()
    commands = [[0, 0], [.5, -.5]]
    endings = [{"terminated": False, "truncated": False}, {"terminated": True, "truncated": False}]
    if fault == "nan":
        raw[1]["proprio"][0] = np.nan
    elif fault == "clock":
        raw[1]["timestamp"] = raw[0]["timestamp"]
    elif fault == "goal":
        raw[0]["goal_rgb"][0, 0, 0] = 1
    elif fault == "resize":
        raw[0]["rgb"] = np.zeros((3, 224, 224), dtype=np.uint8)
    elif fault == "action":
        commands[0][0] = 2
    elif fault == "early_end":
        endings[0]["terminated"] = True
    else:
        endings[-1] = {"terminated": False, "truncated": True}
    with pytest.raises(ValueError):
        collector.episode_arrays(raw, commands, endings)


def symbol_inputs(inputs):
    manifest, construction, validation = copy.deepcopy(inputs)
    family = manifest["families"][0]
    manifest = build_developer_manifest([family], treatments=manifest["treatments"],
        split_counts={"train": 1, "dev": 0, "test": 0}, split_seed=29, cue_root=1207, cue_code="index_symbol")
    for report in (construction, validation):
        report["config"]["cue_code"] = "index_symbol"
    for condition in validation["families"][0]["conditions"]:
        for cue, digest in zip(condition["cue_evidence"], family["cue_assets_sha256"]):
            cue.update(cue_code=collector.INDEX_SYMBOL_VERSION, native_target_render_sha256="9" * 64,
                       native_goal_asset_sha256="9" * 64, full_resolution_rgb_sha256=digest,
                       target_correspondence=collector.INDEX_SYMBOL_CORRESPONDENCE)
    validation["replay_signature_sha256"] = collector.replay_signature(validation["families"])
    return manifest, construction, validation


def test_index_symbol_witness_joins_by_its_own_evidence(inputs):
    values = symbol_inputs(inputs)
    assert validate(values)["explicit-physical-name"]["family_index"] == 82


@pytest.mark.parametrize("fault", ["config_code", "manifest_code", "correspondence", "render_hash", "version"])
def test_index_symbol_witness_mismatch_is_rejected(inputs, fault):
    manifest, construction, validation = symbol_inputs(inputs)
    condition = validation["families"][0]["conditions"][0]
    if fault == "config_code":
        construction["config"]["cue_code"] = validation["config"]["cue_code"] = "target_render"
    elif fault == "manifest_code":
        manifest = copy.deepcopy(inputs[0])
    elif fault == "correspondence":
        condition["cue_evidence"][0]["target_correspondence"] = "exact_native_reset_state_and_render"
    elif fault == "render_hash":
        condition["cue_evidence"][0]["native_goal_asset_sha256"] = "8" * 64
    elif fault == "version":
        condition["cue_evidence"][0]["cue_code"] = "index_symbol_v0"
    validation["replay_signature_sha256"] = collector.replay_signature(validation["families"])
    with pytest.raises(ValueError):
        validate((manifest, construction, validation))


def test_witness_contract_with_explicit_false_reveal_flag_matches_manifest_treatment(inputs):
    """validate_po_reachability records asdict(contract) (reveal_at_decision False present) while the manifest omits
    the flag when False; the collector must compare the contracts, not the dicts."""
    from dataclasses import asdict
    manifest, construction, validation = inputs
    for condition in validation["families"][0]["conditions"]:
        condition["contract"] = asdict(POAuditContract(**{**condition["contract"], "cue_windows": tuple(tuple(w) for w in condition["contract"]["cue_windows"]), "cue_roi": tuple(condition["contract"]["cue_roi"])}))
        assert condition["contract"]["reveal_at_decision"] is False
    validation["replay_signature_sha256"] = collector.replay_signature(validation["families"])
    validate((manifest, construction, validation))
    validation["families"][0]["conditions"][0]["contract"]["cue_windows"] = [[0, 3]]
    validation["replay_signature_sha256"] = collector.replay_signature(validation["families"])
    with pytest.raises(ValueError, match="descriptor treatment differs"):
        validate((manifest, construction, validation))
