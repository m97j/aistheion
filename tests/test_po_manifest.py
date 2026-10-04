from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest

from aistheion.environments.po_audit import POAuditContract
from aistheion.po_manifest import (
    build_developer_manifest, load_manifest, make_family_record,
    train_statistics_plan, validate_episode_bindings, validate_manifest, write_manifest,
)


def family(index=0, **updates):
    shift = 5.0 * index
    fields = dict(family_id=f"family-{index}",
                  initial_state=[80 + shift, 80, 240, 240, 0, 0, 0],
                  targets=[[380 + shift, 80, 240, 240, 0, 0, 0],
                           [80 + shift, 380, 240, 240, 0, 0, 0]],
                  prefix_commands=np.zeros((18, 2), dtype=np.float32),
                  native_source_sha256="a" * 64, producer_sha256="b" * 64,
                  cue_assets_sha256=["c" * 64, "d" * 64], family_seed=101 + index)
    fields.update(updates)
    return make_family_record(**fields)


def manifest(families=None, **updates):
    args = dict(treatments={"retained": POAuditContract(),
                           "conflict": POAuditContract(cue_windows=((0, 2), (4, 6)))},
                split_counts={"train": 1, "dev": 1, "test": 1}, split_seed=19, cue_root=71)
    args.update(updates)
    return build_developer_manifest(families or [family(i) for i in range(3)], **args)


def resign(value):
    """An attacker can recompute the envelope; semantic validation must remain."""
    payload = {key: item for key, item in value.items() if key != "manifest_sha256"}
    value["manifest_sha256"] = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return value


def test_split_precedes_balanced_treatments_and_round_trips(tmp_path):
    result = manifest()
    assert result == manifest(list(reversed([family(i) for i in range(3)])))
    assert len(result["components"]) == 3 and len(result["episodes"]) == 12
    assert result["memory_requirement_validated"] is False
    assert result["trajectories_collected"] is False
    assert result["cue_assignment_policy"] == "po-cue-v1_sha256_cue_root_family_hash_low_bit"
    for item in result["families"]:
        derived = [r for r in result["episodes"] if r["family_id"] == item["family_id"]]
        assert len({r["split"] for r in derived}) == 1
        assert len({r["group_id"] for r in derived}) == 1
        for name in ("retained", "conflict"):
            left, right = [r for r in derived if r["treatment"] == name]
            assert all(a + b == 1 for a, b in zip(left["cue_values"], right["cue_values"]))
            if name == "conflict":
                assert left["cue_values"][0] != left["cue_values"][1]
    path = write_manifest(tmp_path / "families.json", result)
    assert load_manifest(path) == result
    with pytest.raises(FileExistsError):
        write_manifest(path, result)


def test_goal_order_velocity_and_metadata_cannot_bypass_alias_grouping():
    original = family()
    duplicate = family(1, targets=list(reversed(original["targets"])),
                       producer_sha256="e" * 64, cue_assets_sha256=["d" * 64, "c" * 64])
    duplicate["targets"][0][5:] = [123, 456]
    result = manifest([original, duplicate, family(2)], split_counts={"train": 1, "dev": 1, "test": 0})
    assert len(result["components"]) == 2
    component = next(c for c in result["components"] if original["family_id"] in c["family_ids"])
    assert component["family_ids"] == ["family-0", "family-1"]


def test_initial_state_groups_different_prefixes_and_transitive_target_alias():
    a, b, c = family(0), family(1), family(2)
    b["initial_state"] = a["initial_state"][:]
    b["prefix_commands"][0] = [0.25, -0.25]
    c["targets"] = b["targets"]
    result = manifest([a, b, c], split_counts={"train": 1, "dev": 0, "test": 0})
    assert result["components"][0]["family_ids"] == ["family-0", "family-1", "family-2"]


def test_shared_zero_prefix_alone_does_not_collapse_independent_physical_families():
    result = manifest()
    assert len(result["components"]) == 3
    assert len({x["prefix"] for x in result["physical_aliases"].values()}) == 3


def test_numeric_dtype_and_signed_zero_do_not_change_physical_alias():
    a = family()
    b = family(1, initial_state=np.asarray(a["initial_state"], dtype=np.int64),
               targets=np.asarray(a["targets"], dtype=np.float32))
    b["initial_state"][5] = -0.0
    result = manifest([a, b], split_counts={"train": 1, "dev": 0, "test": 0})
    assert result["physical_aliases"][a["family_id"]] == result["physical_aliases"][b["family_id"]]


def test_cue_root_and_treatment_names_do_not_change_components_or_partitions():
    initial = manifest()
    changed = manifest(cue_root=123, treatments={"renamed": POAuditContract()})
    assert initial["components"] == changed["components"]
    assert initial["physical_aliases"] == changed["physical_aliases"]
    assert {r["pair_id"] for r in initial["episodes"]}.isdisjoint(r["pair_id"] for r in changed["episodes"])


@pytest.mark.parametrize("field", ["split", "group_id", "family_id", "cue_values", "required_target", "side"])
def test_recomputed_envelope_does_not_hide_forged_derived_provenance(field):
    value = manifest()
    record = value["episodes"][0]
    if field == "split":
        record[field] = "dev" if record[field] == "train" else "train"
    elif field in ("group_id", "family_id"):
        record[field] += "-alias"
    elif field == "cue_values":
        record[field] = [1 - x for x in record[field]]
    else:
        record[field] = 1 - record[field]
    with pytest.raises(ValueError, match="recomputed"):
        validate_manifest(resign(value))


@pytest.mark.parametrize("mutation", ["component_split", "alias", "missing_side", "duplicated_episode", "promoted_status", "schema"])
def test_partition_tamper_missing_pairs_and_status_promotion_rejected(mutation):
    value = manifest()
    if mutation == "component_split":
        value["components"][0]["split"] = "unknown"
    elif mutation == "alias":
        value["physical_aliases"]["family-0"]["initial"] = "f" * 64
    elif mutation == "missing_side":
        value["episodes"].pop()
    elif mutation == "duplicated_episode":
        value["episodes"].append(value["episodes"][0])
    elif mutation == "promoted_status":
        value["memory_requirement_validated"] = True
    else:
        value["schema_version"] = "scientific-final"
    with pytest.raises(ValueError, match="recomputed"):
        validate_manifest(resign(value))


def test_aliases_cannot_be_counted_as_independent_split_components():
    repeated = family(1, initial_state=family()["initial_state"])
    with pytest.raises(ValueError, match="connected physical components"):
        manifest([family(), repeated, family(2)])


@pytest.mark.parametrize("counts", [{"train": 3}, {"train": 0, "dev": 2, "test": 1},
                                  {"train": True, "dev": 1, "test": 1},
                                  {"train": 1, "dev": -1, "test": 3}])
def test_split_contract_requires_explicit_nonnegative_component_counts(counts):
    with pytest.raises(ValueError):
        manifest(split_counts=counts)


@pytest.mark.parametrize("fault", ["nan", "object", "unsafe_name", "overlap", "angle", "unbounded", "same_cues", "hash", "bool_seed"])
def test_family_contract_rejects_invalid_physical_or_provenance_fields(fault):
    row = copy.deepcopy(family())
    if fault == "nan":
        row["initial_state"][0] = np.nan
    elif fault == "object":
        row["initial_state"] = np.asarray(row["initial_state"], dtype=object)
    elif fault == "unsafe_name":
        row["family_id"] = "../private"
    elif fault == "overlap":
        row["targets"][1] = row["targets"][0][:]
    elif fault == "angle":
        row["targets"][0][4] = 2 * np.pi
    elif fault == "unbounded":
        row["prefix_commands"][0][0] = 1.01
    elif fault == "same_cues":
        row["cue_assets_sha256"][1] = row["cue_assets_sha256"][0]
    elif fault == "hash":
        row["native_source_sha256"] = "not-a-pin"
    else:
        row["family_seed"] = True
    with pytest.raises(ValueError):
        make_family_record(**row)


def test_mixed_source_duplicate_labels_and_prefix_mismatch_fail():
    with pytest.raises(ValueError, match="one pinned"):
        manifest([family(), family(1, native_source_sha256="f" * 64), family(2)])
    with pytest.raises(ValueError, match="duplicate family"):
        manifest([family(), family(), family(2)])
    with pytest.raises(ValueError, match="prefix length"):
        manifest(treatments={"retained": POAuditContract(decision_tick=20, history_observations=21)})
    with pytest.raises(ValueError, match="separate split"):
        manifest(cue_root=19)


def test_train_statistics_plan_uses_only_registered_train_episodes():
    value = manifest()
    plan = train_statistics_plan(value)
    train = sorted(r["episode_id"] for r in value["episodes"] if r["split"] == "train")
    assert [r["episode_id"] for r in plan["episodes"]] == train
    assert plan["statistics_fitted"] is False
    assert plan["trajectory_bytes_verified"] is False
    assert plan == train_statistics_plan(value, episode_ids=list(reversed(train)))
    heldout = next(r["episode_id"] for r in value["episodes"] if r["split"] == "test")
    for bad_ids in ([train[0], heldout], ["unknown"], [], [train[0], train[0]], [False]):
        with pytest.raises(ValueError):
            train_statistics_plan(value, episode_ids=bad_ids)


def test_stats_eligibility_reaudits_a_tampered_manifest_first():
    value = manifest()
    value["episodes"][0]["split"] = "train"
    value["episodes"][0]["group_id"] = "forged"
    with pytest.raises(ValueError, match="recomputed"):
        train_statistics_plan(resign(value))


def episode_bindings(value):
    from aistheion.data import SCHEMA_VERSION, canonical_manifest_hash
    result = {"schema_version": SCHEMA_VERSION,
              "po_family_manifest_sha256": value["manifest_sha256"],
              "episodes": [{"episode_id": row["episode_id"], "group_id": row["group_id"],
                            "split": row["split"], "po_record_sha256": row["record_sha256"]}
                           for row in value["episodes"]]}
    result["manifest_sha256"] = canonical_manifest_hash(result)
    return result


def test_episode_binding_audit_is_distinct_from_byte_and_scientific_validation():
    value = manifest()
    report = validate_episode_bindings(value, episode_bindings(value))
    assert report["bound_episode_count"] == 12
    assert report["metadata_bindings_valid"] is True
    assert report["trajectory_bytes_verified"] is False
    assert report["memory_requirement_validated"] is False


@pytest.mark.parametrize("fault", ["manifest_pin", "group_id", "split", "po_record_sha256", "missing", "duplicate", "unknown"])
def test_bad_collector_joins_fail_even_with_recomputed_episode_envelope(fault):
    from aistheion.data import canonical_manifest_hash
    value = manifest()
    episodes = episode_bindings(value)
    if fault == "manifest_pin":
        episodes["po_family_manifest_sha256"] = "e" * 64
    elif fault == "missing":
        episodes["episodes"].pop()
    elif fault == "duplicate":
        episodes["episodes"].append(episodes["episodes"][0])
    elif fault == "unknown":
        episodes["episodes"][0]["episode_id"] = "unregistered"
    elif fault == "split":
        row = episodes["episodes"][0]
        row["split"] = "dev" if row["split"] == "train" else "train"
    else:
        episodes["episodes"][0][fault] = "tampered"
    episodes["manifest_sha256"] = canonical_manifest_hash(episodes)
    with pytest.raises(ValueError):
        validate_episode_bindings(value, episodes)


def test_cue_code_is_registered_in_the_manifest_and_the_default_keeps_earlier_freezes_unchanged(tmp_path):
    plain = manifest()
    assert "cue_code" not in plain
    symbol = manifest(cue_code="index_symbol")
    assert symbol["cue_code"] == "index_symbol" and symbol["manifest_sha256"] != plain["manifest_sha256"]
    assert symbol["episodes"] == plain["episodes"]
    path = write_manifest(tmp_path / "symbol.json", symbol)
    assert load_manifest(path)["cue_code"] == "index_symbol"
    forged = resign({**copy.deepcopy(plain), "cue_code": "index_symbol"})
    assert load_manifest(write_manifest(tmp_path / "forged.json", forged)) == symbol
    with pytest.raises(ValueError):
        manifest(cue_code="colour")
    with pytest.raises(ValueError):
        validate_manifest(resign({**copy.deepcopy(symbol), "cue_code": "target_render"}))


def test_reveal_treatment_round_trips_and_the_flag_is_omitted_when_false(tmp_path):
    reveal = POAuditContract(cue_windows=((0, 2), (18, 19)), reveal_at_decision=True)
    m = manifest(treatments={"retained": POAuditContract(), "reveal": reveal})
    assert m["treatments"]["reveal"]["reveal_at_decision"] is True and "reveal_at_decision" not in m["treatments"]["retained"]
    assert load_manifest(write_manifest(tmp_path / "reveal.json", m)) == m
    plain = manifest()
    assert "reveal_at_decision" not in plain["treatments"]["retained"] and validate_manifest(copy.deepcopy(plain)) == plain
    with pytest.raises(ValueError):
        validate_manifest(resign({**copy.deepcopy(m), "treatments": {**m["treatments"], "reveal": {**m["treatments"]["reveal"], "reveal_at_decision": False}}}))
