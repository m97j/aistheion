"""Adversarial tests of evidence retention; no simulator or archived task tuning."""
import copy
import hashlib
import json
import pytest
from aistheion.diagnostics.reference_retention import (
    EvidenceError, digest, differences, read_checked, retain_pair, evaluate_registry,
)


def metric(cost=10., success=True):
    return dict(cost=cost,success=success)


def target():
    return dict(unit="new",family_id="pair",friction=0.,condition=dict(
        material=0.,goals=[[1,2],[1,2]],access="evaluator_only",horizon=24,
        case_ids=["minus","plus"],prefix="original",action="pd",source="abc"),
        immediate=[metric(),metric()],margin=5.,raw_finite_screen=True)


def reference(unit="old", costs=(11.,11.), success=(True,True)):
    return dict(unit=unit,verified=True,condition=copy.deepcopy(target()["condition"]),
        delayed=[metric(c,s) for c,s in zip(costs,success)],
        common=[[metric(40,False),metric(40,False)],[metric(40,False),metric(40,False)]])


def test_weaker_current_control_cannot_remove_old_counterexample():
    weak=reference("new",success=(False,False));old=reference()
    output=retain_pair(target(),[weak,old],["new","old"])
    assert output["raw_finite_screen"]
    assert not output["retained_finite_screen"] and not output["scientific_admission"]
    assert output["blockers"]==[dict(unit="old",kind="delayed")]


def test_no_per_case_oracle_across_different_fixed_policies():
    a=reference("a",success=(True,False));b=reference("b",success=(False,True))
    out=retain_pair(target(),[a,b],["a","b"])
    assert out["retained_finite_screen"] and not out["scientific_admission"]


def test_common_candidate_must_be_the_same_donor_on_both_cases():
    r=reference(success=(False,False))
    r["common"]=[[metric(),metric(40,False)],[metric(40,False),metric()]]
    assert retain_pair(target(),[r],["old"])["retained_finite_screen"]
    r["common"][1]=[metric(),metric()]
    out=retain_pair(target(),[r],["old"])
    assert out["blockers"]==[dict(unit="old",kind="donor1")]


@pytest.mark.parametrize("field,value",[
    ("material",1.),("goals",[[2,2],[1,2]]),("access","actor"),
    ("horizon",25),("case_ids",["plus","minus"]),("prefix","changed"),
    ("action","absolute"),("source","different")])
def test_incompatible_evidence_does_not_certify_readiness(field,value):
    r=reference(success=(False,False));r["condition"][field]=value
    out=retain_pair(target(),[r],["old"])
    assert not out["evidence_complete"] and not out["retained_finite_screen"]
    assert out["references"][0]["status"]=="incompatible"
    assert field in out["references"][0]["fields"]


@pytest.mark.parametrize("refs",[[],[dict(unit="old",verified=False,reason="missing receipt")]])
def test_missing_or_unverified_reference_is_not_a_pass(refs):
    out=retain_pair(target(),refs,["old"])
    assert out["status"]=="INCOMPLETE_EVIDENCE" and not out["retained_finite_screen"]


def test_known_blocker_is_retained_even_if_another_required_source_is_missing():
    out=retain_pair(target(),[reference()],["old","missing"])
    assert out["status"]=="BLOCKED_RETAINED_REFERENCE"
    assert not out["evidence_complete"] and out["blockers"]


def test_raw_failure_is_never_promoted():
    t=target();t["raw_finite_screen"]=False
    out=retain_pair(t,[reference(success=(False,False))],["old"])
    assert out["status"]=="RAW_SCREEN_FAILED" and not out["retained_finite_screen"]


@pytest.mark.parametrize("cost,blocked",[(15.,True),(15.0001,False)])
def test_exact_comparable_margin(cost,blocked):
    out=retain_pair(target(),[reference(costs=(cost,cost))],["old"])
    assert bool(out["blockers"])==blocked


def test_nonfinite_costs_and_margin_are_rejected():
    r=reference(costs=(float("nan"),11.))
    with pytest.raises(EvidenceError):retain_pair(target(),[r],["old"])
    t=target();t["margin"]=float("inf")
    with pytest.raises(EvidenceError):retain_pair(t,[reference()],["old"])


def test_duplicate_and_partial_policy_rejected():
    with pytest.raises(EvidenceError):retain_pair(target(),[reference(),reference()],["old"])
    r=reference();r["delayed"]=r["delayed"][:1]
    with pytest.raises(EvidenceError):retain_pair(target(),[r],["old"])


def test_order_invariance_and_inputs_immutable():
    a=reference("a");b=reference("b",success=(False,False))
    original=copy.deepcopy((a,b))
    assert retain_pair(target(),[a,b],["b","a"])==retain_pair(target(),[b,a],["a","b"])
    assert (a,b)==original


def test_file_hash_tamper_and_unregistered_path_fail(tmp_path):
    path=tmp_path/"evidence.json";path.write_text("{}",encoding="utf-8")
    pins={"evidence.json":hashlib.sha256(path.read_bytes()).hexdigest()}
    assert read_checked(tmp_path,"evidence.json",pins)==path
    path.write_text('{"audit_pass":true}',encoding="utf-8")
    with pytest.raises(EvidenceError):read_checked(tmp_path,"evidence.json",pins)
    with pytest.raises(EvidenceError):read_checked(tmp_path,"../outside",{"../outside":"0"*64})
    with pytest.raises(EvidenceError):read_checked(tmp_path,"evidence.json",{})


def test_missing_target_cannot_be_certified(tmp_path):
    reg=dict(schema="aistheion.retained-references.v1",target="new",
        required_units=["new","old"],sources=[])
    result=evaluate_registry(tmp_path,reg)
    assert result["status"]=="UNVERIFIED_TARGET" and result["retained_passes"]==0
    assert not result["scientific_admission"]


def test_digest_canonical_and_nested_difference():
    assert digest(dict(a=1,b=2))==digest(dict(b=2,a=1))
    assert differences(dict(task=dict(goal=1)),dict(task=dict(goal=2)))==["task.goal"]
