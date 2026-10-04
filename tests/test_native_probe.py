"""Real-history, permitted-cost and fixed-bank scoring checks."""
import numpy as np
import pytest
from aistheion.diagnostics.native_probe import history_features,probe_inputs,image_action_cost,score_case
from aistheion.diagnostics.block_support import temporal_examples

def test_history_matches_corpus_contract_without_future():
    c=np.arange(14.).reshape(7,2)*5;p=c/256-1;a=np.arange(12.).reshape(6,2)/100
    ref=temporal_examples(c,np.ones(7,bool),p,a,4)["history"][0]
    np.testing.assert_array_equal(history_features(c[:3],p[:3],a[:2]),ref)

@pytest.mark.parametrize("n",[0,1,2,4])
def test_missing_or_extra_history_not_synthesized(n):
    with pytest.raises(ValueError):history_features(np.zeros((n,2)),np.zeros((n,2)),np.zeros((max(n-1,0),2)))

def test_no_coordinate_arm_for_short_history():
    arms=probe_inputs(np.zeros(192),np.zeros((43,4,2)))
    assert set(arms)=={"belief_history","belief_first","belief_future"}
    assert all(x.shape==(43,200) for x in arms.values())

def test_action_changes_do_not_change_history_or_first_action():
    a=np.zeros((43,4,2));base=probe_inputs(np.ones(192),a,np.arange(18.))
    a[:,1:]=.5;new=probe_inputs(np.ones(192),a,np.arange(18.))
    for k in ("belief_history","coordinate_history","belief_first"):
        np.testing.assert_array_equal(base[k],new[k])
    assert not np.array_equal(base["belief_future"],new["belief_future"])

def test_score_centroid_and_physics_remain_distinct():
    pred=np.array([[0.,0.],[10.,0.],[20.,0.]])
    rel=np.zeros((3,4,2));dist=np.array([3.,7.,1.])
    score=score_case(pred,pred,np.zeros(2),np.array([10.,0.]),rel,dist,count=3)
    assert score["mse"]==0
    assert score["ranking"]["selected_indices"]["predicted"]==1
    assert score["ranking"]["physical_regret"]["predicted_choice"]==6

def test_uniform_offset_error_not_misread_as_action_error():
    y=np.arange(10.).reshape(5,2)
    score=score_case(y+4,y,np.zeros(2),np.ones(2),np.zeros((5,4,2)),np.arange(5.),count=5)
    assert score["mse"]==32 and score["centered_mse"]==0

def test_secondary_candidates_excluded_from_primary():
    p=np.zeros((43,2));y=p.copy();y[41:]=1e6
    score=score_case(p,y,np.zeros(2),np.ones(2),np.zeros((43,4,2)),np.arange(43.))
    assert score["mse"]==0 and score["ranking"]["candidates"]==41

def test_cost_translation_equivariance_and_penalty():
    d=np.array([[1.,2.],[2.,3.]]);r=np.zeros((2,4,2));r[1]=1
    base=image_action_cost(d,np.array([10.,20.]),np.array([11.,22.]),r)
    moved=image_action_cost(d,np.array([110.,120.]),np.array([111.,122.]),r)
    np.testing.assert_array_equal(base,moved)
    assert base[0]==0 and base[1]>.001
