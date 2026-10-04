import numpy as np
import pytest
from aistheion.diagnostics.candidate_response import (
    response,aggregate_response,mean_residual_swaps,cost_summary,routing)


def test_centering_removes_offsets_but_retains_response_shrinkage():
    y=np.array([[0.,0.],[2.,4.],[4.,2.]])
    r=response(.1*y+100,y)
    assert r["spread_ratio"]==pytest.approx(.1)
    assert r["explained_fraction"]==pytest.approx(.19)
    assert r["cosine"]==pytest.approx(1)
    assert response(y+200,y)["centered_error"]==pytest.approx(0)


def test_swaps_reconstruct_and_separate_mean_and_residual():
    y=np.arange(12).reshape(4,3).astype(float);p=.2*y+17
    x=mean_residual_swaps(p,y)
    np.testing.assert_allclose(x["pred_mean_pred_residual"],p)
    np.testing.assert_allclose(x["true_mean_true_residual"],y)
    np.testing.assert_allclose(x["pred_mean_true_residual"].mean(0),p.mean(0))
    assert response(x["true_mean_pred_residual"],y)["spread_ratio"]==pytest.approx(.2)


def test_equal_group_aggregation_does_not_weight_candidate_count():
    a=response(np.array([[0.],[1.]]),np.array([[0.],[2.]]))
    b=response(np.repeat(np.array([[0.],[2.]]),5,axis=0),np.repeat(np.array([[0.],[2.]]),5,axis=0))
    out=aggregate_response([a,b])
    assert out["prediction_energy"]==pytest.approx((.25+1)/2)


def test_physical_labels_do_not_determine_selected_action():
    c=np.array([.2,.1,.1]);a=cost_summary(c,[1.,5.,0.]);b=cost_summary(c,[5.,0.,9.])
    assert a["selected"]==b["selected"]==1
    assert a["regret"]==5 and b["regret"]==0
    assert a["top_two_margin"]==0 and a["near_tied_minimum_1e7"]==2


def test_constant_candidates_have_explicit_undefined_ratios():
    out=response(np.ones((3,2)),np.ones((3,2)))
    assert out["spread_ratio"] is out["explained_fraction"] is out["cosine"] is None


@pytest.mark.parametrize("value",[np.ones((1,2)),np.array([[1.,2.],[np.nan,0.]])])
def test_bad_candidate_inputs_rejected(value):
    with pytest.raises(ValueError):response(value,value)


def test_routing_is_not_an_adoption_gate():
    actual={"explained_fraction":.6};weak={"spread_ratio":.1};responsive={"spread_ratio":.9}
    assert routing(actual,weak,responsive)=="qualify_candidate_centered_supervision"
    assert routing({"explained_fraction":.4},weak,responsive)=="requalify_readout_candidate_information"
