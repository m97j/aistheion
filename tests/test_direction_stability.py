import numpy as np
import pytest
from aistheion.diagnostics.direction_stability import fixed_folds,select_groups,slope_summary


def test_fold_identity_invariant_to_order_and_candidate_count():
    g=np.repeat(["a","b","c","d","e","f","g","h"],[1,2,3,4,5,6,7,8])
    assert fixed_folds(g)==fixed_folds(g[::-1])==fixed_folds(np.unique(g))
    folds=fixed_folds(g)
    assert sorted(sum(folds,[]))==sorted(set(g))
    assert [len(f) for f in folds]==[2]*4


def test_entire_candidate_family_stays_in_partition():
    d={"group":np.array(["a","b","a","c","b"]),"role":np.array(["fit"]*5),
       "value":np.arange(10).reshape(5,2)}
    selected=select_groups(d,["a","c"])
    np.testing.assert_array_equal(selected["value"],d["value"][[0,2,3]])
    selected["value"][0]=99
    assert d["value"][0,0]==0


@pytest.mark.parametrize("keys",[[],["unknown"],["a","a"]])
def test_invalid_group_subset(keys):
    d={"group":np.array(["a","b"]),"role":np.array(["fit"]*2)}
    with pytest.raises(ValueError):select_groups(d,keys)


def test_calibration_cannot_enter_partition():
    d={"group":np.array(["a","b"]),"role":np.array(["fit","calibration"])}
    with pytest.raises(ValueError):select_groups(d,["a"])


def test_harm_concentration_uses_groups_not_rows():
    s=slope_summary([[1,-1,-1],[3,-1,-1],[-2,-1,-1],[-4,-1,1]])
    assert s["harmful_absolute_mean_groups"]==2
    assert s["absolute_mean_harm_top_quartile_share"]==.75
    assert s["all_three_descent_groups"]==1
    np.testing.assert_array_equal(s["macro_slopes"],[-.5,-1,-.5])
    assert slope_summary([[-1,-1,-1]])["absolute_mean_harm_top_quartile_share"]==0


@pytest.mark.parametrize("groups,count",[([],4),([1,2,3],2),(["a","b"],3),(["a","b"],1)])
def test_invalid_fold_arguments(groups,count):
    with pytest.raises(ValueError):fixed_folds(groups,count)
