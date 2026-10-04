import numpy as np
import pytest
from aistheion.diagnostics.paired_utility import group_sampling, fit_probe, paired_metrics


def fixture():
    rng=np.random.default_rng(50);x=rng.normal(size=(18,200));y=rng.normal(size=(18,2))
    return {"x":x,"y":y,"group":np.repeat(["f1","f2","c","a"],[3,3,6,6]),
            "role":np.repeat(["fit","calibration","audit"],[6,6,6]),"valid":np.ones(18,bool)}


def test_group_sampler_excludes_invalid_and_balances_groups():
    d=fixture();d["valid"][0]=False
    ind,w=group_sampling(d["role"],d["group"],d["valid"])
    assert set(ind)=={1,2,3,4,5}
    assert np.isclose(w[d["group"][ind]=="f1"].sum(),.5)
    assert np.isclose(w[d["group"][ind]=="f2"].sum(),.5)


def test_sampler_rejects_shared_group_across_roles():
    d=fixture();d["group"][-1]="f1"
    with pytest.raises(ValueError,match="leakage"):
        group_sampling(d["role"],d["group"],d["valid"])


def test_audit_targets_cannot_change_fitting_or_selection():
    source,native=fixture(),fixture()
    first=fit_probe(source,native,"paired",50,checkpoints=(2,4))
    native["y"][native["role"]=="audit"]+=10000
    source["y"][source["role"]!="fit"]-=10000
    second=fit_probe(source,native,"paired",50,checkpoints=(2,4))
    assert first["checkpoints"]==second["checkpoints"]
    np.testing.assert_array_equal(first["predictions"]["native"],second["predictions"]["native"])


def test_native_fit_targets_unused_in_source_control():
    source,native=fixture(),fixture()
    first=fit_probe(source,native,"source",50,checkpoints=(2,))
    native["y"][native["role"]=="fit"]+=200
    second=fit_probe(source,native,"source",50,checkpoints=(2,))
    np.testing.assert_array_equal(first["predictions"]["native"],second["predictions"]["native"])


def test_centering_removes_only_group_bias_and_preserves_action_error():
    y=np.array([[0.,0.],[1.,0.],[2.,0.],[4.,0.]])
    g=np.array(["a","a","b","b"])
    scores=paired_metrics(y+np.repeat([[9.,8.],[3.,2.]],2,axis=0),y,g,np.ones(4,bool))
    assert scores["centered"]["episode_macro_rms"]==0
    assert scores["all"]["episode_macro_rms"]>0
