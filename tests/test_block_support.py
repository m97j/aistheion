"""Leakage, temporal alignment and episode weighting checks for support probes."""
import numpy as np
import pytest
import torch
from aistheion.diagnostics.block_support import (
    temporal_examples,fit_normalization,episode_mse,score_prediction,bootstrap_gain,select_probe)

def fixture():
    c=np.c_[np.arange(13.)*3,np.arange(13.)*2]
    p=c/256-1;a=np.c_[np.arange(12.),np.arange(12.)]/100
    return c,np.ones(13,dtype=bool),p,a

def test_endpoint_and_history_alignment():
    c,v,p,a=fixture();d=temporal_examples(c,v,p,a,4)
    assert d["anchor"].tolist()==[2,6]
    np.testing.assert_array_equal(d["target"],np.repeat([[12.,8.]],2,axis=0))
    np.testing.assert_allclose(d["future"][0],(a[2:6]-p[2]).ravel())

def test_future_images_cannot_enter_history():
    c,v,p,a=fixture();base=temporal_examples(c,v,p,a,4)
    c[3:]+=70;new=temporal_examples(c,v,p,a,4)
    np.testing.assert_array_equal(base["history"][0],new["history"][0])
    np.testing.assert_array_equal(base["future"][0],new["future"][0])
    assert not np.array_equal(base["target"][0],new["target"][0])

def test_future_actions_do_not_rewrite_observed_features():
    c,v,p,a=fixture();base=temporal_examples(c,v,p,a,4)
    a[2:]+=1;new=temporal_examples(c,v,p,a,4)
    np.testing.assert_array_equal(base["history"][0],new["history"][0])
    assert not np.array_equal(base["future"][0],new["future"][0])

@pytest.mark.parametrize("bad",[0,1,2,6])
def test_invalid_history_or_endpoint_rejects_anchor(bad):
    c,v,p,a=fixture();v[bad]=False;d=temporal_examples(c,v,p,a,4)
    assert d is None or 2 not in d["anchor"]

def test_fit_normalization_ignores_calibration_and_audit():
    x=np.arange(20.).reshape(10,2);y=x.copy();fit=np.arange(4)
    before=fit_normalization(x,y,fit);x[4:]+=1e6;y[4:]-=1e6
    for b,a in zip(before,fit_normalization(x,y,fit)):np.testing.assert_array_equal(a,b)

def test_episode_macro_score_does_not_weight_long_episode_as_many_trials():
    y=np.zeros((10,2));p=y.copy();p[0,0]=10
    e=np.array(["short"]+["long"]*9)
    s=score_prediction(p,y,e)
    assert s["episode_macro_rms"]==pytest.approx(np.sqrt(50))
    assert s["pooled_rms"]==pytest.approx(np.sqrt(10))

def test_paired_bootstrap_known_gain_and_identity():
    b={"a":4.,"b":8.};a={"a":2.,"b":4.}
    s=bootstrap_gain(b,a,repeats=50)
    assert s["gain"]==.5 and s["bootstrap_95_interval"]==[.5,.5]
    with pytest.raises(ValueError):bootstrap_gain(b,{"a":2.})

def test_probe_rejects_episode_role_leakage():
    with pytest.raises(ValueError,match="episode leakage"):
        select_probe(np.ones((3,2)),np.ones((3,2)),["fit","calibration","audit"],["same"]*3,4,steps=250)

def test_probe_repeat_and_query_preserve_fit_selection():
    torch.set_num_threads(2)
    rng=np.random.default_rng(4);x=rng.normal(size=(60,3));y=x[:,:2]*7
    roles=np.repeat(["fit","calibration","audit"],20);episodes=np.repeat(["a","b","c","d","e","f"],10)
    q=x.copy();q[:,2]+=2
    a,_=select_probe(x,y,roles,episodes,4,steps=250,queries={"q":q})
    b,_=select_probe(x,y,roles,episodes,4,steps=250,queries={"q":q})
    for k in a:
        assert a[k]["selected"]==b[k]["selected"]
        np.testing.assert_array_equal(a[k]["prediction"],b[k]["prediction"])
        np.testing.assert_array_equal(a[k]["queries"]["q"],b[k]["queries"]["q"])
