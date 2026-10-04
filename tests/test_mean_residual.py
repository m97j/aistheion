from itertools import combinations
import numpy as np
import pytest
import torch
from aistheion.diagnostics.mean_residual import (
    position_terms, subset_correction, error_decomposition, vector_summary, routing)


@pytest.mark.parametrize("size", [2,3,4])
def test_without_replacement_estimator_value_and_gradient(size):
    p = torch.tensor([[1.,3.],[5.,2.],[7.,-1.],[-3.,4.]],requires_grad=True)
    y = torch.tensor([[2.,4.],[3.,6.],[0.,1.],[2.,2.]],requires_grad=True)
    full = position_terms(p,y)["centered"]
    estimates = []
    for ids in combinations(range(4), size):
        estimates.append(subset_correction(4,size)*position_terms(p[list(ids)],y[list(ids)])["centered"])
    expected = torch.stack(estimates).mean()
    assert torch.allclose(full,expected,atol=1e-10)
    grad = torch.autograd.grad(full,p,retain_graph=True)[0]
    actual = torch.autograd.grad(expected,p,retain_graph=True)[0]
    assert torch.allclose(grad,actual,atol=1e-10)
    assert torch.autograd.grad(expected,y,allow_unused=True)[0] is None


def test_endpoint_gradient_decomposes_and_centered_ignores_common_shift():
    torch.manual_seed(55)
    p = torch.randn(9,2,requires_grad=True); y=torch.randn(9,2)
    terms=position_terms(p,y)
    ge=torch.autograd.grad(terms["endpoint"],p,retain_graph=True)[0]
    gs=torch.autograd.grad(terms["mean"]+terms["centered"],p)[0]
    assert torch.allclose(ge,gs,atol=1e-10)
    assert torch.allclose(terms["endpoint"],terms["mean"]+terms["centered"])
    shifted=position_terms(p+10,y)
    assert torch.allclose(terms["centered"],shifted["centered"],atol=1e-10)
    assert not torch.allclose(terms["mean"],shifted["mean"])


@pytest.mark.parametrize("n,m",[(1,1),(5,1),(3,4),(3.5,2),(5,True)])
def test_invalid_estimator_rejected(n,m):
    with pytest.raises(ValueError):subset_correction(n,m)


def test_group_decomposition_is_macro_not_row_weighted():
    p=np.array([[1.,0.],[-1.,0.],[4.,0.],[4.,0.],[4.,0.]])
    r=error_decomposition(p,np.zeros_like(p),np.array([0,0,1,1,1]))
    assert r["total_mse"]==8.5 and r["mean_mse"]==8 and r["centered_mse"]==.5
    assert r["identity_error"]==0


def test_gradient_variance_identity():
    x=np.array([[1.,3.],[4.,2.],[6.,7.]])
    r=vector_summary(x,np.ones(2))
    assert np.isclose(r["mean_squared_error"],r["empirical_bias_squared"]+2/3*r["sample_variance_trace"])


def test_engineering_routing_does_not_promote_adoption():
    sampler={k:{"base":{"mean_squared_error":v},"centered":{"mean_squared_error":v}}
             for k,v in (("full_group",10.),("independent49",1.),("diverse7x7",2.))}
    d={};c={}
    for s in (5114,5115):
        d[str(s)+"_base"]={"mean_mse":1}
        d[str(s)+"_centered"]={"mean_mse":3};c[str(s)+"_centered"]=-.5
    out=routing(sampler,d,c)
    assert out["priority"]=="qualify_group_diversity_only" and not out["scientific_adoption"]
    sampler["diverse7x7"]["centered"]["mean_squared_error"]=9
    assert routing(sampler,d,c)["priority"]=="qualify_mean_preservation_only"

