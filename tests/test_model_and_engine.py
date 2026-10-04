from dataclasses import asdict, replace
import json
import random
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from aistheion.model import (ModelConfig, AistheionModel, gated_delta_scan,
                                    loss_terms, unique_parameters)
from aistheion.engine import Trainer, seed_all, precision_context, digest_json
from aistheion.fixtures import generate_fixture_dataset
from aistheion.data import WindowDataset
from aistheion.campaign import assess_campaign
from aistheion.contracts import ActorObservation, NullPlanner, PlannerRequest


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(2)
    seed_all(11)


def config(kind="attention"):
    return ModelConfig(width=16, heads=2, spatial_layers=1, temporal_layers=2, temporal=kind)


def batch():
    return {"rgb": torch.rand(2, 5, 3, 32, 32), "proprio": torch.rand(2, 5, 2),
            "actions": torch.rand(2, 4, 2)*2-1}


def test_delta_gradient_finite_difference():
    q = torch.randn(1, 3, 1, 2, dtype=torch.float64, requires_grad=True)
    k = F.normalize(torch.randn_like(q), dim=-1).requires_grad_()
    v = torch.randn_like(q, requires_grad=True)
    a = torch.rand(1, 3, 1, dtype=torch.float64, requires_grad=True)
    b = torch.rand_like(a, requires_grad=True)
    s = torch.randn(1, 1, 2, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda *args: gated_delta_scan(*args)[0], (q,k,v,a,b,s),
                                    eps=1e-6, atol=2e-5, rtol=2e-4)


def test_delta_matches_independent_matrix_equation_and_vjp():
    q, k, v = [torch.randn(1, 3, 2, 4, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    a, b = [torch.rand(1, 3, 2, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    inputs = (q, k, v, a, b)
    actual, actual_state = gated_delta_scan(*inputs)
    state = torch.zeros(1,2,4,4,dtype=torch.float64)
    out=[]
    for i in range(3):
        kt = k[:,i].unsqueeze(-1)
        vt = v[:,i].unsqueeze(-1)
        update = torch.eye(4, dtype=torch.float64) - b[:,i,:,None,None] * kt @ kt.transpose(-1,-2)
        state = a[:,i,:,None,None] * state @ update + b[:,i,:,None,None] * vt @ kt.transpose(-1,-2)
        out.append((state @ q[:,i].unsqueeze(-1)).squeeze(-1))
    expected = torch.stack(out, 1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_state, state)
    cotangent = torch.randn_like(actual)
    ga = torch.autograd.grad((actual*cotangent).sum(), inputs, retain_graph=True)
    ge = torch.autograd.grad((expected*cotangent).sum(), inputs)
    for first, second in zip(ga,ge):
        torch.testing.assert_close(first,second)


@pytest.mark.parametrize("kind", ["attention", "gru", "hybrid"])
def test_streaming_matches_full_prefix_and_episode_reset(kind):
    model = AistheionModel(config(kind)).eval()
    data = batch()
    rgb, prop, action = data["rgb"][:,:4], data["proprio"][:,:4], data["actions"]
    with torch.no_grad():
        full, pi, _ = model.observe(rgb, prop, action)
        cache, parts = None, []
        for t in range(4):
            belief, _, cache = model.observe(rgb[:,t:t+1], prop[:,t:t+1], action[:,t:t+1], cache)
            parts.append(belief)
        torch.testing.assert_close(full, torch.cat(parts,1), atol=2e-5, rtol=2e-5)
        reset, _, _ = model.observe(rgb[:,:1], prop[:,:1], action[:,:1], None)
        torch.testing.assert_close(reset, full[:,:1], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("kind", ["attention", "gru", "hybrid"])
def test_no_future_observation_or_current_action_leakage(kind):
    model = AistheionModel(config(kind)).eval()
    data = batch()
    first = model(**data)
    changed = {k:v.clone() for k,v in data.items()}
    changed["rgb"][:,2:] = torch.rand_like(changed["rgb"][:,2:])
    changed["proprio"][:,2:] += 5
    changed["actions"][:,1:] *= -1
    second = model(**changed)
    torch.testing.assert_close(first["policy"][:,:2], second["policy"][:,:2], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(first["next_proprio"][:,1],second["next_proprio"][:,1])


def test_action_condition_and_open_loop_gradients():
    model = AistheionModel(config("hybrid"))
    belief = torch.randn(2,16,requires_grad=True)
    actions = torch.randn(2,4,2,requires_grad=True)
    out = model.imagine(belief,actions)
    g = torch.autograd.grad(out["proprio"][:,-1].sum(),(belief,actions))
    assert all(torch.isfinite(x).all() and x.abs().sum()>0 for x in g)
    assert g[1][:,0].abs().sum()>0  # early action affects later rollout


@pytest.mark.parametrize("kind", ["attention", "gru", "hybrid"])
def test_bf16_loss_and_gradient_agree_with_fp32(kind):
    model = AistheionModel(config(kind))
    data = batch()
    full,_=loss_terms(model,data)
    full.backward()
    grad = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    model.zero_grad(set_to_none=True)
    with precision_context("cpu","bf16"):
        reduced,_=loss_terms(model,data)
    reduced.backward()
    lowgrad=torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    assert torch.isfinite(lowgrad).all()
    assert abs(full.item()-reduced.item())/max(abs(full.item()),1e-6)<.025
    assert (grad-lowgrad).norm()/grad.norm()<.08


@pytest.mark.parametrize("kind", ["attention", "gru", "hybrid"])
def test_every_module_receives_finite_gradient(kind):
    model=AistheionModel(config(kind))
    loss,_=loss_terms(model,batch())
    loss.backward()
    for name,p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum()>0, name


def dataset(tmp_path):
    manifest=generate_fixture_dataset(tmp_path/"fixture",episodes=10,horizon=8,seed=9)
    return WindowDataset(manifest,"train",4,normalize=False)


@pytest.mark.parametrize("kind,precision",[("attention","fp32"),("gru","fp32"),("hybrid","fp32"),("hybrid","bf16")])
def test_exact_resume_including_optimizer_sampler_and_rng(tmp_path,kind,precision):
    ds=dataset(tmp_path)
    model=AistheionModel(config(kind))
    uninterrupted=Trainer(model,ds,seed=99,batch_size=4,lr=.001,precision=precision)
    for _ in range(2): uninterrupted.step()
    checkpoint=tmp_path/"checkpoint.pt"
    uninterrupted.save(checkpoint)
    expected=[uninterrupted.step()["total"] for _ in range(3)]
    expected_rng=(random.random(),np.random.rand(),torch.rand(2))
    seed_all(678)
    resumed=Trainer(AistheionModel(config(kind)),ds,seed=99,batch_size=4,lr=.001,precision=precision)
    resumed.resume(checkpoint)
    actual=[resumed.step()["total"] for _ in range(3)]
    assert actual == expected
    for p,q in zip(model.parameters(),resumed.model.parameters()):
        assert torch.equal(p,q)
    assert resumed.stream.cursor==uninterrupted.stream.cursor
    assert resumed.stream.epoch==uninterrupted.stream.epoch
    assert random.random()==expected_rng[0]
    assert np.random.rand()==expected_rng[1]
    assert torch.equal(torch.rand(2),expected_rng[2])
    with pytest.raises(FileExistsError): resumed.save(checkpoint)


def test_resume_rejects_preprocessing_change(tmp_path):
    ds=dataset(tmp_path)
    t=Trainer(AistheionModel(config()),ds)
    t.save(tmp_path/"state.pt")
    changed=WindowDataset(ds.path,"train",4,normalize=True)
    other=Trainer(AistheionModel(config()),changed)
    with pytest.raises(ValueError,match="resume contract"):
        other.resume(tmp_path/"state.pt")


def test_overfit_fixed_batch():
    model=AistheionModel(config("hybrid"))
    data=batch()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    first=float(loss_terms(model,data)[0].detach())
    for _ in range(60):
        opt.zero_grad()
        loss,_=loss_terms(model,data)
        loss.backward()
        opt.step()
    last=float(loss_terms(model,data)[0].detach())
    assert last < .4*first, (first,last)


def test_unique_count_and_cap():
    model=AistheionModel(config())
    count=unique_parameters(model)
    model.shared=model.policy
    assert unique_parameters(model)==count
    with pytest.raises(ValueError,match="cap"):
        AistheionModel(replace(config(),max_parameters=5))


def test_cem_deterministic_bounded_and_uses_learned_dynamics():
    from aistheion.planning import cem_plan
    model=AistheionModel(config()).eval()
    belief=torch.randn(1,16)
    goal=torch.rand(1,3,32,32)
    a=cem_plan(model,belief,goal,candidates=8,elites=2,iterations=2,seed=6)
    b=cem_plan(model,belief,goal,candidates=8,elites=2,iterations=2,seed=6)
    assert torch.equal(a,b) and a.abs().max()<=1 and a.shape==(4,2)
    with pytest.raises(ValueError):
        model.observe(torch.rand(1,1,3,32,32),torch.rand(1,1,2),torch.rand(1,1,2),[])


def test_actor_allowlist_and_stub():
    with pytest.raises(ValueError,match="allowlist"):
        ActorObservation.from_payload({"rgb":np.zeros((3,32,32),np.uint8),"proprio":np.zeros(2),
          "timestamp":0.,"episode_id":"x","step_id":0,"hidden_state":np.ones(2)})
    assert NullPlanner().propose(PlannerRequest(np.zeros(8),"goal","stub",0))=="local-policy"


def test_campaign_refuses_cpu_fixture_and_duplicate_parents():
    profile={"runtime":{"device":"cpu"},"evidence_tier":"engineering_fixture", "measured_steps":31,
             "contract":{"model":asdict(config()),"dataset_hash":"x"}, "unique_total_parameters":100,
             "mean_step_seconds":.1}
    profile["profile_hash"]=digest_json(profile)
    jobs=[{"job_id":"parent","profile_id":"p","model":asdict(config()),"dataset_hash":"x"}]*2
    result=assess_campaign({"factorial_count":1,"jobs":jobs}, {"p":profile})
    assert result["status"]=="not-frozen"
    reasons=" ".join(result["blocking_reasons"])
    assert "CPU" in reasons and "duplicate" in reasons and "public-data" in reasons
