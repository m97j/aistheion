from copy import deepcopy
import numpy as np
import pytest
import torch
from test_displacement_h4 import setup
from aistheion.training.candidate_centered_h4 import (
    centered_position_loss, CandidateCenteredH4Trainer, components)
from aistheion.training.cached_h4 import core_outputs, frozen_hash
from aistheion.training.block_dynamics import module_hash


def sample():
    m, h, source = setup()
    native = deepcopy(source)
    for g in set(native["group"]):
        rows = np.flatnonzero(native["group"] == g)
        for key in ("belief", "anchor", "anchor_latent"):
            native[key][rows] = native[key][rows[0]]
    return m, h, source, native


def test_common_position_offsets_have_zero_gradient_and_labels_are_detached():
    torch.manual_seed(54)
    p = torch.randn(7, 2, requires_grad=True)
    y = torch.randn(7, 2, requires_grad=True)
    groups = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    valid = torch.ones(7, dtype=torch.bool)
    shift = torch.randn(2, 2, requires_grad=True)
    one = centered_position_loss(p, y, groups, valid)
    two = centered_position_loss(p + shift[groups], y + 7, groups, valid)
    assert torch.allclose(one, two, atol=1e-10)
    two.backward()
    assert y.grad is None
    assert p.grad.norm() > 0
    assert shift.grad.abs().max() < 1e-10


def test_independent_pairwise_identity_equal_group_weights_and_masked_nan():
    p = torch.tensor([[0., 0.], [2., 3.], [0., 1.], [3., 2.], [7., 4.],
                      [float("nan"), float("nan")]], requires_grad=True)
    y = torch.arange(12.).reshape(6, 2)
    g = torch.tensor([0, 0, 1, 1, 1, 1])
    valid = torch.tensor([True] * 5 + [False])
    loss = centered_position_loss(p, y, g, valid)
    pieces = []
    for take in (slice(0, 2), slice(2, 5)):
        e = p[take] - y[take]
        # mean(center(e)^2) = mean(pairwise(e_i-e_j)^2)/2.
        pieces.append((e[:, None]-e[None, :]).square().mean() / (2 * 256**2))
    assert torch.allclose(loss, torch.stack(pieces).mean())
    loss.backward()
    assert torch.equal(p.grad[-1], torch.zeros(2))
    assert torch.isfinite(p.grad).all()


@pytest.mark.parametrize("defect", ["shape", "groups", "mask", "empty", "singleton", "nan"])
def test_loss_rejects_invalid_inputs(defect):
    p = torch.ones(3, 2); y = p.clone()
    g = torch.zeros(3, dtype=torch.long); v = torch.ones(3, dtype=torch.bool)
    if defect == "shape": y = y[:2]
    if defect == "groups": g = g.float()
    if defect == "mask": v = v.long()
    if defect == "empty": v[:] = False
    if defect == "singleton": g[0] = 1
    if defect == "nan": p[0] = float("nan")
    with pytest.raises(ValueError):
        centered_position_loss(p, y, g, v)


@pytest.mark.parametrize("defect", ["audit", "belief", "anchor", "anchor_latent", "nan"])
def test_trainer_rejects_wrong_roles_and_nonshared_prefixes(defect):
    m, h, s, n = sample()
    if defect == "audit": n["role"][0] = "audit"
    elif defect == "nan": n["latent"][0, 0] = float("nan")
    else: n[defect][0, 0] += 1
    with pytest.raises(ValueError):
        CandidateCenteredH4Trainer(m, h, s, n, seed=54, weight=1, identity="test")


def test_full_groups_and_both_arms_share_sampler_and_domain_weight():
    m, h, s, n = sample()
    def make(w):
        return CandidateCenteredH4Trainer(deepcopy(m), h, s, n, seed=54, weight=w, identity="test")
    a, b = make(0), make(1)
    sizes = set()
    for _ in range(12):
        ba, ia = a.batch(); bb, ib = b.batch()
        assert ia == ib
        rows = ia[1]
        g = n["group"][rows[0]]
        assert rows == np.flatnonzero(n["group"] == g).tolist()
        sizes.add(len(rows))
    assert sizes == {2, 6}
    base, extra = components(a.model, h, ba)
    z, prop = core_outputs(a.model, ba["belief"], ba["actions"])
    source = ((z[:32]-ba["latent"][:32])**2).mean() + ((prop[:32]-ba["proprio"][:32])**2).mean()
    native = ((z[32:]-ba["latent"][32:])**2).mean() + ((prop[32:]-ba["proprio"][32:])**2).mean()
    assert torch.equal(base, .5 * source + .5 * native)
    extra.backward()
    assert any(p.grad is not None and p.grad.norm() > 0 for p in a.model.transition.parameters())
    assert all(p.grad is None for p in h.parameters())


@pytest.mark.parametrize("weight", [0., 1.])
def test_exact_recovery_and_dataset_bound_resume(weight):
    m, h, s, n = sample()
    def make(native=n):
        return CandidateCenteredH4Trainer(deepcopy(m), h, s, native, seed=54, weight=weight, identity="test")
    a = make(); frozen = frozen_hash(a.model); head = module_hash(h)
    a.update(); state = a.state_dict(); expected = a.update()
    b = make(); b.load_state_dict(state)
    assert b.update() == expected
    assert module_hash(a.model) == module_hash(b.model)
    assert frozen_hash(b.model) == frozen and module_hash(h) == head
    changed = deepcopy(n); changed["centroid"][0, 0] += 1
    with pytest.raises(ValueError):
        make(changed).load_state_dict(state)
    state["contract"]["domain_weights"] = [.4, .6]
    with pytest.raises(ValueError):
        b.load_state_dict(state)


def test_zero_weight_update_matches_explicit_base_optimizer():
    m, h, s, n = sample()
    def make():
        return CandidateCenteredH4Trainer(deepcopy(m), h, s, n, seed=54, weight=0, identity="test")
    a, b = make(), make()
    batch, indices = b.batch()
    z, prop = core_outputs(b.model, batch["belief"], batch["actions"])
    loss = sum(.5 * (((z[sl]-batch["latent"][sl])**2).mean()
                     + ((prop[sl]-batch["proprio"][sl])**2).mean())
               for sl in (slice(0, 32), slice(32, None)))
    b.optimizer.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in b.model.parameters() if p.requires_grad], 1.)
    b.optimizer.step()
    update = a.update()
    assert update["indices"] == indices and update["total"] == float(loss.detach())
    assert module_hash(a.model) == module_hash(b.model)

