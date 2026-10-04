"""Independent std-hinge algebra, gradient, masking and disabled-path checks."""
from copy import deepcopy
import math
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from aistheion.models import ModelConfig, AistheionModel
from aistheion.models import objectives
from aistheion.models.objectives import ObjectiveConfig, loss_terms
from aistheion.models.predictive import sigreg, variance_floor


@pytest.fixture(autouse=True)
def bounded_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_sample_variance_formula_and_analytic_gradient():
    x = torch.tensor([[[-.2, -2.], [.1, .5]],
                      [[.0, .0], [.2, .6]],
                      [[.2, 2.], [.3, .7]]], requires_grad=True)
    expected_loss = 0.
    expected_gradient = torch.zeros_like(x)
    batch, times, dims = x.shape
    for t in range(times):
        for d in range(dims):
            values = [float(x[b, t, d].detach()) for b in range(batch)]
            mean = sum(values) / batch
            sample_variance = sum((v - mean)**2 for v in values) / (batch - 1)
            std = math.sqrt(sample_variance + 1e-4)
            expected_loss += max(0., 1. - std) / (times * dims)
            if std < 1.:
                for b, value in enumerate(values):
                    expected_gradient[b, t, d] = -(value - mean) / ((batch - 1) * std * times * dims)
    actual = variance_floor(x)
    actual.backward()
    assert float(actual.detach()) == pytest.approx(expected_loss, rel=1e-6, abs=1e-7)
    torch.testing.assert_close(x.grad, expected_gradient, rtol=1e-6, atol=1e-7)
    # The [-2, 0, 2] feature is already above the floor and has no gradient.
    assert torch.equal(x.grad[:, 0, 1], torch.zeros(batch))


def test_times_do_not_replace_independent_batch_samples():
    # Every episode is identical, even though their observations vary over time.
    x = torch.arange(20.).reshape(1, 10, 2).expand(8, -1, -1)
    assert float(variance_floor(x)) == pytest.approx(.99, abs=2e-7)
    assert (x.flatten(0, 1).std(0) > 1).all()


def test_exact_collapse_is_stationary_but_small_deviations_have_outward_descent():
    collapsed = torch.zeros(4, 3, 2, requires_grad=True)
    loss = variance_floor(collapsed)
    loss.backward()
    assert float(loss.detach()) == pytest.approx(.99, abs=2e-7)
    assert torch.count_nonzero(collapsed.grad) == 0
    near = (torch.tensor([-.001, -.0005, .0005, .001]).reshape(4, 1, 1)
            .expand(4, 3, 2).clone().requires_grad_())
    variance_floor(near).backward()
    assert float((near.detach() * near.grad).sum()) < 0
    assert torch.isfinite(near.grad).all()


def test_variance_in_fp32_under_autocast_with_fp32_and_bf16_inputs():
    torch.manual_seed(811)
    values = torch.randn(4, 3, 5) * .05
    reference = values.clone().requires_grad_()
    expected = variance_floor(reference)
    expected.backward()
    actual_input = values.clone().requires_grad_()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual = variance_floor(actual_input)
    actual.backward()
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_input.grad, reference.grad, rtol=0, atol=0)
    low = values.to(torch.bfloat16).requires_grad_()
    promoted = low.detach().float().requires_grad_()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        low_loss = variance_floor(low)
    promoted_loss = variance_floor(promoted)
    low_loss.backward()
    promoted_loss.backward()
    assert low_loss.dtype == torch.float32
    torch.testing.assert_close(low_loss, promoted_loss, rtol=0, atol=0)
    torch.testing.assert_close(low.grad, promoted.grad.to(torch.bfloat16), rtol=0, atol=0)


class EmbeddingFixture(torch.nn.Module):
    def __init__(self, embeddings):
        super().__init__()
        self.embeddings = torch.nn.Parameter(embeddings)

    def forward_latent(self, rgb, proprio, actions, *, action_conditioning=True, observation_mask=None):
        return {'embeddings': self.embeddings, 'next_latent': self.embeddings[:, :-1],
                'target_latent': self.embeddings[:, 1:], 'policy': torch.zeros_like(actions),
                'belief': self.embeddings[:, :-1]}


def test_padding_and_singleton_tail_times_excluded_from_variance_loss():
    torch.manual_seed(921)
    embeddings = torch.randn(3, 4, 2) * .05
    model = EmbeddingFixture(embeddings)
    valid = torch.tensor([[True, True, False], [True, True, True], [True, True, False]])
    batch = {'rgb': torch.zeros(3, 4, 3, 8, 8), 'proprio': torch.zeros(3, 4, 2),
             'actions': torch.zeros(3, 3, 2), 'transition_mask': valid}
    objective = ObjectiveConfig(name='latent_sigreg', variance_weight=1., sigreg_projections=8)
    _, metrics = loss_terms(model, batch, 1., 0., objective)
    expected = variance_floor(embeddings[:, :3])
    torch.testing.assert_close(metrics['variance_floor'], expected)
    metrics['variance_floor'].backward()
    assert torch.count_nonzero(model.embeddings.grad[:, 3]) == 0
    changed = embeddings.clone()
    changed[:, 3] = torch.tensor([[1000., 2000.], [-3000., 4000.], [5000., -6000.]])
    _, other = loss_terms(EmbeddingFixture(changed), batch, 1., 0., objective)
    torch.testing.assert_close(other['variance_floor'], expected, rtol=0, atol=0)


def test_disabled_variance_preserves_old_loss_gradients_rng_and_metric_keys(monkeypatch):
    model = AistheionModel(ModelConfig(image_size=8, patch_size=8, width=8, heads=1,
        spatial_layers=1, temporal_layers=1, vision_pool='mean', latent_dim=4, latent_hidden_dim=8))
    old_model = deepcopy(model)
    batch = {'rgb': torch.rand(3, 4, 3, 8, 8), 'proprio': torch.rand(3, 4, 2),
             'actions': torch.rand(3, 3, 2)}
    def forbidden(*args, **kwargs):
        pytest.fail('disabled variance function was evaluated')
    monkeypatch.setattr(objectives, 'variance_floor', forbidden)
    torch.manual_seed(211)
    loss, metrics = loss_terms(model, batch, 1., 0., ObjectiveConfig(name='latent_sigreg', sigreg_projections=8))
    loss.backward()
    actual_rng = torch.get_rng_state()
    torch.manual_seed(211)
    old_out = old_model.forward_latent(**batch)
    old_prediction = (old_out['next_latent'].float() - old_out['target_latent'].float()).square().mean()
    old_loss = old_prediction + .09 * sigreg(old_out['embeddings'], projections=8)
    old_loss.backward()
    torch.testing.assert_close(loss, old_loss, rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), actual_rng, rtol=0, atol=0)
    assert 'variance_floor' not in metrics
    for (name, parameter), (old_name, old_parameter) in zip(model.named_parameters(), old_model.named_parameters()):
        assert name == old_name
        if parameter.grad is None:
            assert old_parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, old_parameter.grad, rtol=0, atol=0)


def test_active_component_enters_total_at_declared_weight():
    embeddings = torch.randn(3, 4, 2) * .05
    model = EmbeddingFixture(embeddings)
    batch = {'rgb': torch.zeros(3, 4, 3, 8, 8), 'proprio': torch.zeros(3, 4, 2),
             'actions': torch.zeros(3, 3, 2)}
    objective = ObjectiveConfig(name='latent_sigreg', variance_weight=2., sigreg_projections=8)
    total, metrics = loss_terms(model, batch, .5, .25, objective)
    expected = .5 * (metrics['latent_prediction'] + .09 * metrics['sigreg'] + 2. * metrics['variance_floor']) + .25 * metrics['bc']
    torch.testing.assert_close(total, expected, rtol=0, atol=0)


@pytest.mark.parametrize('kwargs', [{'variance_weight': -1}, {'variance_weight': float('nan')},
    {'variance_weight': True}, {'variance_target_std': 0}, {'variance_epsilon': 0},
    {'variance_epsilon': float('inf')}])
def test_invalid_variance_configuration_rejected(kwargs):
    with pytest.raises(ValueError, match='variance'):
        ObjectiveConfig(name='latent_sigreg', **kwargs)


def test_invalid_embedding_or_singleton_and_nonlatent_objective_rejected():
    for x in (torch.zeros(1, 3, 2), torch.zeros(2, 0, 2), torch.zeros(2, 2, dtype=torch.int64),
              torch.full((3, 2, 2), float('nan'))):
        with pytest.raises(ValueError, match='variance'):
            variance_floor(x)
    with pytest.raises(ValueError, match='requires latent_sigreg'):
        ObjectiveConfig(name='pixel', variance_weight=1)


def test_optional_hydra_preset_is_explicit_and_defaults_stay_disabled():
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base='1.3', config_dir=str(root / 'configs')):
        cfg = OmegaConf.to_container(compose(config_name='train', overrides=[
            'objective=latent_sigreg_variance', 'stage=latent_pretrain']), resolve=True)
    selected = ObjectiveConfig(**cfg['objective'])
    assert selected.variance_weight == 1
    assert selected.variance_target_std == 1
    assert selected.variance_epsilon == 1e-4
    assert selected.sigreg_weight == .09
    assert ObjectiveConfig(name='latent_sigreg').variance_weight == 0
