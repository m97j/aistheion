"""Exercise recovery semantics with the real CPU GradScaler, not CUDA claims."""
import torch
import pytest
from aistheion.data import WindowDataset
from aistheion.fixtures import generate_fixture_dataset
from aistheion.model import ModelConfig, AistheionModel
from aistheion.training.engine import Trainer, seed_all


def make(tmp_path, *, max_retries=2):
    torch.set_num_threads(2)
    manifest = generate_fixture_dataset(tmp_path/'data', episodes=12, horizon=12, seed=4)
    dataset = WindowDataset(manifest, 'train', 4, normalize=False)
    seed_all(11)
    trainer = Trainer(AistheionModel(ModelConfig(width=16, heads=2, spatial_layers=1,
                       temporal_layers=1)), dataset, batch_size=2, accumulation_steps=2,
                       amp_max_retries=max_retries, scheduler='cosine', total_steps=4)
    # CPU scaler tests the same public skip/backoff API without claiming FP16 hardware.
    trainer.scaler = torch.amp.GradScaler('cpu', init_scale=128.)
    return trainer


def test_overflow_replays_same_update_and_advances_once(tmp_path):
    trainer = make(tmp_path)
    initial = {k:v.clone() for k,v in trainer.model.state_dict().items()}
    state = trainer.state_dict()
    counter = [0]
    def overflow_once(grad):
        counter[0] += 1
        return torch.full_like(grad, float('inf')) if counter[0] == 1 else grad
    handle = next(trainer.model.parameters()).register_hook(overflow_once)
    actual = trainer.step()
    handle.remove()
    final = {k:v.clone() for k,v in trainer.model.state_dict().items()}
    sampler = trainer.stream.state_dict()
    trainer.model.load_state_dict(initial)
    # state_dict optimizer tensors are populated only after the first successful step.
    trainer.load_state_dict(state)
    trainer.scaler = torch.amp.GradScaler('cpu', init_scale=64.)
    expected = trainer.step()
    assert actual['amp_overflow_retries'] == 1
    assert actual['step'] == expected['step'] == 1
    assert actual['total'] == expected['total'] and actual['lr'] == expected['lr']
    assert actual['retried_transition_frames'] == actual['transition_frames']
    assert trainer.stream.cursor == sampler['cursor']
    for key, value in trainer.model.state_dict().items():
        assert torch.equal(value, final[key]), key


def test_persistent_overflow_is_bounded_and_does_not_advance(tmp_path):
    trainer = make(tmp_path, max_retries=1)
    initial = {k:v.clone() for k,v in trainer.model.state_dict().items()}
    initial_cursor = trainer.stream.cursor
    initial_epoch = trainer.scheduler.last_epoch
    handle = next(trainer.model.parameters()).register_hook(lambda grad: torch.full_like(grad, float('inf')))
    with pytest.raises(FloatingPointError, match='retry budget exhausted'):
        trainer.step()
    handle.remove()
    assert trainer.step_number == 0 and not trainer.optimizer.state
    assert trainer.scheduler.last_epoch == initial_epoch and trainer.stream.cursor == initial_cursor
    for key, value in trainer.model.state_dict().items():
        assert torch.equal(value, initial[key]), key


def test_fp32_nonfinite_gradient_is_a_hard_error(tmp_path):
    trainer = make(tmp_path)
    trainer.scaler = torch.amp.GradScaler('cpu', enabled=False)
    handle = next(trainer.model.parameters()).register_hook(lambda grad: torch.full_like(grad, float('nan')))
    with pytest.raises(FloatingPointError, match='nonfinite unscaled gradients'):
        trainer.step()
    handle.remove()
    assert trainer.step_number == 0 and not trainer.optimizer.state
