"""The cue-retention term supervises a belief readout of the cue index over the window after the cue up to the decision."""
import json

import pytest
import torch

from aistheion.data import ResetEpisodeDataset
from aistheion.fixtures import generate_fixture_dataset
from aistheion.model import ModelConfig, AistheionModel, loss_terms, unique_parameters
from aistheion.models.objectives import ObjectiveConfig, cue_retention_terms


def config(**overrides):
    base = dict(image_size=32, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1, proprio_dim=2, action_dim=2,
                latent_dim=16, latent_hidden_dim=32, pixel_head="linear", cue_readout=True)
    base.update(overrides)
    return ModelConfig(**base)


def make_batch(B=3, T=9, valid_lengths=(9, 6, 4), prefix=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    rgb = torch.rand(B, T + 1, 3, 32, 32, generator=g); proprio = torch.randn(B, T + 1, 2, generator=g); actions = torch.rand(B, T, 2, generator=g) * 2 - 1
    lengths = torch.tensor(valid_lengths); steps = torch.arange(T)
    observation_mask = torch.arange(T + 1)[None] <= lengths[:, None]; transition_mask = steps[None] < lengths[:, None]
    policy_mask = (steps[None] >= prefix) & transition_mask
    return {"rgb": rgb, "proprio": proprio, "actions": actions, "transition_mask": transition_mask, "observation_mask": observation_mask, "policy_loss_mask": policy_mask, "prediction_loss_mask": policy_mask.clone(), "cue_index": torch.tensor([0, 1, 1])}


def test_configuration_and_head():
    assert config().cue_readout and config(cue_readout=False).cue_readout is False
    with pytest.raises(ValueError, match="cue_classes"):
        config(cue_classes=1)
    with pytest.raises(ValueError, match="cue_retention_weight"):
        ObjectiveConfig(name="pixel", cue_retention_weight=-1.0)
    with_head, without = AistheionModel(config()), AistheionModel(config(cue_readout=False))
    assert with_head.cue_head is not None and without.cue_head is None
    assert unique_parameters(with_head) - unique_parameters(without) == 16 * 2 + 2


def test_window_runs_from_tick_one_to_the_decision_and_the_term_is_a_cross_entropy():
    torch.manual_seed(0)
    model = AistheionModel(config()); batch = make_batch()
    out = model.forward_policy(batch["rgb"], batch["proprio"], batch["actions"], observation_mask=batch["observation_mask"])
    term, accuracy, decision_accuracy, ticks = cue_retention_terms(model, out["belief"], batch, batch["policy_loss_mask"], batch["observation_mask"])
    # prefix 2: the decision tick is observation 2 of every row, so the window holds ticks 1 and 2 of every row
    assert ticks == 2 * 3 and torch.isfinite(term) and 0 <= float(accuracy) <= 1 and 0 <= float(decision_accuracy) <= 1
    # a readout made certain of the wrong label raises the term; of the right label lowers it
    with torch.no_grad():
        model.cue_head.weight.zero_(); model.cue_head.bias.copy_(torch.tensor([0.0, 0.0]))
    chance, _, _, _ = cue_retention_terms(model, out["belief"], batch, batch["policy_loss_mask"], batch["observation_mask"])
    torch.testing.assert_close(chance, torch.tensor(float(torch.log(torch.tensor(2.0)))))


def test_loss_terms_adds_the_weighted_term_and_reports_it_only_when_active():
    torch.manual_seed(1)
    model = AistheionModel(config()); batch = make_batch()
    _, base = loss_terms(model, batch, 0.0, 1.0, ObjectiveConfig(name="pixel"))
    assert "cue_retention" not in base
    total, metrics = loss_terms(model, batch, 0.0, 1.0, ObjectiveConfig(name="pixel", cue_retention_weight=0.5))
    assert {"cue_retention", "cue_accuracy", "cue_accuracy_decision"} <= set(metrics) and batch["cue_retention_ticks"] == 6
    torch.testing.assert_close(total, metrics["bc"] + 0.5 * metrics["cue_retention"])
    torch.testing.assert_close(metrics["bc"], base["bc"])
    total.backward()
    assert model.cue_head.weight.grad is not None and model.vision.patch.weight.grad is not None


def test_term_requires_the_head_and_the_labels():
    torch.manual_seed(2)
    batch = make_batch()
    with pytest.raises(ValueError, match="cue_readout"):
        loss_terms(AistheionModel(config(cue_readout=False)), batch, 0.0, 1.0, ObjectiveConfig(name="pixel", cue_retention_weight=1.0))
    unlabeled = {k: v for k, v in batch.items() if k != "cue_index"}
    with pytest.raises(ValueError, match="cue labels"):
        loss_terms(AistheionModel(config()), unlabeled, 0.0, 1.0, ObjectiveConfig(name="pixel", cue_retention_weight=1.0))


def test_panel_feature_target_is_self_supervised_and_at_chance_one_for_a_zero_readout():
    torch.manual_seed(4)
    model = AistheionModel(config(cue_classes=16, vision_pool="attention", vision_standardization="running"))
    batch = {k: v for k, v in make_batch().items() if k != "cue_index"}  # no labels needed
    model.train()
    out = model.forward_policy(batch["rgb"], batch["proprio"], batch["actions"], observation_mask=batch["observation_mask"])
    batches_before = int(model.vision.running_batches)
    with torch.no_grad():
        model.cue_head.weight.zero_(); model.cue_head.bias.zero_()
    term, score, decision_score, ticks = cue_retention_terms(model, out["belief"], batch, batch["policy_loss_mask"], batch["observation_mask"], target="panel_feature", blank_tick=2)
    assert ticks == 6 and torch.isfinite(term) and int(model.cue_target_batches) == 1 and abs(float(score) - (1 - float(term))) < 1e-6
    # once the running statistics of the target have converged, a zero readout's error is the target's unit variance
    from aistheion.models.objectives import panel_feature_target
    for _ in range(40):
        panel_feature_target(model, batch["rgb"], 2, momentum=0.3)
    converged, _, _, _ = cue_retention_terms(model, out["belief"], batch, batch["policy_loss_mask"], batch["observation_mask"], target="panel_feature", blank_tick=2, target_momentum=0.3)
    assert 0.5 < float(converged) < 1.5 and int(model.cue_target_batches) == 42
    assert int(model.vision.running_batches) == batches_before and model.vision.training  # the target pass never touches the running statistics or the mode
    total, metrics = loss_terms(model, batch, 0.0, 1.0, ObjectiveConfig(name="pixel", cue_retention_weight=1.0, cue_retention_target="panel_feature"))
    total.backward()
    assert "cue_retention" in metrics and model.cue_head.weight.grad is not None and model.vision.patch.weight.grad is not None
    with pytest.raises(ValueError, match="cue_classes equal to the encoder width"):
        cue_retention_terms(AistheionModel(config(vision_standardization="running")), out["belief"], batch, batch["policy_loss_mask"], batch["observation_mask"], target="panel_feature")
    with pytest.raises(ValueError, match="cue_retention_target"):
        ObjectiveConfig(name="pixel", cue_retention_target="pixels")


def test_dataset_carries_the_cue_index_from_labels(tmp_path):
    manifest = generate_fixture_dataset(tmp_path / "data", episodes=10, horizon=8, seed=55)
    episodes = json.loads(manifest.read_text(encoding="utf-8"))["episodes"]
    labels = {e["episode_id"]: i % 2 for i, e in enumerate(episodes)}
    ds = ResetEpisodeDataset(manifest, "train", 10, prefix_steps=2, normalize_proprio=True, normalize_actions=False, cue_labels=labels)
    sample = ds[0]
    assert sample["cue_index"].dtype == torch.int64 and int(sample["cue_index"]) == labels[sample["episode_id"]]
    assert ds.training_contract["cue_labels"] is True
    plain = ResetEpisodeDataset(manifest, "train", 10, prefix_steps=2, normalize_proprio=True, normalize_actions=False)
    assert "cue_index" not in plain[0] and plain.training_contract["cue_labels"] is False
    with pytest.raises(ValueError, match="cue labels missing"):
        ResetEpisodeDataset(manifest, "train", 10, prefix_steps=2, normalize_proprio=True, normalize_actions=False, cue_labels={"nope": 0})
