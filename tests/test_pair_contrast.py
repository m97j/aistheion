"""Paired sampling keeps the two sides of a pair adjacent, and the pair-contrast retention term reads their difference."""
import json

import pytest
import torch

from aistheion.data import ResetEpisodeDataset
from aistheion.fixtures import generate_fixture_dataset
from aistheion.model import ModelConfig, AistheionModel, loss_terms
from aistheion.models.objectives import ObjectiveConfig, cue_retention_terms, pair_contrast_terms
from aistheion.training.engine import BatchStream, Trainer


def config(**overrides):
    base = dict(image_size=32, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1, proprio_dim=2, action_dim=2,
                latent_dim=16, latent_hidden_dim=32, pixel_head="linear", cue_readout=True, cue_classes=16, vision_pool="attention", vision_standardization="running")
    base.update(overrides)
    return ModelConfig(**base)


def paired_dataset(tmp_path, split="train"):
    manifest = generate_fixture_dataset(tmp_path / "data", episodes=10, horizon=8, seed=55)
    episodes = [e for e in json.loads(manifest.read_text(encoding="utf-8"))["episodes"] if e["split"] == split]
    labels = {e["episode_id"]: i % 2 for i, e in enumerate(episodes)}; pairs = {e["episode_id"]: f"pair{i // 2}" for i, e in enumerate(episodes)}
    return ResetEpisodeDataset(manifest, split, 10, prefix_steps=2, normalize_proprio=True, normalize_actions=False, cue_labels=labels, pair_ids=pairs), labels, pairs


def test_dataset_orders_pairs_adjacently_and_lists_them(tmp_path):
    ds, labels, pairs = paired_dataset(tmp_path)
    assert ds.pairs == [(2 * k, 2 * k + 1) for k in range(len(ds) // 2)] and ds.training_contract["paired_windows"] is True
    for i0, i1 in ds.pairs:
        a, b = ds[i0], ds[i1]
        assert a["pair_id"] == b["pair_id"] == pairs[a["episode_id"]] and int(a["cue_index"]) == 0 and int(b["cue_index"]) == 1
    manifest = ds.path
    with pytest.raises(ValueError, match="need cue_labels"):
        ResetEpisodeDataset(manifest, "train", 10, prefix_steps=2, normalize_proprio=True, normalize_actions=False, pair_ids=pairs)
    bad = dict(pairs); first = next(iter(bad)); bad[first] = "lonely"
    with pytest.raises(ValueError, match="exactly one episode per cue index"):
        ResetEpisodeDataset(manifest, "train", 10, prefix_steps=2, normalize_proprio=True, normalize_actions=False, cue_labels=labels, pair_ids=bad)


def test_paired_stream_emits_whole_pairs_and_covers_every_pair_per_epoch(tmp_path):
    ds, _, _ = paired_dataset(tmp_path)
    stream = BatchStream(ds, 2, seed=3, pairs=ds.pairs)
    seen = []
    for _ in range(len(ds.pairs)):
        batch = stream.next()
        ids = list(batch["pair_id"]); cue = batch["cue_index"].tolist()
        assert ids[0] == ids[1] and cue == [0, 1]
        seen.append(ids[0])
    assert len(set(seen)) == len(seen) == len(ds.pairs) and stream.epoch == 0
    wide = BatchStream(ds, 4, seed=3, pairs=ds.pairs).next()
    assert list(wide["pair_id"])[0] == list(wide["pair_id"])[1] and list(wide["pair_id"])[2] == list(wide["pair_id"])[3] and wide["cue_index"].tolist() == [0, 1, 0, 1]
    state = stream.state_dict(); assert state["pairs"] == len(ds.pairs)
    with pytest.raises(ValueError, match="even batch size"):
        BatchStream(ds, 3, seed=0, pairs=ds.pairs)
    other = BatchStream(ds, 2, seed=1)
    with pytest.raises(ValueError, match="resume sampler contract"):
        other.load_state_dict(state)


def synthetic_paired_batch(B=4, T=9, prefix=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    rgb = torch.rand(B, T + 1, 3, 32, 32, generator=g); proprio = torch.randn(B, T + 1, 2, generator=g); actions = torch.rand(B, T, 2, generator=g) * 2 - 1
    lengths = torch.tensor([9, 8, 6, 7]); steps = torch.arange(T)
    observation_mask = torch.arange(T + 1)[None] <= lengths[:, None]; transition_mask = steps[None] < lengths[:, None]
    policy_mask = (steps[None] >= prefix) & transition_mask
    return {"rgb": rgb, "proprio": proprio, "actions": actions, "transition_mask": transition_mask, "observation_mask": observation_mask, "policy_loss_mask": policy_mask, "prediction_loss_mask": policy_mask.clone(),
            "cue_index": torch.tensor([0, 1, 0, 1]), "pair_id": ["a", "a", "b", "b"]}


def test_pair_contrast_term_is_relative_and_one_for_a_zero_readout():
    torch.manual_seed(0)
    model = AistheionModel(config()); model.train(); batch = synthetic_paired_batch()
    out = model.forward_policy(batch["rgb"], batch["proprio"], batch["actions"], observation_mask=batch["observation_mask"])
    batches = int(model.vision.running_batches)
    with torch.no_grad():
        model.cue_head.weight.zero_(); model.cue_head.bias.copy_(torch.randn(16))  # a bias cancels within a pair
    term, score, decision_score, ticks = pair_contrast_terms(model, out["belief"], batch, batch["policy_loss_mask"], batch["observation_mask"])
    assert abs(float(term) - 1.0) < 1e-5 and abs(float(score)) < 1e-5 and abs(float(decision_score)) < 1e-5 and ticks == 2 * 2 * 2
    assert int(model.vision.running_batches) == batches and model.vision.training
    same = cue_retention_terms(model, out["belief"], batch, batch["policy_loss_mask"], batch["observation_mask"], target="pair_contrast")
    assert abs(float(same[0]) - float(term)) < 1e-6
    broken = dict(batch); broken["cue_index"] = torch.tensor([1, 0, 0, 1])
    with pytest.raises(ValueError, match="adjacent"):
        pair_contrast_terms(model, out["belief"], broken, batch["policy_loss_mask"], batch["observation_mask"])
    unpaired = {k: v for k, v in batch.items() if k != "pair_id"}
    with pytest.raises(ValueError, match="paired rows"):
        pair_contrast_terms(model, out["belief"], unpaired, batch["policy_loss_mask"], batch["observation_mask"])


def test_loss_terms_and_trainer_run_the_pair_contrast_form(tmp_path):
    torch.manual_seed(1)
    model = AistheionModel(config()); batch = synthetic_paired_batch()
    total, metrics = loss_terms(model, batch, 0.0, 1.0, ObjectiveConfig(name="pixel", cue_retention_weight=2.0, cue_retention_target="pair_contrast"))
    torch.testing.assert_close(total, metrics["bc"] + 2.0 * metrics["cue_retention"])
    total.backward(); assert model.cue_head.weight.grad is not None and model.vision.patch.weight.grad is not None
    ds, _, _ = paired_dataset(tmp_path)
    trainer = Trainer(AistheionModel(config()), ds, seed=7, batch_size=4, lr=1e-3, prediction_weight=0.0, policy_weight=1.0, paired=True,
                      objective=ObjectiveConfig(name="pixel", cue_retention_weight=1.0, cue_retention_target="pair_contrast"))
    assert trainer.contract["paired_batches"] is True
    row = trainer.step()
    assert torch.isfinite(torch.tensor(row["total"])) and "cue_retention" in row
    with pytest.raises(ValueError, match="dataset with pairs"):
        Trainer(AistheionModel(config()), ResetEpisodeDataset(ds.path, "train", 10, prefix_steps=2, normalize_proprio=True, normalize_actions=False), paired=True)
