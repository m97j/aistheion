"""Reset-history, rectangular geometry and masked-objective correctness."""
import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from aistheion.data import ResetEpisodeDataset, file_sha256, write_manifest
from aistheion.models import ModelConfig, AistheionModel
from aistheion.models.objectives import ObjectiveConfig, loss_terms
from aistheion.training.engine import seed_all


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(2)
    seed_all(123)


def manifest(tmp_path):
    rng = np.random.default_rng(8)
    records = []
    source = []
    for index, (length, split) in enumerate(((5, "train"), (8, "train"), (6, "dev"))):
        arrays = {
            "rgb": rng.integers(0, 256, (length + 1, 3, 24, 16), dtype=np.uint8),
            "proprio": rng.normal(200 if split == "dev" else 0, 1, (length + 1, 2)).astype(np.float32),
            "actions": rng.uniform(-.5, .5, (length, 2)).astype(np.float32),
            "timestamps": np.arange(length + 1, dtype=np.float64) * .1,
            "terminated": np.array([False] * (length - 1) + [True]),
            "truncated": np.zeros(length, dtype=np.bool_),
        }
        path = tmp_path / f"episode_{index}.npz"
        np.savez_compressed(path, **arrays, privileged_goal=np.array([index]))
        records.append({"episode_id": str(index), "group_id": str(index), "split": split,
                        "length": length, "path": path.name, "sha256": file_sha256(path)})
        source.append(arrays)
    path = write_manifest(tmp_path / "manifest.json", {
        "schema_version": "sensorimotor.episode.v1", "dataset_id": "reset-contract-fixture",
        "source_url": "generated-test-fixture", "source_revision": "v1", "license": "test",
        "evidence_tier": "engineering_fixture", "episodes": records})
    return path, source


def config(**kwargs):
    return ModelConfig(image_size=16, image_height=24, patch_size=8, width=16,
                       heads=2, temporal_layers=2, latent_dim=8, latent_hidden_dim=16,
                       vision_pool="mean", **kwargs)


def padded_batch():
    result = {"rgb": torch.rand(2, 9, 3, 24, 16), "proprio": torch.randn(2, 9, 2),
              "actions": torch.rand(2, 8, 2) - .5}
    result["transition_mask"] = torch.arange(8)[None] < torch.tensor([5, 8])[:, None]
    result["observation_mask"] = torch.arange(9)[None] <= torch.tensor([5, 8])[:, None]
    result["policy_loss_mask"] = result["transition_mask"] & (torch.arange(8)[None] >= 2)
    result["prediction_loss_mask"] = result["policy_loss_mask"].clone()
    return result


def test_reset_dataset_preserves_every_cue_and_action_and_masks_padding(tmp_path):
    path, source = manifest(tmp_path)
    dataset = ResetEpisodeDataset(path, "train", 8, prefix_steps=2)
    sample = dataset[0]
    assert sample["start_index"] == 0 and sample["valid_length"] == 5
    assert sample["rgb"].shape == (9, 3, 24, 16)
    torch.testing.assert_close(sample["rgb"][:6], torch.from_numpy(source[0]["rgb"].astype(np.float32) / 255))
    torch.testing.assert_close(sample["actions"][:5], torch.from_numpy(source[0]["actions"]))
    assert sample["policy_loss_mask"].tolist() == [False, False, True, True, True, False, False, False]
    assert torch.equal(sample["prediction_loss_mask"], sample["policy_loss_mask"])
    assert sample["observation_mask"].sum() == sample["transition_mask"].sum() + 1
    assert torch.count_nonzero(sample["rgb"][6:]) == 0
    assert "privileged_goal" not in sample
    assert len(dataset) == 2
    assert default_collate([dataset[0], dataset[1]])["rgb"].shape == (2, 9, 3, 24, 16)


def test_modality_normalization_is_train_only_and_precedes_padding(tmp_path):
    path, source = manifest(tmp_path)
    dataset = ResetEpisodeDataset(path, "dev", 8, prefix_steps=2,
                                  normalize_proprio=True, normalize_actions=False)
    stats = np.concatenate([row["proprio"] for row in source[:2]]).astype(np.float64)
    expected = (source[2]["proprio"] - stats.mean(0).astype(np.float32)) / stats.std(0).astype(np.float32)
    np.testing.assert_allclose(dataset[0]["proprio"][:7].numpy(), expected, rtol=1e-6)
    np.testing.assert_array_equal(dataset[0]["actions"][:6].numpy(), source[2]["actions"])
    assert not dataset[0]["proprio"][7:].any()
    assert dataset.training_contract["normalize_proprio"] is True
    assert dataset.training_contract["normalize_actions"] is False
    assert dataset.training_contract["history_origin"] == "episode_reset"


@pytest.mark.parametrize("cap,prefix,error", [(7, 2, "cannot be truncated"),
                                                (8, 5, "post-prefix"), (8, -1, "prefix_steps")])
def test_dataset_rejects_history_truncation_and_empty_targets(tmp_path, cap, prefix, error):
    path, _ = manifest(tmp_path)
    with pytest.raises(ValueError, match=error):
        ResetEpisodeDataset(path, "train", cap, prefix_steps=prefix)


@pytest.mark.parametrize("pool", ["flatten", "mean", "attention"])
def test_rectangular_config_preserves_full_image_and_reconstruction(pool):
    c = ModelConfig(image_size=16, image_height=24, patch_size=8, width=16, heads=2,
                    vision_pool=pool)
    model = AistheionModel(c)
    data = padded_batch()
    out = model(data["rgb"], data["proprio"], data["actions"])
    assert model.spatial_position.shape == (1, 6, 16)
    assert out["next_rgb"].shape == (2, 8, 3, 24, 16)
    loss_terms(model, data)[0].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_bc_does_not_execute_inactive_prediction_heads_or_require_pixel_geometry():
    model = AistheionModel(ModelConfig(image_size=16, patch_size=8, width=16, heads=2,
                                         vision_pool="mean"))

    def forbidden(*_):
        raise AssertionError("inactive prediction head executed")

    for module in (model.pixel_head, model.proprio_head, model.transition):
        module.register_forward_pre_hook(forbidden)
    loss, metrics = loss_terms(model, padded_batch(), 0., 1.)
    loss.backward()
    assert "next_rgb" not in metrics
    assert all(p.grad is None for p in model.pixel_head.parameters())
    with pytest.raises(ValueError, match="pixel reconstruction"):
        model.config.validate_image_shape((3, 24, 16), reconstruct=True)


@pytest.mark.parametrize("kind", ["attention", "gru", "hybrid"])
def test_actor_shift_streaming_and_cue_gradient_without_future_information(kind):
    model = AistheionModel(config(temporal=kind)).eval()
    data = padded_batch()
    data["rgb"].requires_grad_()
    full = model.forward_policy(data["rgb"], data["proprio"], data["actions"])
    cache, pieces = None, []
    for t in range(8):
        previous = torch.zeros_like(data["actions"][:, :1]) if t == 0 else data["actions"][:, t-1:t]
        _, actor, cache = model.observe(data["rgb"][:, t:t+1], data["proprio"][:, t:t+1], previous, cache)
        pieces.append(actor)
    torch.testing.assert_close(full["policy"], torch.cat(pieces, 1), atol=2e-5, rtol=2e-5)
    gradient = torch.autograd.grad(full["policy"][:, 4].sum(), data["rgb"])[0]
    assert gradient[:, 0].abs().sum() > 0
    assert gradient[:, 5:].count_nonzero() == 0
    altered = data["actions"].clone()
    altered[:, 4:] += .7
    second = model.forward_policy(data["rgb"], data["proprio"], altered)
    torch.testing.assert_close(full["policy"][:, :5], second["policy"][:, :5])


@pytest.mark.parametrize("latent", [False, True])
def test_padding_cannot_change_selected_loss_or_gradients(latent):
    model = AistheionModel(config())
    data = padded_batch()
    changed = {key: value.clone() for key, value in data.items()}
    changed["rgb"][~data["observation_mask"]] += 50
    changed["proprio"][~data["observation_mask"]] += 50
    changed["actions"][~data["transition_mask"]] += 50
    objective = ObjectiveConfig(name="latent_sigreg" if latent else "pixel", sigreg_projections=8)
    seed_all(80)
    first = loss_terms(model, data, 1. if latent else 0., 1., objective)[0]
    first.backward()
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    seed_all(80)
    second = loss_terms(model, changed, 1. if latent else 0., 1., objective)[0]
    second.backward()
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name], atol=0, rtol=0)


def test_bc_loss_uses_post_prefix_targets_without_dilution():
    model = AistheionModel(config())
    data = padded_batch()
    out = model.forward_policy(data["rgb"], data["proprio"], data["actions"])
    selected = data["policy_loss_mask"]
    expected = (out["policy"][selected] - data["actions"][selected]).square().mean()
    actual = loss_terms(model, data, 0., 1.)[0]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("field,mutation", [
    ("policy_loss_mask", lambda value: torch.ones_like(value)),
    ("prediction_loss_mask", lambda value: value.float()),
    ("observation_mask", lambda value: ~value),
    ("transition_mask", lambda value: value.flip(1)),
])
def test_invalid_masks_fail_closed(field, mutation):
    data = padded_batch()
    data[field] = mutation(data[field])
    with pytest.raises(ValueError, match="mask"):
        loss_terms(AistheionModel(config()), data, 0., 1.)


@pytest.mark.parametrize("height", [True, 0, -8, 23])
def test_invalid_rectangular_config_rejected(height):
    with pytest.raises(ValueError, match="image_height"):
        ModelConfig(image_height=height)
