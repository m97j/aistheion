"""The uint8 image transport changes how batches travel, never what the model sees."""
import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from aistheion.data import ResetEpisodeDataset, WindowDataset, materialize_rgb
from aistheion.fixtures import generate_fixture_dataset
from aistheion.model import ModelConfig, AistheionModel
from aistheion.training.engine import Trainer


@pytest.fixture
def manifest(tmp_path):
    return generate_fixture_dataset(tmp_path / "data", episodes=10, horizon=8, seed=55)


def datasets(manifest, kind, transport):
    if kind == "window":
        return WindowDataset(manifest, "train", 4, normalize=True, stride=4, rgb_transport=transport)
    return ResetEpisodeDataset(manifest, "train", 10, prefix_steps=2, normalize_proprio=True,
                               normalize_actions=False, rgb_transport=transport)


@pytest.mark.parametrize("kind", ["window", "reset"])
def test_uint8_transport_materializes_to_the_float32_samples(manifest, kind):
    float_ds, byte_ds = datasets(manifest, kind, "float32"), datasets(manifest, kind, "uint8")
    assert len(float_ds) == len(byte_ds)
    for index in range(len(float_ds)):
        expected, sample = float_ds[index], byte_ds[index]
        assert sample["rgb"].dtype == torch.uint8 and expected["rgb"].dtype == torch.float32
        assert sample["rgb"].shape == expected["rgb"].shape
        got = materialize_rgb(dict(sample))
        assert got["rgb"].dtype == torch.float32
        torch.testing.assert_close(got["rgb"], expected["rgb"], atol=0, rtol=0)
        for key in expected:
            if key != "rgb":
                if torch.is_tensor(expected[key]):
                    torch.testing.assert_close(sample[key], expected[key], atol=0, rtol=0)
                else:
                    assert sample[key] == expected[key]


def test_uint8_transport_keeps_the_stored_bytes_and_zero_padding(manifest):
    ds = datasets(manifest, "reset", "uint8")
    record, _ = ds.windows[0]
    raw = np.load(ds.path.parent / record["path"])["rgb"]
    sample = ds[0]["rgb"].numpy()
    assert np.array_equal(sample[: len(raw)], raw)
    assert not sample[len(raw):].any()


def test_materialize_rgb_passes_float32_batches_through_and_converts_collated_uint8(manifest):
    ds = datasets(manifest, "reset", "float32")
    batch = default_collate([ds[0], ds[1]])
    before = batch["rgb"]
    assert materialize_rgb(batch)["rgb"] is before
    byte_batch = default_collate([datasets(manifest, "reset", "uint8")[i] for i in (0, 1)])
    torch.testing.assert_close(materialize_rgb(byte_batch)["rgb"], before, atol=0, rtol=0)


def test_rgb_transport_is_validated(manifest):
    with pytest.raises(ValueError, match="rgb_transport"):
        datasets(manifest, "reset", "float16")


def test_trainer_steps_are_identical_under_both_transports(manifest):
    config = ModelConfig(image_size=32, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1,
                         proprio_dim=2, action_dim=2, latent_dim=16, latent_hidden_dim=32, pixel_head="linear")
    results = {}
    for transport in ("float32", "uint8"):
        torch.manual_seed(3)
        model = AistheionModel(config)
        trainer = Trainer(model, datasets(manifest, "reset", transport), seed=7, batch_size=4, lr=1e-3,
                          prediction_weight=0.0, policy_weight=1.0)
        assert trainer.contract["loader_rgb_transport"] == transport
        results[transport] = [{k: v for k, v in trainer.step().items() if k in ("total", "bc", "gradient_norm")} for _ in range(3)]
    for a, b in zip(results["float32"], results["uint8"]):
        assert a == b
    assert results["float32"][0] != results["float32"][2]
