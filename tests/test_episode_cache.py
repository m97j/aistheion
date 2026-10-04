"""Bounded raw-episode caching preserves learner bytes and immutable evidence."""
from pathlib import Path

import numpy as np
import pytest
import torch

from aistheion.data import ResetEpisodeDataset, WindowDataset, load_episode
from aistheion.fixtures import generate_fixture_dataset


@pytest.fixture
def manifest(tmp_path):
    return generate_fixture_dataset(tmp_path / "data", episodes=10, horizon=8, seed=55)


def dataset(manifest, kind, budget=0):
    if kind == "window":
        return WindowDataset(manifest, "train", 4, normalize=True, stride=4,
                             cache_max_bytes=budget)
    return ResetEpisodeDataset(manifest, "train", 10, prefix_steps=2,
                               normalize_proprio=True, normalize_actions=False,
                               cache_max_bytes=budget)


def raw_size(ds, index=0):
    record, _ = ds.windows[index]
    arrays = load_episode(ds.path.parent / record["path"])
    return sum(value.nbytes for value in arrays.values())


def assert_sample_equal(first, second):
    assert first.keys() == second.keys()
    for key in first:
        if torch.is_tensor(first[key]):
            torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)
        else:
            assert first[key] == second[key]


@pytest.mark.parametrize("kind", ["window", "reset"])
def test_initial_audit_does_not_populate_cache_and_only_requested_episodes_enter(manifest, kind):
    ds = dataset(manifest, kind, 1_000_000)
    assert ds.cache_stats["entries"] == ds.cache_stats["loads"] == 0
    ds[0]
    assert ds.cache_stats["entries"] == ds.cache_stats["misses"] == ds.cache_stats["loads"] == 1
    assert ds.cache_stats["hits"] == 0
    assert ds.cache_stats["resident_bytes"] == raw_size(ds)
    assert ds.cache_stats["bytes_loaded"] == raw_size(ds)
    # Raw uint8 storage is measured, not transformed float RGB windows/tensors.
    assert ds.cache_stats["resident_bytes"] < ds[0]["rgb"].numel() * 4
    stats = ds.cache_stats
    stats["resident_bytes"] = -1
    assert ds.cache_stats["resident_bytes"] > 0


@pytest.mark.parametrize("kind", ["window", "reset"])
def test_cached_samples_equal_uncached_and_returned_tensors_cannot_mutate_cache(manifest, kind):
    uncached = dataset(manifest, kind)
    cached = dataset(manifest, kind, 1_000_000)
    expected = uncached[0]
    assert_sample_equal(expected, cached[0])
    returned = cached[0]
    for value in returned.values():
        if torch.is_tensor(value):
            value.fill_(0)
    assert_sample_equal(expected, cached[0])
    assert cached.cache_stats["loads"] == 1
    assert cached.cache_stats["hits"] == 2
    # The cache's own raw buffers are read-only, even before preprocessing.
    stored = next(iter(cached._episode_cache._entries.values()))
    assert stored["rgb"].dtype == np.uint8
    assert all(not value.flags.writeable for value in stored.values())
    with pytest.raises(ValueError, match="read-only"):
        stored["actions"][0, 0] = 999


@pytest.mark.parametrize("kind", ["window", "reset"])
def test_exact_byte_budget_lru_order_and_reloads(manifest, kind):
    base = dataset(manifest, kind)
    size = raw_size(base)
    ds = dataset(manifest, kind, 2 * size)
    representatives = []
    seen = set()
    for index, (record, _) in enumerate(ds.windows):
        if record["episode_id"] not in seen:
            representatives.append(index)
            seen.add(record["episode_id"])
    first, second, third = representatives[:3]
    ds[first]
    ds[second]
    ds[first]  # First becomes the most recently used episode.
    ds[third]  # Second must be evicted.
    assert ds.cache_stats["resident_bytes"] == 2 * size
    assert ds.cache_stats["entries"] == 2
    assert ds.cache_stats["evictions"] == 1
    ds[first]
    assert ds.cache_stats["hits"] == 2
    ds[second]
    assert ds.cache_stats["misses"] == 4
    assert ds.cache_stats["evictions"] == 2
    assert ds.cache_stats["max_loaded_bytes"] == size
    assert ds.cache_stats["last_loaded_bytes"] == size
    assert ds.cache_stats["bytes_loaded"] == 4 * size


@pytest.mark.parametrize("kind", ["window", "reset"])
def test_oversized_episodes_bypass_without_exceeding_budget(manifest, kind):
    base = dataset(manifest, kind)
    ds = dataset(manifest, kind, raw_size(base) - 1)
    assert_sample_equal(ds[0], ds[0])
    assert ds.cache_stats["resident_bytes"] == ds.cache_stats["entries"] == 0
    assert ds.cache_stats["oversize_bypasses"] == ds.cache_stats["loads"] == 2
    assert ds.cache_stats["hits"] == 0


@pytest.mark.parametrize("kind", ["window", "reset"])
def test_zero_default_disables_cache(manifest, kind):
    ds = dataset(manifest, kind)
    ds[0]
    ds[0]
    assert ds.cache_stats["max_bytes"] == ds.cache_stats["resident_bytes"] == 0
    assert ds.cache_stats["disabled_bypasses"] == 2
    assert ds.cache_stats["oversize_bypasses"] == ds.cache_stats["hits"] == 0


@pytest.mark.parametrize("kind", ["window", "reset"])
@pytest.mark.parametrize("budget", [-1, True, 1.5, "4096"])
def test_malformed_budget_rejected_before_data_read(kind, budget):
    with pytest.raises(ValueError, match="cache_max_bytes"):
        dataset(Path("does-not-exist.json"), kind, budget)


@pytest.mark.parametrize("kind", ["window", "reset"])
def test_changed_compressed_bytes_are_rejected_on_miss(manifest, kind):
    ds = dataset(manifest, kind, 1_000_000)
    record, _ = ds.windows[0]
    path = ds.path.parent / record["path"]
    path.write_bytes(path.read_bytes() + b"changed-after-audit")
    with pytest.raises(ValueError, match="SHA256 mismatch on cache miss"):
        ds[0]
    assert ds.cache_stats["resident_bytes"] == ds.cache_stats["entries"] == 0
    assert ds.cache_stats["misses"] == 1
    assert ds.cache_stats["loads"] == 0


def test_neighbor_windows_share_one_raw_episode_load(manifest):
    ds = dataset(manifest, "window", 1_000_000)
    first_record, _ = ds.windows[0]
    neighbor = next(index for index, (record, start) in enumerate(ds.windows)
                    if record["episode_id"] == first_record["episode_id"] and start > 0)
    ds[0]
    ds[neighbor]
    assert ds.cache_stats["misses"] == ds.cache_stats["hits"] == 1
