"""Image-derived object-centroid targets: geometry, validity and agreement with the numpy locator."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aistheion.models.objectives import AGENT_COLOR, BLOCK_COLOR, BLOCK_PALETTE, image_centroid_targets  # noqa: E402


def frame_with_square(color, y0, y1, x0, x1, side=96):
    frame = torch.full((3, side, side), 0.95)
    frame[:, y0:y1, x0:x1] = torch.tensor(color, dtype=torch.float32).view(3, 1, 1) / 255.0
    return frame


def test_centroid_of_a_uniform_square_is_its_centre_in_model_units():
    rgb = torch.stack([frame_with_square(BLOCK_COLOR, 10, 20, 30, 50)])[None]  # [1, 1, 3, 96, 96]
    target, valid = image_centroid_targets(rgb, BLOCK_COLOR)
    assert valid.shape == (1, 1) and bool(valid[0, 0])
    cx, cy = (30 + 49) / 2 + 0.5, (10 + 19) / 2 + 0.5  # pixel-centre mean
    expected = torch.tensor([[cx * 512 / 96 / 256 - 1, cy * 512 / 96 / 256 - 1]])
    torch.testing.assert_close(target[0], expected, atol=1e-5, rtol=0)


def test_palette_takes_the_nearest_colour_and_counts_fill_pixels():
    outline = frame_with_square(BLOCK_COLOR, 10, 20, 30, 50)
    single, _ = image_centroid_targets(outline[None, None], BLOCK_COLOR)
    palette, _ = image_centroid_targets(outline[None, None], BLOCK_PALETTE)
    torch.testing.assert_close(single, palette)  # only the nominal colour present: identical
    filled = outline.clone()
    filled[:, 12:18, 32:48] = torch.tensor(BLOCK_PALETTE[1]).view(3, 1, 1) / 255.0  # lightened fill inside
    single_only, _ = image_centroid_targets(filled[None, None], BLOCK_COLOR)
    both, _ = image_centroid_targets(filled[None, None], BLOCK_PALETTE)
    torch.testing.assert_close(both, palette, atol=1e-5, rtol=0)  # fill is symmetric about the same centre
    x = filled[None, None].float()
    ref = torch.tensor(BLOCK_PALETTE[1]).view(1, 1, 3, 1, 1) / 255.0
    fill_weight = torch.exp(-((x - ref) ** 2).sum(2) / (2 * 0.08 ** 2)).sum()
    assert fill_weight > 90  # the fill pixels carry full weight under the palette
    with pytest.raises(ValueError):
        image_centroid_targets(filled[None, None], (1, 2))


def test_missing_object_is_invalid_and_other_colour_is_ignored():
    rgb = torch.stack([frame_with_square(AGENT_COLOR, 10, 20, 30, 50), torch.full((3, 96, 96), 0.95)])[None]
    target, valid = image_centroid_targets(rgb, BLOCK_COLOR)
    assert not valid.any()
    _, agent_valid = image_centroid_targets(rgb, AGENT_COLOR)
    assert bool(agent_valid[0, 0]) and not bool(agent_valid[0, 1])


def test_uint8_and_float_inputs_agree_and_gradients_are_cut():
    rgb = torch.stack([frame_with_square(BLOCK_COLOR, 40, 60, 20, 40)])[None]
    as_uint8 = (rgb * 255).round().to(torch.uint8)
    a, _ = image_centroid_targets(rgb.requires_grad_(True))
    b, _ = image_centroid_targets(as_uint8)
    torch.testing.assert_close(a, b, atol=1e-3, rtol=0)
    assert not a.requires_grad


WORK = ROOT / os.environ.get("AISTHEION_WORKDIR", "work")  # ignored working directory holding data and evidence
CORPUS = WORK / "data/pusht206_rgb96_learning_20260911/manifest.json"


def numpy_locate(frames, color, *, sigma, min_mass, canvas=512.0):
    """NumPy reference of the registered locator: a Gaussian weight on each pixel's RGB distance to the colour,
    the weighted mean of pixel centres in canvas units, and a found flag where the total weight reaches the floor."""
    x = frames.astype(np.float64) / 255.0 if frames.dtype == np.uint8 else frames.astype(np.float64)
    ref = np.asarray(color, dtype=np.float64).reshape(1, 3, 1, 1) / 255.0
    weight = np.exp(-((x - ref) ** 2).sum(1) / (2 * sigma ** 2))  # [N, H, W]
    mass = weight.sum(axis=(1, 2))
    height, width = weight.shape[1:]
    rows, cols = np.mgrid[0:height, 0:width]
    cx = (weight * cols).sum(axis=(1, 2)) / np.maximum(mass, 1e-12)
    cy = (weight * rows).sum(axis=(1, 2)) / np.maximum(mass, 1e-12)
    return np.stack([(cx + 0.5) * canvas / width, (cy + 0.5) * canvas / height], axis=1), mass >= min_mass


def assert_matches_numpy_locator(frames):
    pos, found = numpy_locate(frames, list(BLOCK_COLOR), sigma=0.08, min_mass=3)
    target, valid = image_centroid_targets(torch.from_numpy(frames)[None], BLOCK_COLOR)
    assert bool(valid.all()) and found.all()
    torch.testing.assert_close(target[0], torch.from_numpy(pos).float() / 256 - 1, atol=2e-3, rtol=0)


def test_matches_the_numpy_locator_on_synthetic_frames():
    boxes = [(10, 20, 30, 50), (40, 60, 20, 40), (70, 90, 5, 25), (0, 12, 80, 96)]
    frames = torch.stack([frame_with_square(BLOCK_COLOR, *box) for box in boxes])
    assert_matches_numpy_locator((frames * 255).round().to(torch.uint8).numpy())


def test_matches_the_numpy_locator_on_corpus_frames():
    if not CORPUS.exists():
        pytest.skip("developer corpus not available")
    import json
    episode = json.loads(CORPUS.read_text(encoding="utf-8"))["episodes"][0]
    assert_matches_numpy_locator(np.load(CORPUS.parent / episode["path"])["rgb"][:24])


def test_palette_centroid_reproduces_the_registered_hard_block_label_on_corpus_frames():
    labels = WORK / "evidence/block_support_t44/run_v1/labels.npz"
    if not CORPUS.exists() or not labels.exists():
        pytest.skip("developer corpus or the registered label cache not available")
    import json
    episode = json.loads(CORPUS.read_text(encoding="utf-8"))["episodes"][0]
    frames = np.load(CORPUS.parent / episode["path"])["rgb"]
    cache = np.load(labels)
    hard, hard_valid = cache[f"{episode['episode_id']}_centroid"], cache[f"{episode['episode_id']}_valid"]
    target, valid = image_centroid_targets(torch.from_numpy(frames)[None])  # default palette
    soft = ((target[0] + 1) * 256).numpy()
    both = hard_valid & valid[0].numpy()
    assert both.sum() >= 0.99 * len(frames)
    rms = float(np.sqrt(((soft[both] - hard[both]) ** 2).sum(-1).mean()))
    assert rms < 2.0  # corpus-wide 0.95 canvas units at registration time
