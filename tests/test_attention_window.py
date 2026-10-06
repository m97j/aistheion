import pytest
import torch

from aistheion.layers.attention import Attention
from aistheion.models.configuration import ModelConfig


def test_window_blocks_information_older_than_the_window_and_matches_streaming():
    torch.manual_seed(0)
    width, heads, W, T = 16, 4, 4, 12
    attn = Attention(width, heads, causal=True, positional=True, window=W).eval()
    x = torch.randn(1, T, width)
    with torch.no_grad():
        y_full, _ = attn(x)
        # perturbing tick 0 must not change outputs at ticks >= W (outside the window), but may change ticks < W
        x2 = x.clone(); x2[:, 0] += 3.0
        y2, _ = attn(x2)
        assert torch.allclose(y_full[:, W:], y2[:, W:], atol=1e-5)
        assert not torch.allclose(y_full[:, :W], y2[:, :W], atol=1e-5)
        # streaming one tick at a time with the truncated cache reproduces the full-sequence output
        cache, outs = None, []
        for t in range(T):
            y, cache = attn(x[:, t:t + 1], cache)
            outs.append(y)
            assert cache[0].shape[-2] <= W - 1
        assert torch.allclose(torch.cat(outs, 1), y_full, atol=1e-5)


def test_unlimited_window_is_unchanged_and_streaming_cache_keeps_everything():
    torch.manual_seed(1)
    attn = Attention(16, 4).eval(); x = torch.randn(2, 7, 16)
    with torch.no_grad():
        y_full, _ = attn(x)
        cache, outs = None, []
        for t in range(7):
            y, cache = attn(x[:, t:t + 1], cache); outs.append(y)
        assert cache[0].shape[-2] == 7 and cache[2] == 0
        assert torch.allclose(torch.cat(outs, 1), y_full, atol=1e-5)
        # causal: a later tick never influences an earlier output
        x2 = x.clone(); x2[:, 6] += 5.0
        y2, _ = attn(x2)
        assert torch.allclose(y_full[:, :6], y2[:, :6], atol=1e-5)


def test_window_configuration_validation():
    assert ModelConfig(attention_window=8, temporal="hybrid", temporal_layers=2).attention_window == 8
    with pytest.raises(ValueError, match="nonnegative integer"):
        ModelConfig(attention_window=-1)
    with pytest.raises(ValueError, match="attention mixers only"):
        ModelConfig(attention_window=4, temporal="gru", temporal_layers=1)
    with pytest.raises(ValueError, match="requires causal"):
        Attention(16, 4, causal=False, window=3)
