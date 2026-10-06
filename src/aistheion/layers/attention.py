"""SDPA attention and rotary temporal positions."""
import torch
from torch import nn
from torch.nn import functional as F


def rope(x, offset=0):
    # x [batch, heads, time, channel]; identical positions for all arms.
    t, d = x.shape[-2:]
    freq = torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d
    angles = torch.arange(offset, offset + t, device=x.device).float()[:, None] / (10000 ** freq)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    """Causal self-attention over time with an optional window: with ``window`` = W > 0 a query at time i attends to keys
    at times j with i - W < j <= i only (the current tick and the W - 1 before it), so information older than the window
    cannot reach the output through this mixer; a recurrent mixer in the same backbone can still carry it. The streaming
    cache keeps the absolute position of its first entry so rotary positions and the window stay exact after truncation."""

    def __init__(self, width, heads, causal=True, positional=True, window=0):
        super().__init__()
        if not isinstance(window, int) or isinstance(window, bool) or window < 0:
            raise ValueError("window must be a nonnegative integer (0 = unlimited)")
        if window and not causal:
            raise ValueError("an attention window requires causal attention")
        self.heads, self.causal, self.positional, self.window = heads, causal, positional, window
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, cache=None):
        b, t, w = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        # cache = (k, v, first_position): the keys / values kept from the past and the absolute time of the first kept entry
        first = 0 if cache is None else int(cache[2])
        past = 0 if cache is None else cache[0].shape[-2]
        now = first + past                      # absolute time of this call's first query
        if self.positional:
            q, k = rope(q, now), rope(k, now)
        if cache is not None:
            k, v = torch.cat((cache[0], k), -2), torch.cat((cache[1], v), -2)
        query_time = now + torch.arange(t, device=x.device)[:, None]
        key_time = first + torch.arange(k.shape[-2], device=x.device)[None, :]
        if self.window:
            mask = (key_time <= query_time) & (key_time > query_time - self.window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        elif self.causal and past:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=key_time <= query_time)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        if self.window and k.shape[-2] > self.window - 1:
            keep = self.window - 1          # the next query needs at most the W - 1 most recent past entries
            drop = k.shape[-2] - keep
            k, v, first = k[..., drop:, :], v[..., drop:, :], first + drop
        return self.out(y.transpose(1, 2).reshape(b, t, w)), (k, v, first)
