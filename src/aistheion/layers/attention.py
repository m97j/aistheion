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
    def __init__(self, width, heads, causal=True, positional=True):
        super().__init__()
        self.heads, self.causal, self.positional = heads, causal, positional
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, cache=None):
        b, t, w = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        past = 0 if cache is None else cache[0].shape[-2]
        if self.positional:
            q, k = rope(q, past), rope(k, past)
        if cache is not None:
            k, v = torch.cat((cache[0], k), -2), torch.cat((cache[1], v), -2)
        if self.causal and past:
            mask = torch.arange(k.shape[-2], device=x.device)[None, :] <= (
                past + torch.arange(t, device=x.device)[:, None])
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.out(y.transpose(1, 2).reshape(b, t, w)), (k, v)
