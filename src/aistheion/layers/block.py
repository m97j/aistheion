"""Pre-norm residual blocks shared by spatial and temporal stacks."""
from torch import nn
from .attention import Attention
from .gated_delta import GatedDelta
from .normalization import RMSNorm
from .feedforward import SwiGLU


class Block(nn.Module):
    def __init__(self, width, heads, ratio, kind="attention", causal=True, positional=True, window=0):
        super().__init__()
        if kind not in {"attention", "delta"}:
            raise ValueError("unknown block mixer")
        self.n1, self.n2 = RMSNorm(width), RMSNorm(width)
        self.mixer = (GatedDelta(width, heads) if kind == "delta" else
                      Attention(width, heads, causal, positional, window))
        self.ffn = SwiGLU(width, ratio)

    def forward(self, x, cache=None):
        y, cache = self.mixer(self.n1(x), cache)
        x = x + y
        return x + self.ffn(self.n2(x)), cache
