"""Eager gated-delta equation reference, not a full published model reproduction.

Yang et al., arXiv:2412.06464, equation (5), with value-by-key states.
No optimized scan kernel or full production gate parameterization is claimed.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .normalization import RMSNorm


def gated_delta_scan(q, k, v, alpha, beta, state=None):
    """[B,T,H,D] input, alpha/beta [B,T,H]. No detach between timesteps.

    S_t = alpha_t S_(t-1) + beta_t (v_t - alpha_t S_(t-1) k_t) k_t^T
    y_t = S_t q_t. Caller normalizes keys; fp16/bf16 accumulate in fp32.
    Float64 is preserved for independent finite-difference verification.
    """
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, k, v, alpha, beta = [z.to(dtype) for z in (q, k, v, alpha, beta)]
    b, t, h, dk = q.shape
    s = q.new_zeros(b, h, v.shape[-1], dk) if state is None else state.to(dtype)
    ys = []
    for i in range(t):
        decayed = alpha[:, i, :, None, None] * s
        error = v[:, i] - torch.einsum("bhvk,bhk->bhv", decayed, k[:, i])
        s = decayed + beta[:, i, :, None, None] * error.unsqueeze(-1) * k[:, i].unsqueeze(-2)
        ys.append(torch.einsum("bhvk,bhk->bhv", s, q[:, i]))
    return torch.stack(ys, dim=1), s


class GatedDelta(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.gates = nn.Linear(width, 2 * heads)
        self.out = nn.Linear(width, width, bias=False)
        self.norm = RMSNorm(width)

    def forward(self, x, cache=None):
        b, t, w = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, w // self.heads).unbind(2)
        q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
        alpha, beta = self.gates(x).float().sigmoid().chunk(2, -1)
        y, state = gated_delta_scan(q, k, v, alpha, beta, cache)
        return self.out(self.norm(y.reshape(b, t, w).to(x.dtype))), state
