"""Numerically stable normalization shared by spatial and temporal paths."""
import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        work = x if x.dtype == torch.float64 else x.float()
        normed = work * torch.rsqrt(work.square().mean(-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight
