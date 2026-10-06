"""Causal temporal state backbones; these are not language models."""
from torch import nn
from ..layers import Block


class TemporalBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config
        if c.temporal == "gru":
            self.gru = nn.GRU(c.width, c.width, c.temporal_layers, batch_first=True)
            self.temporal = nn.ModuleList()
            self.pattern = ()
        else:
            self.gru = None
            self.pattern = c.temporal_pattern or tuple(
                "delta" if c.temporal == "hybrid" and i % 2 == 0 else "attention"
                for i in range(c.temporal_layers))
            # attention_window limits the attention mixers only; a delta mixer keeps its recurrent state across the window
            self.temporal = nn.ModuleList([
                Block(c.width, c.heads, c.mlp_ratio, kind=kind, window=getattr(c, "attention_window", 0)) for kind in self.pattern])

    def forward(self, x, caches=None):
        if self.gru is not None:
            return self.gru(x, caches)
        if caches is None:
            caches = [None] * len(self.temporal)
        if not isinstance(caches, (tuple, list)) or len(caches) != len(self.temporal):
            raise ValueError("one streaming cache per temporal block is required")
        next_caches = []
        for layer, cache in zip(self.temporal, caches):
            x, cache = layer(x, cache)
            next_caches.append(cache)
        return x, next_caches
