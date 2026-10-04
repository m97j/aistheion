"""Frame-local RGB, proprioception and past-action fusion.

All variants receive exactly the same allowed information. No language or
cross-modal target-encoder alignment objective is implied by feature fusion.
"""
import torch
from torch import nn
from torch.nn import functional as F
from ..layers import RMSNorm


class QueryBottleneck(nn.Module):
    def __init__(self, width, heads, queries):
        super().__init__()
        self.heads = heads
        self.queries = nn.Parameter(torch.randn(1, queries, width) * .02)
        self.modality_type = nn.Parameter(torch.randn(3, width) * .02)
        self.qnorm = RMSNorm(width)
        self.kvnorm = RMSNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, pooled_visual, visual_tokens, proprio, past_action):
        b, t, n, w = visual_tokens.shape
        # The selected visual pool conditions the learned queries, so its
        # parameters remain active and pooling is an explicit intervention.
        query = self.queries + pooled_visual.reshape(b*t, 1, w)
        visual = visual_tokens.reshape(b*t, n, w) + self.modality_type[0]
        prop = proprio.reshape(b*t, 1, w) + self.modality_type[1]
        action = past_action.reshape(b*t, 1, w) + self.modality_type[2]
        tokens = torch.cat((visual, prop, action), dim=1)
        q = self.q(self.qnorm(query)).view(b*t, -1, self.heads, w // self.heads).transpose(1, 2)
        k, v = self.kv(self.kvnorm(tokens)).view(b*t, n+2, 2, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(b*t, -1, w)
        return (query + self.out(attended)).mean(dim=1).reshape(b, t, w)


class MultimodalFusion(nn.Module):
    """Fuse the pooled visual feature with proprioception and previous-action embeddings.

    ``fusion_normalization="rms"`` applies one RMSNorm per modality (visual,
    proprioception, previous action) before the selected fusion, so that no
    modality can dominate the fused input by scale alone; the per-frame
    normalization reads only that frame's own feature. The RMSNorm scales are
    initialized to one without consuming random numbers, so every other
    module's seeded initialization is unchanged. Default: no normalization.
    """
    def __init__(self, config):
        super().__init__()
        self.config = c = config
        self.proprio = nn.Linear(c.proprio_dim, c.width)
        self.past_action = nn.Linear(c.action_dim, c.width, bias=False)
        self.gate = None
        self.bottleneck = None
        if c.fusion == "gated":
            self.gate = nn.Linear(3 * c.width, 3)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        elif c.fusion == "cross_attention":
            self.bottleneck = QueryBottleneck(c.width, c.heads, c.fusion_queries)
        self.visual_norm = self.proprio_norm = self.action_norm = None
        if c.fusion_normalization == "rms":
            self.visual_norm, self.proprio_norm, self.action_norm = (RMSNorm(c.width) for _ in range(3))

    def forward(self, visual, proprio, previous_actions, visual_tokens=None):
        prop, action = self.proprio(proprio), self.past_action(previous_actions)
        if self.visual_norm is not None:
            visual, prop, action = self.visual_norm(visual), self.proprio_norm(prop), self.action_norm(action)
        if self.config.fusion == "sum":
            return visual + prop + action
        if self.config.fusion == "gated":
            # Factor 3 makes equal logits recover the legacy sum amplitude.
            weights = 3 * self.gate(torch.cat((visual, prop, action), dim=-1)).softmax(dim=-1)
            return (torch.stack((visual, prop, action), dim=-2) * weights.unsqueeze(-1)).sum(-2)
        if visual_tokens is None:
            raise ValueError("cross_attention requires spatial vision tokens")
        return self.bottleneck(visual, visual_tokens, prop, action)
