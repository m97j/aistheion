"""Scratch patch transformer with explicit pooling interventions.

The convolution is a non-overlapping patch projection. Bidirectional spatial
attention blocks follow it; this encoder is not a convolution-only network.
"""
import torch
from torch import nn
from torch.nn import functional as F
from ..layers import Block, RMSNorm


class LearnedQueryPool(nn.Module):
    """One learned query attends to all spatial tokens within one frame.

    ``out_width`` narrows the output projection when part of the pooled feature is reserved for another channel.
    """
    def __init__(self, width, heads, out_width=None):
        super().__init__()
        self.heads = heads
        self.query = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.norm = RMSNorm(width)
        self.kv = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width if out_width is None else out_width, bias=False)

    def forward(self, tokens):
        b, n, w = tokens.shape
        q = self.query.expand(b, -1, -1).view(b, 1, self.heads, w // self.heads).transpose(1, 2)
        k, v = self.kv(self.norm(tokens)).view(b, n, 2, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        pooled = F.scaled_dot_product_attention(q, k, v)
        return self.out(pooled.transpose(1, 2).reshape(b, w))


def region_patch_mask(image_shape, patch_size, region):
    """Boolean [N] mask (row-major patch grid) of the patches that intersect the pixel region [y0, y1, x0, x1]."""
    rows, cols = image_shape[1] // patch_size, image_shape[2] // patch_size
    y0, y1, x0, x1 = (int(v) for v in region)
    mask = torch.zeros(rows * cols, dtype=torch.bool)
    for r in range(rows):
        for c in range(cols):
            if r * patch_size < y1 and (r + 1) * patch_size > y0 and c * patch_size < x1 and (c + 1) * patch_size > x0:
                mask[r * cols + c] = True
    return mask


class ReservedRegionChannel(nn.Module):
    """A slice of the pooled feature that only the patch tokens of one pixel region can write.

    ``form="mean"``: the tokens of the region are averaged (a parameter-free pool over the region), normalized and
    projected to the reserved width. ``form="flatten"``: the normalized tokens of the region are concatenated in
    patch order and projected to the reserved width, so the symbol's position inside the region survives (the mean
    cancels the patch differences of a symbol that spans several patches). Nothing outside the region reaches these
    dimensions, so a capacity contest at the shared pool cannot remove what the region's tokens carry (P003 read the
    cue in the panel tokens of every seed while the shared pool lost it on a seed-dependent subset).
    """
    def __init__(self, width, reserved, image_shape, patch_size, region, form="mean"):
        super().__init__()
        if form not in {"mean", "flatten"}:
            raise ValueError("reserved channel form must be mean/flatten")
        self.form = form
        mask = region_patch_mask(image_shape, patch_size, region)
        self.norm = RMSNorm(width)
        self.proj = nn.Linear(width * (int(mask.sum()) if form == "flatten" else 1), reserved, bias=False)
        self.register_buffer("patches", mask, persistent=False)

    def forward(self, tokens):
        b, n, w = tokens.shape
        if n != self.patches.numel():
            raise ValueError("the reserved region channel is defined on the configured patch grid")
        region = self.norm(tokens[:, self.patches])
        if self.form == "flatten":
            return self.proj(region.reshape(b, -1))
        return self.proj(region.mean(dim=1))


class VisionEncoder(nn.Module):
    """Patch transformer with an explicit pooling intervention.

    ``vision_standardization="initial"`` performs a one-time data-dependent
    initialization of the pooled feature: on the first training batch the
    per-dimension mean and standard deviation of the pooled output over the
    valid observations are folded into the pool's last linear layer, after
    which the encoder is a plain network with no runtime statistics. The
    learned-query pool's output projection has no bias by default; the fold
    needs one, so that variant adds a zero-initialized bias without consuming
    random numbers, leaving every other module's seeded initialization intact.

    ``vision_standardization="running"`` standardizes the pooled feature per
    dimension over the valid observations of every training batch (the running
    mean and variance, updated with ``vision_standardization_momentum``, serve
    inference), so that a pooled feature the objective drives toward a constant
    is rescaled to unit spread at every update: the visual pathway keeps its
    scale whatever the objective does to the encoder. No affine follows the
    standardization, so the network cannot shrink it back. The buffers consume
    no random numbers.
    """
    def __init__(self, config):
        super().__init__()
        self.config = c = config
        self.patch = nn.Conv2d(3, c.width, c.patch_size, stride=c.patch_size)
        n = (c.image_shape[1] // c.patch_size) * (c.image_shape[2] // c.patch_size)
        self.spatial_position = nn.Parameter(torch.randn(1, n, c.width) * .02)
        self.spatial = nn.ModuleList([Block(c.width, c.heads, c.mlp_ratio, causal=False,
                                            positional=False) for _ in range(c.spatial_layers)])
        reserved = int(getattr(c, "pool_reserved_width", 0) or 0)
        if c.vision_pool == "flatten":
            self.spatial_pool = nn.Linear(n * c.width, c.width)
        elif c.vision_pool == "attention":
            self.spatial_pool = LearnedQueryPool(c.width, c.heads, out_width=c.width - reserved if reserved else None)
        else:
            self.spatial_pool = None
        self.reserved = (ReservedRegionChannel(c.width, reserved, c.image_shape, c.patch_size, c.pool_reserved_region, getattr(c, "pool_reserved_form", "mean"))
                         if reserved else None)
        self.standardization = c.vision_standardization
        self.epsilon = float(c.vision_standardization_epsilon)
        if self.standardization == "initial":
            if self.spatial_pool is None:
                raise ValueError("initial pooled-feature standardization needs a linear pooling layer")
            for layer, lo, hi in self._fold_layers():
                if layer.bias is None:
                    layer.bias = nn.Parameter(torch.zeros(hi - lo))
            self.register_buffer("initial_standardized", torch.zeros((), dtype=torch.int64))
        if self.standardization == "running":
            self.momentum = float(c.vision_standardization_momentum)
            self.register_buffer("running_mean", torch.zeros(c.width))
            self.register_buffer("running_var", torch.ones(c.width))
            self.register_buffer("running_batches", torch.zeros((), dtype=torch.int64))

    def _running_standardize(self, pooled, valid):
        """Standardize [B,T,W] per dimension: batch statistics over the valid observations while training."""
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            x = pooled.float()
            if self.training:
                if valid is not None:
                    if valid.dtype != torch.bool or valid.shape != x.shape[:-1]:
                        raise ValueError("valid mask must be boolean with the observation geometry")
                    values = x[valid]
                else:
                    values = x.reshape(-1, x.shape[-1])
                if values.shape[0] < 2:
                    raise ValueError("running standardization needs at least two valid observations per batch")
                mean = values.mean(0)
                var = values.var(0, unbiased=False)
                with torch.no_grad():
                    n = values.shape[0]
                    self.running_mean.mul_(1 - self.momentum).add_(self.momentum * mean)
                    self.running_var.mul_(1 - self.momentum).add_(self.momentum * var * n / max(n - 1, 1))
                    self.running_batches.add_(1)
            else:
                mean, var = self.running_mean, self.running_var
            standardized = (x - mean) / (var + self.epsilon).sqrt()
            return standardized if getattr(self.config, "fp32_pool_path", False) else standardized.to(pooled.dtype)

    def _fold_layer(self):
        """The linear layer whose weight and bias absorb the one-time fold (the shared pool's output projection)."""
        pool = self.spatial_pool
        return pool.out if isinstance(pool, LearnedQueryPool) else pool

    def _fold_layers(self):
        """(layer, lo, hi): the linear layers that write the pooled dimensions [lo, hi) and absorb the fold."""
        shared = self._fold_layer()
        layers = [(shared, 0, shared.out_features)]
        if self.reserved is not None:
            layers.append((self.reserved.proj, shared.out_features, self.config.width))
        return layers

    def _attention_pool(self, flat):
        pooled = self.spatial_pool(flat)
        if self.reserved is not None:
            pooled = torch.cat([pooled, self.reserved(flat)], dim=-1)
        return pooled

    def _pool(self, tokens):
        b, t, n, w = tokens.shape
        if self.config.vision_pool == "flatten":
            return self.spatial_pool(tokens.reshape(b*t, n*w)).reshape(b, t, w)
        if self.config.vision_pool == "attention":
            if getattr(self.config, "fp32_pool_path", False):
                with torch.autocast(device_type=tokens.device.type, enabled=False):
                    return self._attention_pool(tokens.reshape(b*t, n, w).float()).reshape(b, t, w)
            return self._attention_pool(tokens.reshape(b*t, n, w)).reshape(b, t, w)
        return tokens.mean(dim=2)

    @torch.no_grad()
    def _fold_initial_statistics(self, tokens, valid):
        """Fold first-batch pooled-feature statistics into the pool's last linear layer, once."""
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            pooled = self._pool(tokens.detach().float())
            if valid is not None:
                if valid.dtype != torch.bool or valid.shape != pooled.shape[:-1]:
                    raise ValueError("valid mask must be boolean with the observation geometry")
                values = pooled[valid]
            else:
                values = pooled.reshape(-1, pooled.shape[-1])
            if values.shape[0] < 2:
                return
            mean = values.mean(0)
            std = (values.var(0, unbiased=False) + self.epsilon).sqrt()
            for layer, lo, hi in self._fold_layers():
                layer.weight.div_(std[lo:hi, None])
                layer.bias.sub_(mean[lo:hi]).div_(std[lo:hi])
            self.initial_standardized.fill_(1)

    def _position(self, h, w):
        c = self.config
        if (h, w) == c.image_shape[1:]:
            return self.spatial_position
        base_h, base_w = (size // c.patch_size for size in c.image_shape[1:])
        grid = self.spatial_position.reshape(1, base_h, base_w, c.width).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, (h // c.patch_size, w // c.patch_size),
                             mode="bicubic", align_corners=False)
        return grid.flatten(2).transpose(1, 2)

    def tokens(self, rgb):
        """Return differentiable [B,T,N,W] spatial tokens, without temporal mixing.

        Mean/query pooling allows patch-divisible alternate spatial resolutions.
        The learned position grid is interpolated; this is shape support, not a
        claim that untrained resolution transfer preserves model quality.
        """
        if rgb.ndim != 5:
            raise ValueError("RGB must have shape [B,T,3,H,W]")
        b, t, ch, h, w = rgb.shape
        c = self.config
        if min(b, t) <= 0:
            raise ValueError("RGB dimensions must be positive and patch-divisible with 3 channels")
        c.validate_image_shape((ch, h, w))
        x = self.patch(rgb.reshape(b*t, ch, h, w)).flatten(2).transpose(1, 2)
        x = x + self._position(h, w)
        for layer in self.spatial:
            x, _ = layer(x)
        return x.reshape(b, t, x.shape[1], c.width)

    def pool(self, tokens, valid=None):
        """Pool [B,T,N,W] tokens to [B,T,W]; ``valid`` names the observations that may fold."""
        if tokens.ndim != 4:
            raise ValueError("tokens must have shape [B,T,N,W]")
        if self.standardization == "initial" and self.training and int(self.initial_standardized) == 0:
            self._fold_initial_statistics(tokens, valid)
        pooled = self._pool(tokens)
        if self.standardization == "running":
            pooled = self._running_standardize(pooled, valid)
        return pooled

    def forward(self, rgb, valid=None):
        return self.pool(self.tokens(rgb), valid)
