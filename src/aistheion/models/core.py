"""Scratch perception -> causal belief -> candidate-action dynamics -> control."""
from collections import OrderedDict
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from ..layers import RMSNorm
from .configuration import ModelConfig, unique_parameters
from .vision import VisionEncoder
from .fusion import MultimodalFusion
from .temporal import TemporalBackbone
from .predictive import LatentProjector


_LEGACY_PREFIX = {
    "patch": "vision.patch", "spatial_position": "vision.spatial_position",
    "spatial": "vision.spatial", "spatial_pool": "vision.spatial_pool",
    "proprio": "fusion.proprio", "past_action": "fusion.past_action",
    "gru": "backbone.gru", "temporal": "backbone.temporal",
}
MODEL_STATE_LAYOUT_VERSION = 2


def migrate_legacy_state_dict(state_dict):
    """Map the original flat module keys to composed model keys, without mutation.

    This only migrates parameter names. It does not authorize exact optimizer or
    training resume across changed code/config contracts. Tensor shapes and
    missing/unexpected parameters are still checked by load_state_dict(strict=True).
    Mixed old/new namespaces are rejected rather than silently overwriting keys.
    """
    legacy = any(key.split(".")[0] in _LEGACY_PREFIX for key in state_dict)
    modern = any(key.startswith(("vision.", "fusion.", "backbone.")) for key in state_dict)
    if legacy and modern:
        raise ValueError("mixed legacy and modular state_dict namespaces")
    if not legacy:
        return state_dict

    def rename(key):
        prefix, dot, tail = key.partition(".")
        return _LEGACY_PREFIX.get(prefix, prefix) + dot + tail

    migrated = OrderedDict((rename(key), value) for key, value in state_dict.items())
    if hasattr(state_dict, "_metadata"):
        migrated._metadata = OrderedDict((rename(key), value)
                                          for key, value in state_dict._metadata.items())
    return migrated


class ConvPixelDecoder(nn.Module):
    """Belief -> coarse grid -> four stride-2 transposed convolutions -> logits over 3xHxW.

    Shared spatial filters render an object at any position with the same weights,
    which a linear map from the belief cannot do; the output is flattened to the
    linear head's interface and the caller applies the sigmoid.
    """
    def __init__(self, width, image_shape, channels=(128, 64, 32, 16)):
        super().__init__()
        c, h, w = image_shape
        if h % 16 or w % 16:
            raise ValueError("the convolutional pixel head needs image sides divisible by 16")
        self.grid, self.channels, self.output_size = (h // 16, w // 16), tuple(channels), c * h * w
        self.stem = nn.Linear(width, channels[0] * self.grid[0] * self.grid[1])
        layers, cin = [], channels[0]
        for cout in channels[1:]:
            layers += [nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1), nn.SiLU()]
            cin = cout
        layers.append(nn.ConvTranspose2d(cin, c, 4, stride=2, padding=1))
        self.deconv = nn.Sequential(*layers)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        """Variance-preserving initialization; the framework default leaves the decoder's
        input sensitivity near zero (measured gradient on the belief 2e-7 at initialization)."""
        nn.init.normal_(self.stem.weight, std=self.stem.in_features ** -0.5)
        nn.init.zeros_(self.stem.bias)
        for layer in self.deconv:
            if isinstance(layer, nn.ConvTranspose2d):
                # With kernel 4 and stride 2 every output position sums four taps per input channel.
                nn.init.normal_(layer.weight, std=(2.0 / (layer.in_channels * 4)) ** 0.5)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        lead = x.shape[:-1]
        y = self.stem(x.reshape(-1, x.shape[-1])).view(-1, self.channels[0], *self.grid)
        return self.deconv(y).reshape(*lead, self.output_size)


class MaskedLinear(nn.Linear):
    """A linear map that reads only the input coordinates named by a fixed mask.

    The mask is applied to the weight in the forward pass, so the masked entries receive no gradient
    by autograd (they are zeroed at initialization and stay exactly zero under decoupled weight
    decay), the map survives device moves and deep copies, and the parameter count is that of the
    plain linear map. The initialization draws the same random numbers as ``nn.Linear``.
    """

    def __init__(self, in_features, out_features, mask):
        super().__init__(in_features, out_features)
        mask = torch.as_tensor(mask, dtype=torch.float32)
        if mask.shape != (in_features,) or not bool(((mask == 0) | (mask == 1)).all()) or not bool(mask.any()):
            raise ValueError("mask must be a binary vector over the input coordinates with at least one 1")
        self.register_buffer("mask", mask)
        with torch.no_grad():
            self.weight.mul_(mask)

    def forward(self, x):
        return F.linear(x, self.weight * self.mask, self.bias)


def partition_mask(latent_dim, start, width):
    mask = torch.zeros(latent_dim)
    mask[start:start + width] = 1.0
    return mask


class DiscretizedPolicyHead(nn.Module):
    """Per-dimension classification over uniform bins on [-1, 1]; the executed action is the expectation.

    ``forward`` returns logits [..., action_dim, bins] for the cross-entropy objective; ``decode`` turns
    logits into bounded actions. Registered as the action-distribution adapter alternative to the
    deterministic regression head; not a diffusion or flow policy.
    """
    def __init__(self, width, action_dim, bins, chunk=1):
        super().__init__()
        if type(bins) is not int or bins < 3:
            raise ValueError("bins must be an integer of at least 3")
        if type(chunk) is not int or chunk < 1:
            raise ValueError("chunk must be a positive integer")
        self.action_dim, self.bins, self.chunk = action_dim, bins, chunk
        self.net = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, chunk * action_dim * bins))
        self.register_buffer("centers", torch.linspace(-1., 1., bins))

    def forward(self, belief):
        """Logits [..., action_dim, bins] for a one-step head; [..., chunk, action_dim, bins] for a chunked head (A6)."""
        if self.chunk == 1:
            return self.net(belief).reshape(*belief.shape[:-1], self.action_dim, self.bins)
        return self.net(belief).reshape(*belief.shape[:-1], self.chunk, self.action_dim, self.bins)

    def decode(self, logits):
        return (logits.float().softmax(dim=-1) * self.centers).sum(dim=-1).to(logits.dtype)

    def targets(self, actions):
        """The bin index of each bounded action (uniform bins, nearest center)."""
        if actions.shape[-1] != self.action_dim:
            raise ValueError("action dimension differs from the head")
        return ((actions.float().clamp(-1., 1.) + 1.) / 2. * (self.bins - 1)).round().long()


class AistheionModel(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = c = config
        # Component ordering intentionally retains legacy default seeded initialization.
        self.vision = VisionEncoder(c)
        self.fusion = MultimodalFusion(c)
        self.backbone = TemporalBackbone(c)
        self.belief_norm = RMSNorm(c.width)
        if c.policy_head == "discretized":
            self.policy = DiscretizedPolicyHead(c.width, c.action_dim, c.policy_bins, c.policy_chunk)
        else:
            self.policy = nn.Sequential(nn.Linear(c.width, c.width), nn.SiLU(),
                                        nn.Linear(c.width, c.action_dim), nn.Tanh())
        self.transition = nn.Sequential(nn.Linear(c.width + c.action_dim, c.width * 2),
                                        nn.SiLU(), nn.Linear(c.width * 2, c.width))
        if c.pixel_head == "conv":
            self.pixel_head = ConvPixelDecoder(c.width, c.image_shape)
        elif c.pixel_head == "none":
            # P006: no pixel head is kept (behavior cloning never executes it; at width 512 the linear head alone would
            # hold 99 M parameters). The linear head is drawn and discarded so that every module built after it keeps
            # the seeded initialization of the linear-head model.
            nn.Linear(c.width, 3 * c.image_shape[1] * c.image_shape[2])
            self.pixel_head = None
        else:
            self.pixel_head = nn.Linear(c.width, 3 * c.image_shape[1] * c.image_shape[2])
        self.proprio_head = nn.Linear(c.width, c.proprio_dim)
        # A linear readout of the cue index from the belief, trained only by the cue-retention term; the actor never reads it.
        self.cue_head = nn.Linear(c.width, c.cue_classes) if c.cue_readout else None
        # The cue register: the first observation's visual feature, projected and added to every later observation's.
        self.register_proj = nn.Linear(c.width, c.width) if c.cue_register else None
        if c.cue_register_standardize:
            # running statistics of the register across windows (no random numbers consumed)
            self.register_buffer("register_mean", torch.zeros(c.width))
            self.register_buffer("register_var", torch.ones(c.width))
            self.register_buffer("register_batches", torch.zeros((), dtype=torch.int64))

        if c.cue_readout:
            # running statistics of the panel-feature retention target (no random numbers consumed)
            self.register_buffer("cue_target_mean", torch.zeros(c.cue_classes))
            self.register_buffer("cue_target_var", torch.ones(c.cue_classes))
            self.register_buffer("cue_target_batches", torch.zeros((), dtype=torch.int64))
        if c.latent_dim:
            # Only the embedding projector may be standardized; the predictor must be
            # free to match whatever coordinates the (standardized) target uses.
            self.latent_projector = LatentProjector(c.width, c.latent_hidden_dim, c.latent_dim,
                                                    standardization=c.latent_standardization,
                                                    momentum=c.latent_standardization_momentum,
                                                    epsilon=c.latent_standardization_epsilon)
            self.latent_predictor = LatentProjector(c.width, c.latent_hidden_dim, c.latent_dim)
            if c.target_mode == "ema":
                self.target_vision = deepcopy(self.vision).requires_grad_(False).eval()
                self.target_projector = deepcopy(self.latent_projector).requires_grad_(False).eval()
                self.register_buffer("target_updates", torch.zeros((), dtype=torch.int64))
        # A factored latent: the embedding position head reads only the agent partition and the
        # embedding block head only the block partition, through fixed input masks (the masked
        # weights are zero and receive no gradient, so the heads' row spaces lie in their partitions
        # and the parameter count is unchanged); the partition-weighted prediction loss of the
        # objective reads the same widths.
        partition = c.latent_partition
        if c.embedding_proprio_head:
            # An explicit position target on the projected embedding: the latent target
            # itself must hold the agent position, whatever else the encoder renders.
            if partition is None:
                self.embedding_proprio_head = nn.Linear(c.latent_dim, c.proprio_dim)
            else:
                self.embedding_proprio_head = MaskedLinear(c.latent_dim, c.proprio_dim, partition_mask(c.latent_dim, 0, partition[0]))
        if c.block_head:
            # Explicit block-centroid targets: a head on the rolled belief (the block's
            # image position H ticks ahead under the candidate actions) and a head on the
            # projected embedding (the block of its own frame), so the belief path and the
            # latent target must both hold the manipulated object, as they hold the agent.
            self.block_head = nn.Linear(c.width, 2)
            if partition is None:
                self.embedding_block_head = nn.Linear(c.latent_dim, 2)
            else:
                self.embedding_block_head = MaskedLinear(c.latent_dim, 2, partition_mask(c.latent_dim, partition[0], partition[1]))
        if c.block_partition_via_head:
            # The block partition of the predicted latent is a function of the rolled block head's two
            # outputs only (a small map from the predicted future centroid to the partition's width), so the
            # latent target's block partition can be predicted only through the belief path's block head,
            # which is action-conditioned; constructed last so that every other module keeps its seeded
            # initialization.
            self.block_partition_head = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, partition[1]))
        count = unique_parameters(self)
        if count > min(c.max_parameters, 1_000_000_000):
            raise ValueError(f"scratch system parameter cap exceeded: {count}")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return super().load_state_dict(migrate_legacy_state_dict(state_dict),
                                       strict=strict, assign=assign)

    # Read-only aliases keep old model inspection code working, without registering
    # the same module twice or duplicating state_dict entries.
    @property
    def patch(self):
        return self.vision.patch

    @property
    def spatial_position(self):
        return self.vision.spatial_position

    @property
    def spatial(self):
        return self.vision.spatial

    @property
    def spatial_pool(self):
        return self.vision.spatial_pool

    @property
    def proprio(self):
        return self.fusion.proprio

    @property
    def past_action(self):
        return self.fusion.past_action

    @property
    def gru(self):
        return self.backbone.gru

    @property
    def temporal(self):
        return self.backbone.temporal

    def visual_tokens(self, rgb):
        """Differentiable [B,T,N,W] interface for future token-level objectives."""
        return self.vision.tokens(rgb)

    def encode(self, rgb):
        return self.vision(rgb)

    def train(self, mode=True):
        super().train(mode)
        if self.config.target_mode == "ema":
            self.target_vision.eval()
            self.target_projector.eval()
        return self

    @torch.no_grad()
    def update_target(self):
        """Call once after a successful predictive optimizer step, never on eval."""
        if self.config.target_mode != "ema":
            return
        for online, target in ((self.vision, self.target_vision),
                               (self.latent_projector, self.target_projector)):
            for source, destination in zip(online.parameters(), target.parameters()):
                destination.lerp_(source, 1 - self.config.ema_decay)
            for source, destination in zip(online.buffers(), target.buffers()):
                destination.copy_(source)
        self.target_updates.add_(1)

    def rollout_belief(self, belief, actions, horizon=None):
        """Roll every belief[t] forward H ticks with actions[t:t+H]; T-H+1 positions."""
        horizon = self.config.prediction_horizon if horizon is None else horizon
        t = actions.shape[1]
        if type(horizon) is not int or horizon < 1:
            raise ValueError("prediction horizon must be a positive integer")
        if horizon > t or belief.shape[1] != t:
            raise ValueError("prediction horizon exceeds the action window")
        h = belief[:, :t - horizon + 1]
        for j in range(horizon):
            h = h + self.transition(torch.cat((h, actions[:, j:j + t - horizon + 1]), dim=-1))
        return h

    def predict_horizon(self, belief, actions, horizon=None):
        """Open-loop prediction of z[t+H] from every belief[t] with actions[t:t+H].

        ``horizon`` defaults to the configured ``prediction_horizon``. The
        transition is applied H times from each belief that has a full action
        window ahead of it, then the latent predictor reads the rolled belief;
        the result has T-H+1 positions. H=1 is the adjacent-tick prediction.
        """
        return self.predict_latent(self.rollout_belief(belief, actions, horizon))

    def predict_latent(self, rolled):
        """The latent predictor on a rolled belief; with ``block_partition_via_head`` the block partition of
        the prediction is replaced by the block-partition head applied to the rolled block head's output."""
        prediction = self.latent_predictor(rolled)
        if not self.config.block_partition_via_head:
            return prediction
        _, block, _ = self.latent_partition_slices()
        via = self.block_partition_head(self.block_head(rolled))
        return torch.cat((prediction[..., :block.start], via, prediction[..., block.stop:]), dim=-1)

    def forward_latent(self, rgb, proprio, actions, *, action_conditioning=True, observation_mask=None):
        """Predict z[t+H] from observation history <=t and candidate actions[t:t+H].

        H is the configured ``prediction_horizon`` (1 by default). Target frames
        never enter the causal backbone or actor. The per-frame projector has no
        batch statistics in its forward pass; optional running standardization
        reads buffered statistics and refreshes them only from the valid
        observations named by ``observation_mask`` (all observations when None),
        and the one-time folds of the pooled feature or of the projected
        embedding use the same valid observations. Online targets intentionally
        receive prediction gradients unless stopgrad/EMA is explicitly configured.
        """
        if not self.config.latent_dim:
            raise ValueError("latent prediction requires model.latent_dim > 0")
        self._validate_sequence(rgb, proprio, actions)
        if observation_mask is not None and (observation_mask.dtype != torch.bool
                                             or observation_mask.shape != rgb.shape[:2]):
            raise ValueError("observation_mask must be a boolean [B,T+1] tensor")
        # The cue register belongs to the actor path; the latent path leaves its modules untouched (so a model pretrained
        # with the register modules present initializes the register adapter with the same state dict).
        folded_before = self._fold_flags()
        tokens = self.visual_tokens(rgb)
        features = self.vision.pool(tokens, valid=observation_mask)
        embeddings = self.latent_projector(features, valid=observation_mask)
        if self.config.target_mode == "ema":
            self._copy_folded_targets(folded_before)
        previous = torch.cat((torch.zeros_like(actions[:, :1]), actions[:, :-1]), 1)
        fused = self.fusion(features[:, :-1], proprio[:, :-1], previous,
                            tokens[:, :-1] if self.config.fusion == "cross_attention" else None)
        hidden, _ = self.backbone(fused)
        belief = self.belief_norm(hidden)
        candidate = actions if action_conditioning else torch.zeros_like(actions)
        horizon = self.config.prediction_horizon
        rolled = self.rollout_belief(belief, candidate, horizon)
        next_latent = self.predict_latent(rolled)
        if self.config.target_mode == "ema":
            with torch.no_grad():
                target = self.target_projector(self.target_vision(rgb[:, horizon:]))
        else:
            target = embeddings[:, horizon:]
            if self.config.target_mode == "stopgrad":
                target = target.detach()
        policy, policy_logits = self.policy_outputs(belief)
        out = {"belief": belief, "policy": policy, "policy_logits": policy_logits,
               "embeddings": embeddings, "target_latent": target,
               "next_latent": next_latent, "next_proprio": self.proprio_head(rolled),
               "rolled": rolled, "pooled": features, "horizon": horizon}
        if self.config.embedding_proprio_head:
            out["embedding_proprio"] = self.embedding_proprio_head(embeddings)
        if self.config.block_head:
            out["next_block"] = self.block_head(rolled)
            out["embedding_block"] = self.embedding_block_head(embeddings)
        return out

    def latent_partition_slices(self):
        """The (agent, block, rest) coordinate slices of a factored latent, or None."""
        parts = self.config.latent_partition
        if parts is None:
            return None
        bounds = [0]
        for width in parts:
            bounds.append(bounds[-1] + width)
        return tuple(slice(bounds[i], bounds[i + 1]) for i in range(3))

    def _fold_flags(self):
        """Current state of every one-time fold buffer: 0 pending, 1 done, None absent."""
        flags = {}
        for name in ("vision", "latent_projector"):
            flag = getattr(getattr(self, name, None), "initial_standardized", None)
            flags[name] = None if flag is None else int(flag)
        return flags

    @torch.no_grad()
    def _copy_folded_targets(self, before):
        """After a one-time fold, the EMA target restarts from the folded weights.

        The fold changes the online parameters in place; lerping the target
        toward them would leave the target in the pre-fold coordinates for
        hundreds of updates. Copying the whole module keeps the fold flag too.
        """
        after = self._fold_flags()
        for name, target in (("vision", "target_vision"), ("latent_projector", "target_projector")):
            if before[name] == 0 and after[name] == 1:
                getattr(self, target).load_state_dict(getattr(self, name).state_dict())

    def _validate_sequence(self, rgb, proprio, actions):
        if rgb.ndim != 5 or proprio.ndim != 3 or actions.ndim != 3:
            raise ValueError("expected RGB [B,T+1,3,H,W], proprio [B,T+1,P], actions [B,T,A]")
        b, t = actions.shape[:2]
        if min(b, t) <= 0 or rgb.shape[:2] != (b, t + 1) or proprio.shape[:2] != (b, t + 1):
            raise ValueError("expected T positive actions and T+1 observations with matching batch sizes")
        if proprio.shape[-1] != self.config.proprio_dim or actions.shape[-1] != self.config.action_dim:
            raise ValueError("proprio/action dimensions do not match config")
        self.config.validate_image_shape(rgb.shape[-3:])

    def policy_outputs(self, belief):
        """(executed actions, logits or None): the executed action is what the actor and the streaming
        interface see; the logits exist only for the discretized head's objective."""
        raw = self.policy(belief)
        if self.config.policy_head == "discretized":
            decoded = self.policy.decode(raw)
            return (decoded[..., 0, :] if self.config.policy_chunk > 1 else decoded), raw
        return raw, None

    def policy_chunk(self, belief):
        """The decoded action chunk [..., chunk, action_dim] of a chunked head (A6); a one-step head gives chunk 1."""
        raw = self.policy(belief)
        if self.config.policy_head != "discretized":
            return raw.unsqueeze(-2)
        decoded = self.policy.decode(raw)
        return decoded if self.config.policy_chunk > 1 else decoded.unsqueeze(-2)

    def forward_policy(self, rgb, proprio, actions, *, observation_mask=None):
        """Teacher-forced BC from reset; current actions never enter their actor output.

        Inactive prediction heads are not executed. The final target observation
        is ignored by the actor, including for rectangular input geometries.
        """
        self._validate_sequence(rgb, proprio, actions)
        if observation_mask is not None and (observation_mask.dtype != torch.bool or observation_mask.shape != rgb.shape[:2]):
            raise ValueError("observation_mask must be a boolean [B,T+1] tensor")
        previous = torch.cat((torch.zeros_like(actions[:, :1]), actions[:, :-1]), 1)
        belief, policy, _ = self.observe(rgb[:, :-1], proprio[:, :-1], previous, observation_mask=None if observation_mask is None else observation_mask[:, :-1])
        out = {"belief": belief, "policy": policy}
        if self.config.policy_head == "discretized":
            out["policy_logits"] = self.policy(belief)
        return out

    def _standardize_register(self, register):
        """Standardize the [B,1,W] register per dimension across the batch's windows (running estimates at inference)."""
        with torch.autocast(device_type=register.device.type, enabled=False):
            x = register.float()
            if self.training:
                if x.shape[0] < 2:
                    raise ValueError("register standardization needs at least two windows per batch")
                mean = x.mean(dim=(0, 1)); var = x.var(dim=(0, 1), unbiased=False)
                with torch.no_grad():
                    m = float(self.config.cue_register_momentum); n = x.shape[0]
                    self.register_mean.mul_(1 - m).add_(m * mean); self.register_var.mul_(1 - m).add_(m * var * n / max(n - 1, 1)); self.register_batches.add_(1)
            else:
                mean, var = self.register_mean, self.register_var
            standardized = (x - mean) / (var + 1e-8).sqrt()
            return standardized if self.config.fp32_pool_path else standardized.to(register.dtype)

    def fused_inputs(self, rgb, proprio, previous_actions, *, register=None, observation_mask=None):
        """The frame-local input of the causal backbone, [B,T,W], and the cue register it used (None without the register).

        The pooled visual feature (with the cue register's projection added when the register is on) is fused with the
        proprioception and the previous action; with the cross-attention fusion the patch tokens also reach the fusion's
        learned queries, which the pooled feature (register included) conditions. ``register`` is a captured [B,1,W]
        register of a streaming episode; None captures it from the first observation.
        """
        tokens = self.visual_tokens(rgb) if self.config.fusion == "cross_attention" else None
        visual = self.vision.pool(tokens, valid=observation_mask) if tokens is not None else self.vision(rgb, valid=observation_mask)
        if self.register_proj is not None:
            if register is None:
                register = visual[:, :1]
                if self.config.cue_register_standardize:
                    register = self._standardize_register(register)
            if self.config.fp32_pool_path:
                with torch.autocast(device_type=visual.device.type, enabled=False):
                    visual = visual.float() + self.register_proj(register.float())
            else:
                visual = visual + self.register_proj(register)
        return self.fusion(visual, proprio, previous_actions, tokens), register

    def observe(self, rgb, proprio, previous_actions, caches=None, *, observation_mask=None, return_chunk=False):
        """Only observations <=t and actions <t belong in this interface.

        Full training windows reset state. Streaming caller resets caches per
        episode and is responsible for passing previous, not current, actions.
        The training forward method enforces the shift itself. ``observation_mask``
        names the real observations of a padded window: it only reaches the vision
        encoder's one-time pooled-feature fold and never changes an output. With the
        cue register the first observation's visual feature is captured (at the first
        call of a streaming episode, or at the window's first observation), its
        projection is added to every observation's visual feature, and the caches
        carry it as ``{"backbone": ..., "cue_register": ...}``.
        """
        if rgb.shape[:2] != proprio.shape[:2] or rgb.shape[:2] != previous_actions.shape[:2]:
            raise ValueError("observation/previous-action length mismatch")
        if proprio.shape[-1] != self.config.proprio_dim or previous_actions.shape[-1] != self.config.action_dim:
            raise ValueError("proprio/action dimensions do not match config")
        backbone_caches = caches.get("backbone") if isinstance(caches, dict) else caches
        register = caches.get("cue_register") if isinstance(caches, dict) else None
        x, register = self.fused_inputs(rgb, proprio, previous_actions, register=register, observation_mask=observation_mask)
        x, next_caches = self.backbone(x, backbone_caches)
        if self.register_proj is not None:
            next_caches = {"backbone": next_caches, "cue_register": register}
        belief = self.belief_norm(x)
        if return_chunk:
            return belief, self.policy_chunk(belief), next_caches
        return belief, self.policy_outputs(belief)[0], next_caches

    def imagine(self, belief, candidate_actions):
        """Open-loop latent rollout with candidate actions [B,H,A]."""
        if candidate_actions.ndim != 3 or candidate_actions.shape[1] == 0:
            raise ValueError("candidate_actions must contain at least one rollout step")
        h = belief
        states = []
        for a in candidate_actions.unbind(1):
            h = h + self.transition(torch.cat((h, a), -1))
            states.append(h)
        states = torch.stack(states, 1)
        c = self.config
        if self.pixel_head is None:
            raise ValueError("this model keeps no pixel head (model.pixel_head='none'); imagined frames are unavailable")
        pixels = self.pixel_head(states).sigmoid().reshape(*states.shape[:2], *c.image_shape)
        return {"belief": states, "rgb": pixels, "proprio": self.proprio_head(states)}

    def forward(self, rgb, proprio, actions):
        # rgb/proprio T+1 and executed action T: actor sees only prefix T.
        self._validate_sequence(rgb, proprio, actions)
        self.config.validate_image_shape(rgb.shape[-3:], reconstruct=True)
        out = self.forward_policy(rgb, proprio, actions)
        belief, policy = out["belief"], out["policy"]
        flat = self.imagine(belief.flatten(0, 1), actions.flatten(0, 1).unsqueeze(1))
        return {"belief": belief, "policy": policy,
                "next_rgb": flat["rgb"].reshape_as(rgb[:, 1:]),
                "next_proprio": flat["proprio"].reshape_as(proprio[:, 1:])}
