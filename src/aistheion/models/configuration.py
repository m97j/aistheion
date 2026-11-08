"""Validated configurations for explicit architecture interventions."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ModelConfig:
    image_size: int = 32
    patch_size: int = 8
    proprio_dim: int = 2
    action_dim: int = 2
    width: int = 64
    heads: int = 4
    spatial_layers: int = 1
    temporal_layers: int = 2
    temporal: str = "attention"
    # P002 U3: a causal attention window in ticks for the attention mixers (0 = unlimited). With a window shorter than the
    # cue-to-decision gap, an attention-only backbone cannot reach the cue frames at the decision; a hybrid backbone's
    # delta mixers keep their recurrent state across the window, so persistent memory is separated by construction.
    attention_window: int = 0
    mlp_ratio: int = 3
    max_parameters: int = 1_000_000_000
    vision_pool: str = "flatten"
    fusion: str = "sum"
    fusion_queries: int = 4
    temporal_pattern: tuple[str, ...] | None = None
    latent_dim: int = 0
    latent_hidden_dim: int = 256
    target_mode: str = "online"
    ema_decay: float = .99
    image_height: int | None = None
    latent_standardization: str = "none"
    latent_standardization_momentum: float = .1
    latent_standardization_epsilon: float = 1e-8
    vision_standardization: str = "none"
    vision_standardization_epsilon: float = 1e-8
    vision_standardization_momentum: float = 0.1
    fusion_normalization: str = "none"
    prediction_horizon: int = 1
    # "linear" / "conv": the next-frame pixel head. "none" (P006): no pixel head is kept; the linear head's
    # initialization draws are still consumed, so every module built after it keeps its seeded initialization and a
    # model that never reads the head (behavior cloning) is the linear-head model without that module.
    pixel_head: str = "linear"
    embedding_proprio_head: bool = False
    block_head: bool = False
    latent_partition: tuple[int, ...] | None = None
    block_partition_via_head: bool = False
    # The common policy adapter: a deterministic tanh regression head, or a per-dimension
    # discretized head (policy_bins uniform bins on [-1, 1], cross-entropy, expectation decode).
    policy_head: str = "deterministic"
    policy_bins: int = 21
    # Action chunking (amendment A6): the discretized head predicts policy_chunk future actions from every belief;
    # the executed action is the first unless the streaming executor ensembles the overlapping chunks with weights
    # exp(-policy_ensemble_decay * age) (the ACT form). 1 keeps the one-step head exactly.
    policy_chunk: int = 1
    policy_ensemble_decay: float = 0.01
    cue_readout: bool = False
    cue_classes: int = 2
    cue_register: bool = False
    cue_register_standardize: bool = False
    cue_register_momentum: float = 0.1
    # Run the learned-query spatial pool, the standardizations of the pooled feature and of the cue register, and the
    # register's projection in fp32 under autocast. The profiling unit read a 300x vision-encoder gradient under bf16
    # at the same loss whenever the two standardizations were stacked; the amplifier is the pool's bf16 computation
    # (forcing only the pool into fp32 restores the fp32 gradient). Off: the earlier numerics, bit for bit.
    fp32_pool_path: bool = False
    # P004: reserve pool_reserved_width of the pooled feature's dimensions for the patch tokens of one pixel region
    # [y0, y1, x0, x1] (the cue panel): those dimensions are the projected mean of the region's tokens and nothing else
    # writes them; the learned-query pool keeps the remaining dimensions. 0 = the single shared pool.
    pool_reserved_width: int = 0
    pool_reserved_region: tuple = ()
    # "mean": the projected mean of the region's tokens; "flatten": the projection of the region's tokens concatenated in
    # patch order (the symbol's position inside the region survives).
    pool_reserved_form: str = "mean"

    def __post_init__(self):
        if self.policy_head not in {"deterministic", "discretized"}:
            raise ValueError("policy_head must be deterministic/discretized")
        if type(self.policy_bins) is not int or self.policy_bins < 3:
            raise ValueError("policy_bins must be an integer of at least 3")
        if type(self.policy_chunk) is not int or self.policy_chunk < 1:
            raise ValueError("policy_chunk must be a positive integer")
        if self.policy_chunk > 1 and self.policy_head != "discretized":
            raise ValueError("policy_chunk above 1 requires the discretized head")
        if type(self.policy_ensemble_decay) not in (int, float) or not math.isfinite(self.policy_ensemble_decay) or self.policy_ensemble_decay < 0:
            raise ValueError("policy_ensemble_decay must be a finite nonnegative number")
        if self.latent_partition is not None:
            if isinstance(self.latent_partition, (list, tuple)):
                object.__setattr__(self, "latent_partition", tuple(int(v) if isinstance(v, (int, float)) and float(v).is_integer() else v for v in self.latent_partition))
            parts = self.latent_partition
            if (not isinstance(parts, tuple) or len(parts) != 3 or any(type(v) is not int or v <= 0 for v in parts)):
                raise ValueError("latent_partition must be three positive integer widths (agent, block, rest)")
            if sum(parts) != self.latent_dim:
                raise ValueError("latent_partition widths must sum to latent_dim")
            if not (self.embedding_proprio_head and self.block_head):
                raise ValueError("latent_partition requires the embedding position head and the block heads")
        if type(self.block_partition_via_head) is not bool:
            raise ValueError("block_partition_via_head must be a boolean")
        if self.block_partition_via_head and (self.latent_partition is None or not self.block_head):
            raise ValueError("block_partition_via_head requires latent_partition and the block heads")
        dimensions = (self.image_size, self.patch_size, self.width, self.heads,
                      self.proprio_dim, self.action_dim,
                      self.spatial_layers, self.mlp_ratio, self.fusion_queries,
                      self.max_parameters)
        if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in dimensions):
            raise ValueError("dimensions and parameter cap must be positive integers")
        # temporal_layers 0 is the reactive control of the four-arm study: no temporal mixing, the belief is the fused
        # current observation (attention / hybrid patterns only; a GRU needs at least one layer).
        if not isinstance(self.temporal_layers, int) or isinstance(self.temporal_layers, bool) or self.temporal_layers < 0 or (self.temporal_layers == 0 and self.temporal == "gru"):
            raise ValueError("temporal_layers must be a nonnegative integer (positive for the GRU backbone)")
        if self.image_size % self.patch_size or self.width % self.heads:
            raise ValueError("image/patch and width/heads must divide evenly")
        if self.image_height is not None and (type(self.image_height) is not int
                                             or self.image_height <= 0
                                             or self.image_height % self.patch_size):
            raise ValueError("image_height must be a positive patch-divisible integer or None")
        if (self.width // self.heads) % 2:
            raise ValueError("RoPE head dimension must be even")
        if self.temporal not in {"attention", "gru", "hybrid"}:
            raise ValueError("unknown temporal backbone")
        if not isinstance(self.attention_window, int) or isinstance(self.attention_window, bool) or self.attention_window < 0:
            raise ValueError("attention_window must be a nonnegative integer (0 = unlimited)")
        if self.attention_window and self.temporal == "gru":
            raise ValueError("attention_window applies to attention mixers only")
        if self.vision_pool not in {"flatten", "mean", "attention"}:
            raise ValueError("unknown vision pooling")
        if self.fusion not in {"sum", "gated", "cross_attention"}:
            raise ValueError("unknown modality fusion")
        if self.fusion_normalization not in {"none", "rms"}:
            raise ValueError("fusion_normalization must be none/rms")
        if type(self.prediction_horizon) is not int or self.prediction_horizon < 1:
            raise ValueError("prediction_horizon must be a positive integer")
        if self.pixel_head not in {"linear", "conv", "none"}:
            raise ValueError("pixel_head must be linear/conv/none")
        if self.pixel_head == "conv" and (self.image_shape[1] % 16 or self.image_shape[2] % 16):
            raise ValueError("the convolutional pixel head needs image sides divisible by 16")
        if type(self.latent_dim) is not int or self.latent_dim < 0:
            raise ValueError("latent_dim must be a nonnegative integer")
        if type(self.embedding_proprio_head) is not bool:
            raise ValueError("embedding_proprio_head must be boolean")
        if self.embedding_proprio_head and not self.latent_dim:
            raise ValueError("the embedding proprioception head requires latent_dim > 0")
        if type(self.block_head) is not bool:
            raise ValueError("block_head must be boolean")
        if self.block_head and not self.latent_dim:
            raise ValueError("the block heads require latent_dim > 0")
        if type(self.latent_hidden_dim) is not int or self.latent_hidden_dim <= 0:
            raise ValueError("latent_hidden_dim must be a positive integer")
        if self.target_mode not in {"online", "stopgrad", "ema"}:
            raise ValueError("target_mode must be online/stopgrad/ema")
        if type(self.ema_decay) not in (int, float) or not math.isfinite(self.ema_decay) or not 0 <= self.ema_decay < 1:
            raise ValueError("ema_decay must be finite in [0,1)")
        if self.latent_dim == 0 and self.target_mode != "online":
            raise ValueError("a detached/EMA target requires latent_dim > 0")
        if self.latent_standardization not in {"none", "running", "batch", "initial"}:
            raise ValueError("latent_standardization must be none/running/batch/initial")
        if self.latent_standardization != "none" and self.latent_dim == 0:
            raise ValueError("latent standardization requires latent_dim > 0")
        momentum, epsilon = self.latent_standardization_momentum, self.latent_standardization_epsilon
        if type(momentum) not in (int, float) or not math.isfinite(momentum) or not 0 < momentum <= 1:
            raise ValueError("latent_standardization_momentum must be in (0, 1]")
        if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("latent_standardization_epsilon must be finite and positive")
        if type(self.cue_readout) is not bool:
            raise ValueError("cue_readout must be boolean")
        if type(self.cue_register) is not bool:
            raise ValueError("cue_register must be boolean")
        if type(self.cue_register_standardize) is not bool:
            raise ValueError("cue_register_standardize must be boolean")
        if self.cue_register_standardize and not self.cue_register:
            raise ValueError("cue_register_standardize needs cue_register")
        if type(self.cue_register_momentum) not in (int, float) or not math.isfinite(self.cue_register_momentum) or not 0 < self.cue_register_momentum <= 1:
            raise ValueError("cue_register_momentum must be in (0, 1]")
        if type(self.fp32_pool_path) is not bool:
            raise ValueError("fp32_pool_path must be boolean")
        if self.fp32_pool_path and self.vision_pool != "attention":
            raise ValueError("fp32_pool_path is defined for the learned-query attention pool")
        if type(self.pool_reserved_width) is not int or self.pool_reserved_width < 0:
            raise ValueError("pool_reserved_width must be a nonnegative integer")
        region = tuple(self.pool_reserved_region) if self.pool_reserved_region is not None else ()
        if self.pool_reserved_width:
            if self.vision_pool != "attention":
                raise ValueError("pool_reserved_width is defined for the learned-query attention pool")
            if self.pool_reserved_width >= self.width:
                raise ValueError("pool_reserved_width must leave at least one dimension to the shared pool")
            if len(region) != 4 or any(type(v) is not int or v < 0 for v in region) or region[0] >= region[1] or region[2] >= region[3]:
                raise ValueError("pool_reserved_region must be four nonnegative integers [y0, y1, x0, x1] with y0 < y1 and x0 < x1")
            if region[1] > self.image_shape[1] or region[3] > self.image_shape[2]:
                raise ValueError("pool_reserved_region must lie inside the configured image")
        elif region:
            raise ValueError("pool_reserved_region needs pool_reserved_width")
        if self.pool_reserved_form not in {"mean", "flatten"}:
            raise ValueError("pool_reserved_form must be mean/flatten")
        if type(self.cue_classes) is not int or self.cue_classes < 2:
            raise ValueError("cue_classes must be an integer >= 2")
        if self.vision_standardization not in {"none", "initial", "running"}:
            raise ValueError("vision_standardization must be none/initial/running")
        if self.vision_standardization == "initial" and self.vision_pool == "mean":
            raise ValueError("vision_standardization=initial needs a flatten or attention pool")
        epsilon = self.vision_standardization_epsilon
        if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("vision_standardization_epsilon must be finite and positive")
        momentum = self.vision_standardization_momentum
        if type(momentum) not in (int, float) or not math.isfinite(momentum) or not 0 < momentum <= 1:
            raise ValueError("vision_standardization_momentum must be in (0, 1]")
        if self.temporal_pattern is not None:
            if isinstance(self.temporal_pattern, str):
                raise ValueError("temporal_pattern must be a sequence of mixer names")
            pattern = tuple(self.temporal_pattern)
            object.__setattr__(self, "temporal_pattern", pattern)
            if self.temporal != "hybrid":
                raise ValueError("temporal_pattern requires temporal='hybrid'")
            if len(pattern) != self.temporal_layers:
                raise ValueError("temporal_pattern length must equal temporal_layers")
            if any(kind not in {"attention", "delta"} for kind in pattern):
                raise ValueError("temporal_pattern supports only attention and delta")

    @property
    def image_shape(self):
        """Configured CHW geometry; image_size retains its legacy width meaning."""
        return (3, self.image_height or self.image_size, self.image_size)

    def validate_image_shape(self, shape, *, reconstruct=False):
        """Reject incompatible geometry before allocating or invoking the model."""
        shape = tuple(shape)
        if (len(shape) != 3 or shape[0] != 3 or min(shape) <= 0
                or shape[1] % self.patch_size or shape[2] % self.patch_size):
            raise ValueError("RGB must have three channels and positive patch-divisible height/width")
        if (reconstruct or self.vision_pool == "flatten") and shape != self.image_shape:
            reason = "pixel reconstruction" if reconstruct else "flatten pooling"
            raise ValueError(f"{reason} requires the configured RGB resolution")


def unique_parameters(module):
    """Count every parameter object once, including tied/frozen modules."""
    seen = set()
    return sum(p.numel() for p in module.parameters()
               if id(p) not in seen and not seen.add(id(p)))
