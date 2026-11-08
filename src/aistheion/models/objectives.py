"""Explicit reconstruction, behavior-cloning and latent predictive objectives.

Reset-origin episode masks separate permitted history from supervised targets.
The latent objective is a research adaptation, not an original LeWM reproduction.
"""
import math
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from .predictive import sigreg, variance_floor, representation_diagnostics


@dataclass(frozen=True)
class ObjectiveConfig:
    name: str = "pixel"
    sigreg_weight: float = .09
    sigreg_knots: int = 17
    sigreg_projections: int = 1024
    action_conditioning: bool = True
    variance_weight: float = 0.
    variance_target_std: float = 1.
    variance_epsilon: float = 1e-4
    proprio_weight: float = 0.
    pixel_weight: float = 0.
    reconstruction_weight: float = 0.
    reconstruction_weighting: str = "uniform"
    # Cue-region weighting (P002 U2): the frame rectangle [y0, y1, x0, x1] of the cue panel and the per-pixel weight it
    # receives inside the reconstruction or next-frame term (the map is normalized to a mean of one over the frame, so
    # the term's scale is unchanged and only the share of the panel in the loss grows).
    cue_region: tuple = ()
    cue_region_weight: float = 1.
    pixel_weighting: str = "uniform"
    embedding_proprio_weight: float = 0.
    block_weight: float = 0.
    embedding_block_weight: float = 0.
    action_contrast_weight: float = 0.
    action_contrast_delta: float = 0.02
    action_contrast_normalize: bool = False
    latent_partition_weighting: str = "none"
    partition_sigreg_weight: float = 0.
    predicted_block_weight: float = 0.
    predicted_block_weighting: str = "uniform"
    decision_tick_weight: float = 1.
    cue_retention_weight: float = 0.
    cue_retention_target: str = "label"
    cue_blank_tick: int = 2
    cue_target_momentum: float = 0.3

    def __post_init__(self):
        if self.name not in {"pixel", "latent_sigreg"}:
            raise ValueError("objective name must be pixel/latent_sigreg")
        if type(self.decision_tick_weight) not in (int, float) or not math.isfinite(self.decision_tick_weight) or self.decision_tick_weight <= 0:
            raise ValueError("decision_tick_weight must be finite and positive")
        if type(self.cue_retention_weight) not in (int, float) or not math.isfinite(self.cue_retention_weight) or self.cue_retention_weight < 0:
            raise ValueError("cue_retention_weight must be finite and nonnegative")
        if self.cue_retention_target not in {"label", "panel_feature", "pair_contrast"}:
            raise ValueError("cue_retention_target must be label/panel_feature/pair_contrast")
        if type(self.cue_blank_tick) is not int or self.cue_blank_tick < 1:
            raise ValueError("cue_blank_tick must be a positive integer")
        if type(self.cue_target_momentum) not in (int, float) or not math.isfinite(self.cue_target_momentum) or not 0 < self.cue_target_momentum <= 1:
            raise ValueError("cue_target_momentum must be in (0, 1]")
        if type(self.sigreg_weight) not in (int, float) or not math.isfinite(self.sigreg_weight) or self.sigreg_weight < 0:
            raise ValueError("sigreg_weight must be finite and nonnegative")
        if type(self.sigreg_knots) is not int or self.sigreg_knots < 2:
            raise ValueError("sigreg_knots must be an integer >= 2")
        if type(self.sigreg_projections) is not int or self.sigreg_projections < 1:
            raise ValueError("sigreg_projections must be a positive integer")
        if type(self.action_conditioning) is not bool:
            raise ValueError("action_conditioning must be boolean")
        if (type(self.variance_weight) not in (int, float) or not math.isfinite(self.variance_weight)
                or self.variance_weight < 0):
            raise ValueError("variance_weight must be finite and nonnegative")
        for name in ("variance_target_std", "variance_epsilon"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.variance_weight and self.name != "latent_sigreg":
            raise ValueError("variance regularization requires latent_sigreg objective")
        if (type(self.proprio_weight) not in (int, float) or not math.isfinite(self.proprio_weight)
                or self.proprio_weight < 0):
            raise ValueError("proprio_weight must be finite and nonnegative")
        if self.proprio_weight and self.name != "latent_sigreg":
            raise ValueError("the proprioception prediction term requires latent_sigreg objective")
        if (type(self.pixel_weight) not in (int, float) or not math.isfinite(self.pixel_weight)
                or self.pixel_weight < 0):
            raise ValueError("pixel_weight must be finite and nonnegative")
        if self.pixel_weight and self.name != "latent_sigreg":
            raise ValueError("the pixel prediction term requires latent_sigreg objective")
        if (type(self.reconstruction_weight) not in (int, float) or not math.isfinite(self.reconstruction_weight)
                or self.reconstruction_weight < 0):
            raise ValueError("reconstruction_weight must be finite and nonnegative")
        if self.reconstruction_weight and self.name != "latent_sigreg":
            raise ValueError("the reconstruction term requires latent_sigreg objective")
        if self.reconstruction_weighting not in {"uniform", "foreground", "cue_region"}:
            raise ValueError("reconstruction_weighting must be uniform/foreground/cue_region")
        if self.pixel_weighting not in {"uniform", "cue_region"}:
            raise ValueError("pixel_weighting must be uniform/cue_region")
        region = tuple(self.cue_region) if self.cue_region is not None else ()
        if region and (len(region) != 4 or any(type(v) is not int or v < 0 for v in region) or region[0] >= region[1] or region[2] >= region[3]):
            raise ValueError("cue_region must be four nonnegative integers [y0, y1, x0, x1] with y0 < y1 and x0 < x1")
        object.__setattr__(self, "cue_region", region)
        if type(self.cue_region_weight) not in (int, float) or not math.isfinite(self.cue_region_weight) or self.cue_region_weight <= 0:
            raise ValueError("cue_region_weight must be finite and positive")
        if (self.reconstruction_weighting == "cue_region" or self.pixel_weighting == "cue_region") and not region:
            raise ValueError("cue_region weighting requires cue_region")
        if (type(self.embedding_proprio_weight) not in (int, float) or not math.isfinite(self.embedding_proprio_weight)
                or self.embedding_proprio_weight < 0):
            raise ValueError("embedding_proprio_weight must be finite and nonnegative")
        if self.embedding_proprio_weight and self.name != "latent_sigreg":
            raise ValueError("the embedding proprioception target requires latent_sigreg objective")
        for name in ("block_weight", "embedding_block_weight"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            if value and self.name != "latent_sigreg":
                raise ValueError("the block centroid targets require latent_sigreg objective")
        if (type(self.action_contrast_weight) not in (int, float) or not math.isfinite(self.action_contrast_weight)
                or self.action_contrast_weight < 0):
            raise ValueError("action_contrast_weight must be finite and nonnegative")
        if (type(self.action_contrast_delta) not in (int, float) or not math.isfinite(self.action_contrast_delta)
                or self.action_contrast_delta < 0):
            raise ValueError("action_contrast_delta must be finite and nonnegative")
        if type(self.action_contrast_normalize) is not bool:
            raise ValueError("action_contrast_normalize must be a boolean")
        if self.latent_partition_weighting not in ("none", "equal", "equal_without_block"):
            raise ValueError("latent_partition_weighting must be none, equal or equal_without_block")
        if type(self.partition_sigreg_weight) not in (int, float) or not math.isfinite(self.partition_sigreg_weight) or self.partition_sigreg_weight < 0:
            raise ValueError("partition_sigreg_weight must be finite and nonnegative")
        if self.partition_sigreg_weight and self.name != "latent_sigreg":
            raise ValueError("the within-partition regularizer requires latent_sigreg objective")
        if type(self.predicted_block_weight) not in (int, float) or not math.isfinite(self.predicted_block_weight) or self.predicted_block_weight < 0:
            raise ValueError("predicted_block_weight must be finite and nonnegative")
        if self.predicted_block_weight and self.name != "latent_sigreg":
            raise ValueError("the predicted block target requires latent_sigreg objective")
        if self.predicted_block_weighting not in ("uniform", "displacement"):
            raise ValueError("predicted_block_weighting must be uniform or displacement")
        if self.action_contrast_weight and self.name != "latent_sigreg":
            raise ValueError("the action contrast requires latent_sigreg objective")
        if self.action_contrast_weight and not self.action_conditioning:
            raise ValueError("the action contrast requires action conditioning")


def _loss_masks(batch):
    """Validate physical validity separately from selected objective targets."""
    actions = batch["actions"]
    if actions.ndim != 3 or min(actions.shape[:2]) < 1:
        raise ValueError("actions must have positive [B,T,A] geometry")
    shape = actions.shape[:2]

    def read(name, default):
        value = batch.get(name, default)
        if not torch.is_tensor(value) or value.dtype != torch.bool or value.shape != default.shape:
            raise ValueError(f"{name} must be a boolean tensor with shape {tuple(default.shape)}")
        if value.device != actions.device:
            raise ValueError(f"{name} must be on the action device")
        return value

    valid = read("transition_mask", torch.ones(shape, dtype=torch.bool, device=actions.device))
    if not valid[:, 0].all() or (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("transition_mask must be a nonempty left-aligned prefix per episode")
    expected_obs = torch.cat((torch.ones_like(valid[:, :1]), valid), dim=1)
    observations = read("observation_mask", expected_obs)
    if not torch.equal(observations, expected_obs):
        raise ValueError("observation_mask must contain exactly T+1 valid observations")
    policy = read("policy_loss_mask", valid)
    prediction = read("prediction_loss_mask", valid)
    if (policy & ~valid).any() or (prediction & ~valid).any():
        raise ValueError("objective loss masks may not include padded transitions")
    return valid, observations, policy, prediction


def foreground_weights(target, mask):
    """Per-pixel weights from each frame's deviation from the batch mean frame.

    The mean frame is taken over the valid observations; the channel-mean absolute
    deviation is normalized to a mean of one over the valid pixels, so the loss keeps
    its scale while the background and any static texture carry almost no weight.
    """
    frames = target[mask].float()
    mean_frame = frames.mean(dim=0, keepdim=True)
    deviation = (frames - mean_frame).abs().mean(dim=1, keepdim=True)
    weights = deviation / deviation.mean().clamp_min(1e-8)
    return weights.detach()


def cue_region_weights(target, region, weight):
    """Per-pixel weight map [1, 1, H, W] that gives the cue rectangle ``region`` = (y0, y1, x0, x1) the weight
    ``weight`` and every other pixel one, normalized to a mean of one over the frame so the loss keeps its scale.

    With the P001 panel (64 x 64 of 288 x 224) a weight of 16 raises the panel's share of the loss from about 6
    percent to about half; the map is a constant of the frame geometry, not of the batch."""
    height, width = target.shape[-2], target.shape[-1]
    y0, y1, x0, x1 = region
    if y1 > height or x1 > width:
        raise ValueError("cue_region lies outside the frame")
    weights = torch.ones(1, 1, height, width, dtype=torch.float32, device=target.device)
    weights[:, :, y0:y1, x0:x1] = float(weight)
    return (weights / weights.mean()).detach()


# Object colours of the pinned PushT renderer (stable-worldmodel 0.0.6 and the LeRobot
# corpus frames): the T block is LightSlateGray, the agent RoyalBlue. A soft colour mask
# centroid is a train-only, observation-derived label: it reads the frame the model also
# sees, never the simulator state. The block's colour centroid sits a fixed offset from its
# body origin, so it is a self-consistent image coordinate, not the physical pose.
# The renderer fills the polygon with the 1.2x lightened colour and outlines it in the
# nominal colour; the palette names both, as the registered hard block label does, so the
# soft centroid reproduces that label (0.95 canvas units rms over the training frames).
BLOCK_COLOR = (119, 136, 153)
BLOCK_PALETTE = ((119, 136, 153), (142.8, 163.2, 183.6))
AGENT_COLOR = (65, 105, 225)


def _palette(color):
    """Accept one RGB triple or a sequence of triples; return a [K, 3] list."""
    colors = list(color)
    if len(colors) == 3 and all(isinstance(value, (int, float)) for value in colors):
        return [colors]
    if not colors or any(not isinstance(entry, (tuple, list)) or len(entry) != 3
                         or not all(isinstance(value, (int, float)) for value in entry) for entry in colors):
        raise ValueError("color must be an RGB triple or a sequence of RGB triples")
    return [list(entry) for entry in colors]


def image_centroid_targets(rgb, color=BLOCK_PALETTE, *, sigma=0.08, min_mass=3.0, canvas=512.0, scale=256.0):
    """Soft colour-mask centroid of every frame in canvas coordinates mapped to model units.

    ``rgb`` is [B, T, 3, H, W] in [0, 1] (uint8 frames are converted). ``color`` is one
    RGB triple or a palette of triples; the mask is exp(-min_k ||pixel - colour_k||^2
    / (2 sigma^2)) on [0, 1] RGB (the nearest palette entry, as the registered hard
    label rule uses), and the centroid uses pixel centres, ``(index + 0.5) * canvas /
    side``, so a single colour matches the locator of the registered render-and-locate
    diagnostic. Frames whose mask mass is below ``min_mass`` are marked invalid (the
    object is absent or occluded). The result is ``centroid / scale - 1`` (the
    proprioception convention: canvas / 256 - 1), detached. Returns (targets [B, T, 2],
    valid [B, T]).
    """
    if rgb.ndim != 5 or rgb.shape[2] != 3:
        raise ValueError("rgb must be [B, T, 3, H, W]")
    x = rgb.detach()
    # The label is a fixed function of the frame: fp32 whatever precision context surrounds it.
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()
        b, t, _, h, w = x.shape
        distance = None
        for entry in _palette(color):
            reference = torch.tensor(entry, dtype=x.dtype, device=x.device).view(1, 1, 3, 1, 1) / 255.0
            squared = ((x - reference) ** 2).sum(dim=2)  # [B, T, H, W]
            distance = squared if distance is None else torch.minimum(distance, squared)
        weight = torch.exp(-distance / (2.0 * float(sigma) ** 2))  # [B, T, H, W]
        mass = weight.sum(dim=(-2, -1))
        ys = torch.arange(h, dtype=x.dtype, device=x.device).view(1, 1, h, 1)
        xs = torch.arange(w, dtype=x.dtype, device=x.device).view(1, 1, 1, w)
        denominator = mass.clamp_min(1e-12)
        cx = (weight * xs).sum(dim=(-2, -1)) / denominator
        cy = (weight * ys).sum(dim=(-2, -1)) / denominator
        centroid = torch.stack([(cx + 0.5) * canvas / w, (cy + 0.5) * canvas / h], dim=-1)
        return (centroid / scale - 1.0).detach(), (mass >= float(min_mass)).detach()


# Counterfactual-action contrast. The corpus records one executed action sequence per state; the
# planner ranks candidate sequences by the latent distance to a goal. The contrast asks the model's
# imagined latent under the executed sequence to be closer to the realized future embedding than
# under three rotated copies of the same command offsets (90, 180 and 270 degrees about the agent
# position of the factual frame at each tick; the counterfactual agent path is not simulated), in
# the planner's own mean-squared latent distance, with the current prediction error as the
# temperature. The executed prediction enters every distance through a stop-gradient and each
# negative is written as that fixed prediction plus the model's response to the rotated commands,
# so the gradient reaches only the counterfactual responses (transition, predictor and belief path
# through them) and never a component shared by every imagined latent; a plain squared distance
# would let the term move the shared prediction instead (the distance is quadratic in the latent).
# The four rollouts of the term (executed and rotated) are recomputed in fp32 outside any autocast
# so that the cancellation of shared components is exact under bf16 training. The target is
# detached, so the term gives the projector exactly zero gradient. Actions and proprioception must
# share the corpus's [-1, 1] absolute-target frame.
#
# Sphere projection (``action_contrast_normalize``). With the executed prediction held fixed, the
# term's gradient sees the imagined latents only through the counterfactual responses, and scaling
# every imagined latent up reads as descent whenever the negatives sit at least as far from the
# target as the positive; nothing in the objective bounds the rollouts under unexecuted commands,
# so at a large enough weight the responses and the executed prediction's residual grow without
# limit (the weight-25 pilot). With the option on, every point inside the distances (the fixed
# executed prediction, the fixed prediction plus each raw counterfactual response, and the target)
# is projected onto the sphere of radius sqrt(D) before the distance is taken. What that
# guarantees: every distance and the temperature lie in [0, 4] and the term below 4 log(1 + 3e);
# the value of the term is invariant to the scale of the latent output; the projected negatives
# saturate on the sphere. What it does not: the raw responses themselves are not bounded, and
# because the executed prediction is held fixed the gradient the optimizer applies along the output
# scale is the response-scale derivative, finite and the same at every gain (descent whenever the
# negatives lie farther from the target than the positive), so the prediction loss alone sets the
# equilibrium gain. The projected distance is the angular part of the raw residual:
# d_raw = (|f| - |y|)^2 / D + (|f| |y| / D) d_proj, so the two forms agree only for latents already
# on the sphere; at the parents' operating point (prediction norm about 10.8, target norm about
# 11.4, both below sqrt(192) = 13.9) the projection scales the points up, so the projected
# temperature and the term's gradient on the responses are about three times the raw form's (the
# registered anchors of the sphere-projected pilot). The response is still
# the raw difference of the two rollouts, so a component shared by every imagined latent cancels in
# it exactly and receives no gradient, as without the projection.
ACTION_CONTRAST_ROTATIONS = (90, 180, 270)
ACTION_CONTRAST_SPHERE_EPSILON = 1e-6


def sphere_projection(x):
    """Project latents [..., D] onto the sphere of radius sqrt(D), the scale of a standardized latent.

    Latents of norm below the epsilon are scaled by sqrt(D) / epsilon instead and stay inside the sphere
    (the projection is scale-free only above that norm; the parents' latent norms are of order 10).
    """
    radius = math.sqrt(x.shape[-1])
    return x * (radius / x.norm(dim=-1, keepdim=True).clamp_min(ACTION_CONTRAST_SPHERE_EPSILON))


def rotate_offsets(u, degrees):
    """Rotate planar command offsets [..., 2] by 90, 180 or 270 degrees."""
    if degrees == 90:
        return torch.stack((-u[..., 1], u[..., 0]), dim=-1)
    if degrees == 180:
        return -u
    if degrees == 270:
        return torch.stack((u[..., 1], -u[..., 0]), dim=-1)
    raise ValueError("rotation must be 90, 180 or 270 degrees")


def counterfactual_actions(actions, proprio, degrees):
    """Absolute-target actions [B, T, 2] with their offsets from the agent rotated about the agent, clipped to [-1, 1]."""
    if actions.shape[-1] != 2 or proprio.shape[-1] != 2:
        raise ValueError("the action contrast needs planar absolute-target actions and agent positions")
    agent = proprio[:, :-1]
    return (agent + rotate_offsets(actions - agent, degrees)).clamp(-1.0, 1.0)


def contrast_nats(d_positive, d_negative, tau):
    """log(1 + sum_k exp(-(d_k - d_+) / tau)) per anchor, computed stably; d_positive [N], d_negative [K, N]."""
    logits = -(d_negative - d_positive[None]) / tau
    return torch.logaddexp(torch.zeros_like(d_positive), torch.logsumexp(logits, dim=0))


def action_contrast_term(model, out, proprio, actions, prediction_mask, *, delta, normalize=False):
    """Counterfactual-action contrast on the latent prediction; returns (term, metrics).

    With ``normalize`` every point inside the distances (the fixed executed prediction, that prediction
    plus each raw counterfactual response, and the target) is projected onto the sphere of radius
    sqrt(D): distances in [0, 4], the value scale-free, shared components still cancelling exactly; the
    gradient along the response scale is finite, not zero (see the module comment).
    """
    if actions.abs().max() > 1.0001 or proprio.abs().max() > 1.0001:
        raise ValueError("the action contrast needs actions and proprioception in the shared [-1, 1] absolute-target frame")
    horizon = out.get("horizon", 1)
    project = sphere_projection if normalize else (lambda x: x)
    target = project(out["target_latent"].detach().float())
    offsets = (actions - proprio[:, :-1]).norm(dim=-1)  # [B, T]
    active = prediction_mask & (offsets.unfold(1, horizon, 1).mean(-1) >= float(delta))
    metrics = {"action_contrast_active_fraction": active.float().mean()}
    with torch.autocast(device_type=actions.device.type, enabled=False):
        # fp32 for every rollout of the term, so that the components shared by the executed and the
        # rotated latents cancel exactly in the responses whatever the training precision.
        belief = out["belief"].float()
        positive = model.predict_latent(model.rollout_belief(belief, actions.float(), horizon)).float()
        # The distances use a fixed copy of the executed prediction; the executed prediction's node
        # still receives the negatives' summed gradient through the responses below, which is what
        # cancels every shared component.
        fixed = positive.detach()
        d_positive = (project(fixed) - target).square().mean(-1)  # [B, T-H+1]
        if not active.any():
            metrics.update(action_contrast_temperature=d_positive.detach().mean(), action_contrast_ratio_min=torch.ones((), device=actions.device))
            for degrees in ACTION_CONTRAST_ROTATIONS:
                metrics[f"action_contrast_ratio_{degrees}"] = torch.ones((), device=actions.device)
            return positive.sum() * 0.0, metrics  # graph-connected zero
        tau = d_positive[active].mean().detach().clamp_min(1e-8)
        negatives = []
        for degrees in ACTION_CONTRAST_ROTATIONS:
            rolled = model.rollout_belief(belief, counterfactual_actions(actions.float(), proprio.float(), degrees), horizon)
            response = model.predict_latent(rolled).float() - positive  # the counterfactual response relative to the executed prediction
            negatives.append((project(fixed + response) - target).square().mean(-1))
        d_negative = torch.stack(negatives)  # [3, B, T-H+1]; values equal the plain fp32 distances, gradients reach the responses only
    term = tau * contrast_nats(d_positive[active], d_negative[:, active], tau).mean()
    denominator = d_positive[active].sum().clamp_min(1e-12)
    ratios = [(d_negative[k][active].sum() / denominator).detach() for k in range(len(ACTION_CONTRAST_ROTATIONS))]
    for degrees, ratio in zip(ACTION_CONTRAST_ROTATIONS, ratios):
        metrics[f"action_contrast_ratio_{degrees}"] = ratio
    metrics["action_contrast_ratio_min"] = torch.stack(ratios).min()
    metrics["action_contrast_temperature"] = tau
    return term, metrics


def _weighted_mse(prediction, target, mask, weights):
    if prediction.shape != target.shape or prediction.shape[:2] != mask.shape:
        raise ValueError("prediction, target and loss mask shapes disagree")
    if not mask.any():
        raise ValueError("an evaluated objective must contain a valid target")
    error = (prediction[mask].float() - target[mask].float()).square()
    return (error * weights).mean()


def partitioned_prediction_loss(model, prediction, target, mask, weighting):
    """The latent prediction loss: the plain masked mean-squared error, or with ``weighting="equal"`` on a
    factored latent the mean over the (agent, block, rest) partitions of the per-partition masked
    mean-squared error, so that each partition weighs the same whatever its width."""
    slices = model.latent_partition_slices() if hasattr(model, "latent_partition_slices") else None
    if weighting == "none" or slices is None:
        if weighting != "none" and slices is None:
            raise ValueError(f"latent_partition_weighting={weighting} requires model.latent_partition")
        return _masked_mse(prediction, target, mask)
    terms = [_masked_mse(prediction[..., s], target[..., s], mask) for s in slices]
    if weighting == "equal_without_block":
        # The equal weighting with the block partition's term removed: the agent and the rest terms keep
        # their 1/3 scale, so every difference from the equal weighting is the missing block term.
        return (terms[0] + terms[2]) / len(slices)
    return torch.stack(terms).mean()


PARTITION_LABELS = ("agent", "block", "rest")


def partition_prediction_errors(model, prediction, target, mask):
    """The per-partition masked mean-squared prediction errors of a factored latent (empty otherwise)."""
    slices = model.latent_partition_slices() if hasattr(model, "latent_partition_slices") else None
    if slices is None:
        return {}
    return {label: _masked_mse(prediction[..., s], target[..., s], mask) for label, s in zip(PARTITION_LABELS, slices)}


def partition_sigreg_term(model, embeddings, knots, projections, directions=None):
    """The within-partition regularizer of a factored latent: the SIGReg statistic (standard-normal
    projections, hence isotropic unit covariance) applied to the agent and the block partition
    separately, averaged over the two reserved partitions. The rest partition keeps only the
    whole-embedding term. ``directions`` (optional, [D, P]) supplies fixed projection directions whose
    rows are sliced per partition; otherwise the device RNG draws them as in the whole-embedding term."""
    slices = model.latent_partition_slices() if hasattr(model, "latent_partition_slices") else None
    if slices is None:
        raise ValueError("partition_sigreg_weight requires model.latent_partition")
    terms = []
    for s in slices[:2]:
        sub = None if directions is None else directions[s.start:s.stop]
        terms.append(sigreg(embeddings[..., s], knots=knots, projections=projections, directions=sub))
    return torch.stack(terms).mean()


def decode_with_frozen_head(head, x):
    """Apply a linear head (masked or plain) with its parameters detached: the caller's loss then trains
    what feeds the head, never the head itself."""
    weight = head.weight.detach()
    if hasattr(head, "mask"):
        weight = weight * head.mask
    return F.linear(x, weight, head.bias.detach())


def displacement_weights(current, future, mask, epsilon=1e-6):
    """Per-position weights proportional to the block's displacement between the current and the future
    centroid (model units), normalized to average 1 over the masked positions, so that the windows in
    which the block moves carry the term and the windows in which it rests carry almost none; the term's
    scale stays that of the uniform term when the displacement is constant."""
    distance = (future - current).norm(dim=-1)
    valid = mask.float()
    mean = (distance * valid).sum() / valid.sum().clamp_min(1.)
    return distance / (mean + epsilon)


def _weighted_masked_mse(prediction, target, mask, weights):
    if not mask.any():
        raise ValueError("no valid positions for the weighted target")
    return ((prediction - target).square().mean(-1) * weights)[mask].mean()


def _masked_mse(prediction, target, mask):
    if prediction.shape != target.shape or prediction.shape[:2] != mask.shape:
        raise ValueError("prediction, target and loss mask shapes disagree")
    if not mask.any():
        raise ValueError("an evaluated objective must contain a valid target")
    # Selection precedes reduction, so masked padding cannot dilute the loss.
    return F.mse_loss(prediction[mask].float(), target[mask].float())


def decision_tick_mask(mask):
    """The first selected policy target of every window: the first freely chosen action after the prefix."""
    if mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("policy loss mask must be a boolean [B,T] tensor")
    first = mask.float().argmax(dim=1)
    decision = torch.zeros_like(mask)
    rows = mask.any(dim=1)
    decision[rows, first[rows]] = True
    return decision


def _retention_window(belief, policy_mask, observations):
    decision = decision_tick_mask(policy_mask)
    steps = torch.arange(belief.shape[1], device=belief.device)[None]
    last = torch.where(decision, steps, torch.zeros_like(steps)).amax(dim=1, keepdim=True)
    window = (steps >= 1) & (steps <= last) & observations[:, :belief.shape[1]] & decision.any(dim=1, keepdim=True)
    if not window.any():
        raise ValueError("the cue-retention window is empty")
    return decision, window


@torch.no_grad()
def panel_feature_target(model, rgb, blank_tick, momentum=0.3):
    """The cue frame's pooled feature minus the blank-panel frame's, per row, standardized with running statistics.

    Both frames are read with the encoder's inference-mode standardization (the running estimates), so this extra
    pass never touches the encoder's running statistics. The difference is dominated by the panel's presence, the
    same for every episode; standardizing it per dimension with running estimates of its mean and variance (updated
    while training with ``momentum``; a batch of a few rows never sets the scale) makes what varies between episodes,
    the panel's content, order one in the target. Returns the standardized, detached target.
    """
    if rgb.shape[1] <= blank_tick:
        raise ValueError("the window is shorter than the blank tick")
    frames = rgb[:, [0, blank_tick]].float()
    vision = model.vision
    was_training = vision.training
    vision.eval()
    try:
        pooled = vision(frames)
    finally:
        vision.train(was_training)
    difference = (pooled[:, 0] - pooled[:, 1]).float()
    if difference.shape[0] < 2:
        raise ValueError("the panel-feature target needs at least two rows")
    if model.cue_head is None or model.cue_head.out_features != difference.shape[-1]:
        raise ValueError("the panel-feature target needs cue_classes equal to the encoder width")
    if model.training:
        n = difference.shape[0]
        model.cue_target_mean.mul_(1 - momentum).add_(momentum * difference.mean(0))
        model.cue_target_var.mul_(1 - momentum).add_(momentum * difference.var(0, unbiased=False) * n / max(n - 1, 1))
        model.cue_target_batches.add_(1)
    return (difference - model.cue_target_mean) / (model.cue_target_var + 1e-12).sqrt()


@torch.no_grad()
def cue_frame_feature(model, rgb, tick=0):
    """The encoder's pooled feature of one frame per row, read in inference mode (no running statistics touched), detached."""
    vision = model.vision
    was_training = vision.training
    vision.eval()
    try:
        pooled = vision(rgb[:, [tick]].float())[:, 0]
    finally:
        vision.train(was_training)
    return pooled.float()


def pair_contrast_terms(model, belief, batch, policy_mask, observations):
    """The pair-contrast retention term: rows 2k and 2k + 1 are the two sides of one pair (same scene, same panel
    presence, different cue). The target is the difference of their cue-frame encoder features; the prediction is
    the difference of the linear cue readout of their beliefs over the window; the error is relative to the target's
    mean squared norm over the batch (a scalar normalizer, chance 1 for a zero readout)."""
    if getattr(model, "cue_head", None) is None:
        raise ValueError("cue_retention_weight > 0 requires model.cue_readout")
    B = belief.shape[0]
    if B < 2 or B % 2 or "pair_id" not in batch or "cue_index" not in batch:
        raise ValueError("the pair-contrast target needs an even batch of paired rows with pair ids and cue indices (train.paired_batches with data.pair_episodes)")
    pair_ids = list(batch["pair_id"]); cue = batch["cue_index"]
    for k in range(B // 2):
        if pair_ids[2 * k] != pair_ids[2 * k + 1] or int(cue[2 * k]) != 0 or int(cue[2 * k + 1]) != 1:
            raise ValueError("paired rows must be adjacent (cue index 0 then 1) with one pair id")
    code = cue_frame_feature(model, batch["rgb"])
    if model.cue_head.out_features != code.shape[-1]:
        raise ValueError("the pair-contrast target needs cue_classes equal to the encoder width")
    target = code[1::2] - code[0::2]                                   # [P, W]
    decision, window = _retention_window(belief, policy_mask, observations)
    pair_window = window[0::2] & window[1::2]                         # [P, T]
    pair_decision = decision[0::2] & decision[1::2]
    if not pair_window.any() or not pair_decision.any():
        raise ValueError("the pair-contrast window is empty")
    diff = model.cue_head(belief[1::2].float()) - model.cue_head(belief[0::2].float())   # [P, T, W]
    rows = torch.arange(B // 2, device=belief.device)[:, None].expand(-1, belief.shape[1])
    scale = target.pow(2).mean().clamp_min(1e-12)
    term = ((diff[pair_window] - target[rows[pair_window]]).pow(2).mean()) / scale
    score = 1 - term.detach()
    decision_term = ((diff[pair_decision] - target[rows[pair_decision]]).pow(2).mean()) / scale
    return term, score, 1 - decision_term.detach(), int(pair_window.sum()) * 2


def cue_retention_terms(model, belief, batch, policy_mask, observations, *, target="label", blank_tick=2, target_momentum=0.3):
    """The cue-retention term of the belief's linear cue readout over the ticks after the first cue frame up to the decision.

    The window of every row runs from observation 1 to the row's first policy target (the first free decision). With
    ``target="label"`` the readout classifies the row's cue index (cross-entropy; accuracy reported, chance 0.5);
    with ``target="panel_feature"`` it regresses the panel content of the row's first cue frame (mean squared error;
    the explained fraction of the target's variance over rows reported, chance 0). The readout is a head the actor never reads, so the
    term can only make the belief carry the cue across the gap. Returns the term, the window score, the score at the
    decision tick and the number of supervised ticks.
    """
    if getattr(model, "cue_head", None) is None:
        raise ValueError("cue_retention_weight > 0 requires model.cue_readout")
    if target == "pair_contrast":
        return pair_contrast_terms(model, belief, batch, policy_mask, observations)
    decision, window = _retention_window(belief, policy_mask, observations)
    if target == "label":
        if "cue_index" not in batch:
            raise ValueError("cue_retention_weight > 0 with the label target requires cue labels in the batch (data.cue_labels_manifest)")
        cue = batch["cue_index"]
        if cue.dtype != torch.int64 or cue.shape != (belief.shape[0],):
            raise ValueError("cue_index must be an int64 tensor with one label per row")
        logits = model.cue_head(belief[window].float())
        targets = cue[:, None].expand(-1, belief.shape[1])[window]
        term = F.cross_entropy(logits, targets)
        score = (logits.argmax(dim=-1) == targets).float().mean()
        decision_logits = model.cue_head(belief[decision].float())
        decision_score = (decision_logits.argmax(dim=-1) == cue[decision.any(dim=1)]).float().mean()
        return term, score, decision_score, int(window.sum())
    code = panel_feature_target(model, batch["rgb"], blank_tick, momentum=target_momentum)
    if model.cue_head.out_features != code.shape[-1]:
        raise ValueError("the panel-feature target needs cue_classes equal to the encoder width")
    rows = torch.arange(belief.shape[0], device=belief.device)[:, None].expand(-1, belief.shape[1])
    prediction = model.cue_head(belief[window].float())
    term = F.mse_loss(prediction, code[rows[window]])
    # the target is standardized by running statistics: the explained fraction is one minus the error (chance 0)
    score = 1 - term.detach()
    decision_prediction = model.cue_head(belief[decision].float())
    decision_score = 1 - F.mse_loss(decision_prediction, code[rows[decision]]).detach()
    return term, score, decision_score, int(window.sum())


def policy_loss(model, out, batch, mask, decision_tick_weight=1.0):
    """The trained behavior-cloning term, the decoded-action mean-squared error and the decision-tick error.

    Deterministic head: the term is the masked MSE of the executed action. Discretized head: the term is the
    per-dimension cross-entropy over the bins (selection before reduction, as the MSE); the MSE is that of the
    decoded expectation, reported for comparability across adapters. A decision-tick weight above one multiplies
    the first selected target of every window (the first free decision) in a weighted mean over the selected
    ticks, so that tick's share of the term rises from one in the window's target count toward parity; the two
    reported errors stay unweighted, and the decision error is the decoded MSE on the decision ticks alone.
    """
    if type(decision_tick_weight) not in (int, float) or not math.isfinite(decision_tick_weight) or decision_tick_weight <= 0:
        raise ValueError("decision_tick_weight must be finite and positive")
    logits = out.get("policy_logits")
    policy, actions = out["policy"], batch["actions"]
    if policy.shape != actions.shape or policy.shape[:2] != mask.shape:
        raise ValueError("prediction, target and loss mask shapes disagree")
    if not mask.any():
        raise ValueError("an evaluated objective must contain a valid target")
    mse = _masked_mse(policy, actions, mask)
    decision = decision_tick_mask(mask)
    per_tick_mse = (policy.float() - actions.float()).pow(2).mean(dim=-1)
    decision_error = per_tick_mse[decision].mean()
    weights = torch.where(decision, torch.full_like(per_tick_mse, float(decision_tick_weight)), torch.ones_like(per_tick_mse))[mask]
    if logits is None:
        term = mse if decision_tick_weight == 1 else (per_tick_mse[mask] * weights).sum() / weights.sum()
        return term, mse, decision_error
    if logits.ndim == 5:
        # Chunked head (A6): the logits at tick t cover the actions at t .. t + chunk - 1; a target exists where that tick
        # lies in the window and is selected; the first element carries the decision-tick weight, the rest weight one.
        chunk = logits.shape[2]
        if logits.shape[:2] != mask.shape or logits.shape[3] != actions.shape[-1]:
            raise ValueError("policy logits, actions and loss mask shapes disagree")
        bins_targets = model.policy.targets(actions)
        terms, chunk_weights = [], []
        for offset in range(min(chunk, mask.shape[1])):  # offsets beyond the window have no target
            valid = torch.zeros_like(mask)
            valid[:, :mask.shape[1] - offset] = mask[:, offset:]
            if not valid.any():
                continue
            shifted = torch.zeros_like(bins_targets)
            shifted[:, :mask.shape[1] - offset] = bins_targets[:, offset:]
            picked = logits[:, :, offset][valid].float(); target = shifted[valid]
            ce = F.cross_entropy(picked.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none").reshape(target.shape).mean(dim=-1)
            w = torch.where(decision, torch.full_like(per_tick_mse, float(decision_tick_weight)), torch.ones_like(per_tick_mse))[valid] if offset == 0 else torch.ones_like(ce)
            terms.append(ce); chunk_weights.append(w)
        ce_all, w_all = torch.cat(terms), torch.cat(chunk_weights)
        term = ce_all.mean() if decision_tick_weight == 1 else (ce_all * w_all).sum() / w_all.sum()
        return term, mse, decision_error
    if logits.shape[:2] != mask.shape or logits.shape[2] != actions.shape[-1]:
        raise ValueError("policy logits, actions and loss mask shapes disagree")
    targets = model.policy.targets(actions)[mask]
    per_tick_ce = F.cross_entropy(logits[mask].float().reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").reshape(targets.shape).mean(dim=-1)
    term = per_tick_ce.mean() if decision_tick_weight == 1 else (per_tick_ce * weights).sum() / weights.sum()
    return term, mse, decision_error


def latent_loss_terms(model, batch, prediction_weight, policy_weight, objective, *, return_output=False):
    valid, observations, policy_mask, prediction_mask = _loss_masks(batch)
    out = model.forward_latent(batch["rgb"], batch["proprio"], batch["actions"],
                               action_conditioning=objective.action_conditioning,
                               observation_mask=observations)
    bc, bc_mse, bc_decision = policy_loss(model, out, batch, policy_mask, objective.decision_tick_weight)
    horizon = out.get("horizon", 1)
    if horizon > 1:
        # A prediction from position t needs every transition t..t+H-1 selected.
        prediction_mask = prediction_mask.unfold(1, horizon, 1).all(dim=-1)
    prediction = partitioned_prediction_loss(model, out["next_latent"], out["target_latent"], prediction_mask, objective.latent_partition_weighting)
    # Preserve the across-episode statistic at each time. Right padding and
    # singleton tail times do not become samples, nor are times pooled into B.
    common_embeddings = out["embeddings"][:, observations.all(dim=0)]
    regularizer = sigreg(common_embeddings, knots=objective.sigreg_knots,
                        projections=objective.sigreg_projections)
    predictive = prediction if objective.sigreg_weight == 0 else prediction + objective.sigreg_weight * regularizer
    partition_regularizer = None
    if objective.partition_sigreg_weight:
        partition_regularizer = partition_sigreg_term(model, common_embeddings, objective.sigreg_knots, objective.sigreg_projections)
        predictive = predictive + objective.partition_sigreg_weight * partition_regularizer
    variance = None
    if objective.variance_weight:
        variance = variance_floor(common_embeddings, target_std=objective.variance_target_std,
                                  epsilon=objective.variance_epsilon)
        predictive = predictive + objective.variance_weight * variance
    proprio = None
    if objective.proprio_weight:
        # The rolled belief must also predict the observed proprioception at t+H:
        # an explicit, high-resolution target for the quantity the actions control.
        proprio = _masked_mse(out["next_proprio"], batch["proprio"][:, horizon:], prediction_mask)
        predictive = predictive + objective.proprio_weight * proprio
    pixel = None
    if objective.pixel_weight:
        # The rolled belief must also predict the observed frame at t+H through the
        # model's pixel head: an external visual target that contains every object,
        # not only the quantity the proprioception target names.
        rolled = out["rolled"]
        if model.pixel_head is None:
            raise ValueError("objective.pixel_weight needs a pixel head (model.pixel_head is 'none')")
        pixels = model.pixel_head(rolled).sigmoid().reshape(*rolled.shape[:2], *model.config.image_shape)
        if objective.pixel_weighting == "cue_region":
            # The cue panel's pixels carry a registered share of the next-frame error (P002 U2).
            pixel = _weighted_mse(pixels, batch["rgb"][:, horizon:], prediction_mask, cue_region_weights(batch["rgb"], objective.cue_region, objective.cue_region_weight))
        else:
            pixel = _masked_mse(pixels, batch["rgb"][:, horizon:], prediction_mask)
        predictive = predictive + objective.pixel_weight * pixel
    reconstruction = None
    if objective.reconstruction_weight:
        # The encoder's pooled visual feature must also render the frame it came from
        # through the pixel head: a visual target that reaches the encoder without
        # passing through the belief path, which can learn to ignore what it lacks.
        pooled = out["pooled"]
        if model.pixel_head is None:
            raise ValueError("objective.reconstruction_weight needs a pixel head (model.pixel_head is 'none')")
        rendered = model.pixel_head(pooled).sigmoid().reshape(*pooled.shape[:2], *model.config.image_shape)
        if objective.reconstruction_weighting == "foreground":
            # Objects, not the background or its static texture, carry the loss.
            reconstruction = _weighted_mse(rendered, batch["rgb"], observations, foreground_weights(batch["rgb"], observations))
        elif objective.reconstruction_weighting == "cue_region":
            # The cue panel's pixels carry a registered share of the reconstruction error (P002 U2).
            reconstruction = _weighted_mse(rendered, batch["rgb"], observations, cue_region_weights(batch["rgb"], objective.cue_region, objective.cue_region_weight))
        else:
            reconstruction = _masked_mse(rendered, batch["rgb"], observations)
        predictive = predictive + objective.reconstruction_weight * reconstruction
    embedding_proprio = None
    if objective.embedding_proprio_weight:
        # The projected embedding, which defines the latent target, must itself read
        # out the observed proprioception of its own frame through a linear head: the
        # agent position enters the latent target by construction rather than by what
        # the visual code happens to keep.
        if "embedding_proprio" not in out:
            raise ValueError("the embedding proprioception target requires model.embedding_proprio_head")
        embedding_proprio = _masked_mse(out["embedding_proprio"], batch["proprio"], observations)
        predictive = predictive + objective.embedding_proprio_weight * embedding_proprio
    block = embedding_block = predicted_block = block_valid = None
    if objective.block_weight or objective.embedding_block_weight or objective.predicted_block_weight:
        # The block's image centroid, read from the frame the model sees, is an explicit
        # target for the rolled belief (the block H ticks ahead under the candidate actions)
        # and for the projected embedding (the block of its own frame): the manipulated
        # object enters the belief path and the latent target by construction, as the agent
        # position does, whatever share of the latent variance it would otherwise hold.
        if "next_block" not in out:
            raise ValueError("the block centroid targets require model.block_head")
        targets, present = image_centroid_targets(batch["rgb"])
        block_valid = present[observations].float().mean()
        if objective.block_weight:
            n = out["next_block"].shape[1]
            block = _masked_mse(out["next_block"], targets[:, horizon:horizon + n],
                                prediction_mask & present[:, horizon:horizon + n])
            predictive = predictive + objective.block_weight * block
        if objective.embedding_block_weight:
            embedding_block = _masked_mse(out["embedding_block"], targets, observations & present)
            predictive = predictive + objective.embedding_block_weight * embedding_block
        if objective.predicted_block_weight:
            # The predicted latent, decoded by the embedding block head with its weights detached, must
            # read the block centroid H ticks ahead: the latent predictor (and the transition and encoder
            # behind it) is asked to put the future block where the embedding target keeps the present one,
            # the analogue on the block partition of the position target that made the agent path
            # action-conditioned; the head stays defined by the embedding term alone.
            n = out["next_latent"].shape[1]
            decoded = decode_with_frozen_head(model.embedding_block_head, out["next_latent"])
            if objective.predicted_block_weighting == "displacement":
                # Weighted by the block's displacement over the horizon (both centroids valid), so that the
                # windows in which the block moves, the only ones in which the target depends on the actions,
                # carry the term; a uniform target is mostly satisfied by the resting block.
                moving_mask = prediction_mask & present[:, horizon:horizon + n] & present[:, :n]
                weights = displacement_weights(targets[:, :n], targets[:, horizon:horizon + n], moving_mask)
                predicted_block = _weighted_masked_mse(decoded, targets[:, horizon:horizon + n], moving_mask, weights)
            else:
                predicted_block = _masked_mse(decoded, targets[:, horizon:horizon + n], prediction_mask & present[:, horizon:horizon + n])
            predictive = predictive + objective.predicted_block_weight * predicted_block
    action_contrast = contrast_metrics = None
    if objective.action_contrast_weight:
        # The executed sequence's imagined latent must be closer to the realized future embedding
        # than the imagined latents of the rotated command sequences, in the planner's metric.
        action_contrast, contrast_metrics = action_contrast_term(model, out, batch["proprio"], batch["actions"], prediction_mask,
                                                                 delta=objective.action_contrast_delta, normalize=objective.action_contrast_normalize)
        predictive = predictive + objective.action_contrast_weight * action_contrast
    total = prediction_weight * predictive
    if policy_weight:
        total = total + policy_weight * bc
    metrics = {"total": total, "bc": bc, "bc_mse": bc_mse, "bc_decision": bc_decision, "latent_prediction": prediction,
               "sigreg": regularizer, **representation_diagnostics(common_embeddings),
               "belief_std": out["belief"][valid].float().std(dim=0, unbiased=False).mean()}
    for label, error in partition_prediction_errors(model, out["next_latent"], out["target_latent"], prediction_mask).items():
        metrics[f"latent_prediction_{label}"] = error.detach()
    if partition_regularizer is not None:
        metrics["partition_sigreg"] = partition_regularizer.detach()
    if variance is not None:
        metrics["variance_floor"] = variance
    if proprio is not None:
        metrics["proprio_prediction"] = proprio
    if pixel is not None:
        metrics["pixel_prediction"] = pixel
    if reconstruction is not None:
        metrics["reconstruction"] = reconstruction
    if embedding_proprio is not None:
        metrics["embedding_proprio_prediction"] = embedding_proprio
    if block is not None:
        metrics["block_prediction"] = block
    if embedding_block is not None:
        metrics["embedding_block_prediction"] = embedding_block
    if predicted_block is not None:
        metrics["predicted_block_prediction"] = predicted_block
    if block_valid is not None:
        metrics["block_valid_fraction"] = block_valid
    if action_contrast is not None:
        metrics["action_contrast"] = action_contrast
        metrics.update(contrast_metrics)
    return (total, metrics, out) if return_output else (total, metrics)


def loss_terms(model, batch, prediction_weight=1.0, policy_weight=1.0, objective=None):
    """Dispatch explicit pixel debug, BC, or action-conditioned latent objective."""
    objective = ObjectiveConfig(**objective) if isinstance(objective, dict) else objective or ObjectiveConfig()
    if not isinstance(objective, ObjectiveConfig):
        raise TypeError("objective must be ObjectiveConfig or a configuration dict")
    weights = (prediction_weight, policy_weight)
    if any(not math.isfinite(w) or w < 0 for w in weights) or not any(w > 0 for w in weights):
        raise ValueError("objective weights must be finite, nonnegative and not both zero")
    if prediction_weight and objective.name == "latent_sigreg":
        return latent_loss_terms(model, batch, prediction_weight, policy_weight, objective)
    valid, observations, policy_mask, prediction_mask = _loss_masks(batch)
    if prediction_weight == 0:
        out = model.forward_policy(batch["rgb"], batch["proprio"], batch["actions"], observation_mask=observations)
        bc, bc_mse, bc_decision = policy_loss(model, out, batch, policy_mask, objective.decision_tick_weight)
        total = policy_weight * bc
        extra = {}
        if objective.cue_retention_weight > 0:
            cue_term, cue_accuracy, cue_decision, cue_ticks = cue_retention_terms(model, out["belief"], batch, policy_mask, observations, target=objective.cue_retention_target, blank_tick=objective.cue_blank_tick, target_momentum=objective.cue_target_momentum)
            total = total + objective.cue_retention_weight * cue_term
            extra = {"cue_retention": cue_term, "cue_accuracy": cue_accuracy, "cue_accuracy_decision": cue_decision}
            batch["cue_retention_ticks"] = cue_ticks
        return total, {"total": total, "bc": bc, "bc_mse": bc_mse, "bc_decision": bc_decision, **extra,
                       "belief_std": out["belief"][valid].float().std(dim=0, unbiased=False).mean()}
    out = model(batch["rgb"], batch["proprio"], batch["actions"])
    bc, bc_mse, bc_decision = policy_loss(model, {**out, "policy_logits": model.policy(out["belief"]) if model.config.policy_head == "discretized" else None}, batch, policy_mask, objective.decision_tick_weight)
    pixel = _masked_mse(out["next_rgb"], batch["rgb"][:, 1:], prediction_mask)
    prop = _masked_mse(out["next_proprio"], batch["proprio"][:, 1:], prediction_mask)
    # An inactive head must have grad=None, not a zero gradient that still lets
    # AdamW decay its weights. Metrics may be computed without joining the loss.
    if policy_weight == 0:
        total = prediction_weight * (pixel + prop)
    else:
        total = policy_weight * bc + prediction_weight * (pixel + prop)
    return total, {"total": total, "bc": bc, "bc_mse": bc_mse, "bc_decision": bc_decision, "next_rgb": pixel, "next_proprio": prop,
                   "belief_std": out["belief"][valid].float().std(dim=0, unbiased=False).mean()}
