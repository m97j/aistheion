"""Information-content diagnostics for existing latent predictive snapshots.

No training, no test payloads and no network access. Every quantity is measured
in the evaluated checkpoint's own embedding coordinates on the fixed developer
selection used by scripts/qualify_predictive_learning.py. It reports:

1. stage statistics from visual tokens through pooling, projection, fusion,
   belief and prediction, including a hypothetical spatial-mean pool;
2. learned-query pool attention entropy against the uniform reference;
3. input-source interventions (RGB, proprioception, previous action, current
   candidate action) with the factual target held fixed;
4. open-loop multi-horizon latent rollout error against persistence;
5. per-term and per-component gradient norms on a fixed batch subset.

Interventions are input-sensitivity probes, not physical counterfactuals or
separately trained controls. Gradient norms describe the objective's local
geometry at the snapshot, not training dynamics. Raw errors are not calibrated
across checkpoints because each checkpoint owns its coordinate scale. No
scientific gate passes automatically from this report.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

import qualify_predictive_learning as qualify
from aistheion.data import file_sha256
from aistheion.models import AistheionModel, unique_parameters
from aistheion.models.objectives import (ACTION_CONTRAST_ROTATIONS, PARTITION_LABELS, action_contrast_term, counterfactual_actions,
                                                decode_with_frozen_head, displacement_weights, partition_sigreg_term, partitioned_prediction_loss,
                                                foreground_weights, image_centroid_targets)
from aistheion.models.predictive import sigreg, variance_floor
from aistheion.training.checkpoints import load_weights

GROUPS = ("vision.patch", "vision.spatial_position", "vision.spatial", "vision.spatial_pool", "vision.reserved",
          "fusion", "backbone", "belief_norm", "transition", "latent_projector", "latent_predictor",
          "proprio_head", "pixel_head", "embedding_proprio_head", "block_head", "embedding_block_head", "block_partition_head")
HORIZONS = (1, 2, 4)
MOVING_CANVAS_UNITS = 5.0  # a window is "moving" when the block centroid moves at least this far over the horizon
INTERVENTIONS = ("candidate_zero", "candidate_shuffle", "previous_action_zero",
                 "previous_action_roll_batch", "proprio_zero", "proprio_roll_batch",
                 "rgb_roll_batch", "rgb_static_first_frame",
                 "candidate_rotate_90", "candidate_rotate_180", "candidate_rotate_270")


def parameter_groups(model):
    """Assign every trainable parameter to exactly one named component group."""
    groups = {name: [] for name in GROUPS}
    groups["other"] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        for prefix in GROUPS:
            if name == prefix or name.startswith(prefix + "."):
                groups[prefix].append((name, parameter))
                break
        else:
            groups["other"].append((name, parameter))
    return groups


def forward_stages(model, rgb, proprio, actions, *, previous=None, candidate=None):
    """Replay AistheionModel.forward_latent while exposing every stage.

    Optional previous/candidate overrides replace only the named input; the
    remaining computation is unchanged. Target embeddings come from the RGB
    passed here, so callers hold the factual target separately when RGB is
    intervened.
    """
    model._validate_sequence(rgb, proprio, actions)
    if model.config.fusion == "cross_attention":
        raise ValueError("cross-attention fusion is not supported by this diagnostic")
    tokens = model.vision.tokens(rgb)
    pooled = model.vision.pool(tokens)
    embeddings = model.latent_projector(pooled)
    target_all = None
    if model.config.target_mode == "ema":
        # EMA targets own their coordinate system; every observation is encoded so
        # that persistence and horizon references share it with the target.
        with torch.no_grad():
            target_all = model.target_projector(model.target_vision(rgb))
    if previous is None:
        previous = torch.cat((torch.zeros_like(actions[:, :1]), actions[:, :-1]), 1)
    if previous.shape != actions.shape:
        raise ValueError("previous-action override must match the action geometry")
    fused = model.fusion(pooled[:, :-1], proprio[:, :-1], previous)
    hidden, _ = model.backbone(fused)
    belief = model.belief_norm(hidden)
    candidate = actions if candidate is None else candidate
    if candidate.shape != actions.shape:
        raise ValueError("candidate override must match the action geometry")
    horizon = model.config.prediction_horizon
    rolled = model.rollout_belief(belief, candidate, horizon)
    next_latent = model.predict_latent(rolled)
    next_proprio = model.proprio_head(rolled)
    next_rgb = model.pixel_head(rolled).sigmoid().reshape(*rolled.shape[:2], *model.config.image_shape)
    reconstruction = model.pixel_head(pooled).sigmoid().reshape(*pooled.shape[:2], *model.config.image_shape)
    if target_all is not None:
        target = target_all[:, horizon:]
    else:
        target = embeddings[:, horizon:]
        if model.config.target_mode == "stopgrad":
            target = target.detach()
    return {"tokens": tokens, "pooled": pooled, "embeddings": embeddings, "fused": fused,
            "belief": belief, "next_latent": next_latent, "target_latent": target,
            "target_all": target_all, "horizon": horizon, "next_proprio": next_proprio,
            "next_rgb": next_rgb, "rolled": rolled, "reconstruction": reconstruction,
            "embedding_proprio": model.embedding_proprio_head(embeddings) if model.config.embedding_proprio_head else None,
            "next_block": model.block_head(rolled) if getattr(model.config, "block_head", False) else None,
            "embedding_block": model.embedding_block_head(embeddings) if getattr(model.config, "block_head", False) else None,
            "predicted_block": decode_with_frozen_head(model.embedding_block_head, next_latent) if getattr(model.config, "block_head", False) else None}


@torch.no_grad()
def pool_attention_weights(model, tokens):
    """Recompute the learned-query pool's softmax weights: [frames, heads, tokens]."""
    if model.config.vision_pool != "attention":
        return None
    pool = model.vision.spatial_pool
    b, t, n, w = tokens.shape
    x = tokens.reshape(b * t, n, w)
    heads, head_dim = pool.heads, w // pool.heads
    q = pool.query.expand(b * t, -1, -1).view(b * t, 1, heads, head_dim).transpose(1, 2)
    k = pool.kv(pool.norm(x)).view(b * t, n, 2, heads, head_dim).permute(2, 0, 3, 1, 4)[0]
    logits = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(head_dim)
    return logits.softmax(-1).squeeze(2)


class AttentionEntropy:
    def __init__(self):
        self.frames = 0
        self.entropy = 0.
        self.max_weight = 0.
        self.tokens = self.heads = None

    def add(self, weights):
        if weights is None:
            return
        frames, heads, n = weights.shape
        entropy = -(weights * weights.clamp_min(1e-12).log()).sum(-1)
        self.entropy += float(entropy.sum())
        self.max_weight += float(weights.max(-1).values.sum())
        self.frames += frames * heads
        self.tokens, self.heads = n, heads

    def report(self):
        if not self.frames:
            return None
        uniform = math.log(self.tokens)
        mean = self.entropy / self.frames
        return {"tokens_per_frame": self.tokens, "heads": self.heads,
                "uniform_entropy_nats": uniform, "mean_entropy_nats": mean,
                "normalized_entropy": mean / uniform, "mean_max_weight": self.max_weight / self.frames,
                "uniform_max_weight": 1 / self.tokens, "frame_head_count": self.frames}


class ElementMoments:
    """Per-element mean/variance across observations without a covariance matrix."""
    def __init__(self):
        self.count = 0
        self.total = self.square = None

    def add(self, x):
        x = qualify.finite_tensor(x, "elements").flatten(1)
        if self.count == 0:
            self.total, self.square = x.sum(0), x.square().sum(0)
        else:
            if x.shape[1] != self.total.shape[0]:
                raise ValueError("element geometry changed")
            self.total += x.sum(0)
            self.square += x.square().sum(0)
        self.count += x.shape[0]

    def report(self):
        if self.count == 0:
            raise ValueError("no elements were measured")
        mean = self.total / self.count
        variance = (self.square / self.count - mean.square()).clamp_min(0)
        return {"observation_exposures": self.count, "elements": int(self.total.numel()),
                "across_observation_std_mean": float(variance.sqrt().mean()),
                "across_observation_variance_mean": float(variance.mean())}


class Accumulator:
    """Squared-error sums with exact denominators; ratios are formed at report time."""
    def __init__(self):
        self.sums = {}
        self.elements = 0

    def add(self, elements, **sums):
        for key, value in sums.items():
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid squared-error sum for {key}")
            self.sums[key] = self.sums.get(key, 0.) + value
        self.elements += int(elements)

    def mse(self):
        if self.elements <= 0:
            raise ValueError("no elements accumulated")
        return {key: value / self.elements for key, value in self.sums.items()}


def sse(a, b):
    return float((a.detach().double() - b.detach().double()).square().sum())


class Diagnostics:
    """Per-snapshot accumulators over the fixed developer batches."""
    def __init__(self, model, horizons):
        self.model = model
        self.horizons = horizons
        self.stage_moments = {name: qualify.EmbeddingMoments() for name in
                              ("mean_pool", "pooled", "embeddings", "fused", "belief", "next_latent")}
        self.token_elements = ElementMoments()
        self.within_image_std = 0.
        self.adjacent_token_sse = 0.
        self.adjacent_token_elements = 0
        self.frames = 0
        self.attention = AttentionEntropy()
        self.interventions = {name: Accumulator() for name in INTERVENTIONS}
        self.factual = Accumulator()
        self.proprio_factual = Accumulator()
        self.proprio_interventions = {name: Accumulator() for name in INTERVENTIONS}
        self.pixel_factual = Accumulator()
        self.pixel_interventions = {name: Accumulator() for name in INTERVENTIONS}
        self.reconstruction_factual = Accumulator()
        self.reconstruction_foreground = Accumulator()
        self.embedding_proprio_factual = Accumulator()
        self.block_factual = Accumulator()
        self.block_interventions = {name: Accumulator() for name in INTERVENTIONS}
        self.embedding_block_factual = Accumulator()
        self.predicted_block_factual = Accumulator()
        self.predicted_block_interventions = {name: Accumulator() for name in INTERVENTIONS}
        # Moving-window sub-readings (block displacement over the horizon at least MOVING_CANVAS_UNITS).
        self.block_moving_factual = Accumulator(); self.block_moving_interventions = {name: Accumulator() for name in ("candidate_zero", "candidate_shuffle")}
        self.predicted_block_moving_factual = Accumulator(); self.predicted_block_moving_interventions = {name: Accumulator() for name in ("candidate_zero", "candidate_shuffle")}
        self.moving_windows, self.valid_windows = 0, 0
        self.block_valid_frames, self.block_frames = 0, 0
        self.reconstruction_interventions = {name: Accumulator() for name in INTERVENTIONS}
        self.mean_frame_sum, self.mean_frame_count = None, 0
        self.horizon = {k: Accumulator() for k in horizons}
        # Factored latent: per-partition factual and candidate-intervention errors (agent, block, rest).
        self.partition_slices = model.latent_partition_slices() if hasattr(model, "latent_partition_slices") else None
        self.partition_factual = [Accumulator() for _ in (self.partition_slices or ())]
        self.partition_interventions = [{name: Accumulator() for name in ("candidate_zero", "candidate_shuffle")} for _ in (self.partition_slices or ())]
        self.partition_moments = [qualify.EmbeddingMoments() for _ in (self.partition_slices or ())]
        self.position = None
        self.candidate_changed = 0.
        self.batches = 0

    @torch.no_grad()
    def add_batch(self, batch, permutation):
        model = self.model
        rgb, proprio, actions = batch["rgb"], batch["proprio"], batch["actions"]
        fact = forward_stages(model, rgb, proprio, actions)
        tokens = fact["tokens"]
        b, t1, n, w = tokens.shape
        # Stage statistics.
        self.stage_moments["mean_pool"].add(tokens.mean(2))
        for name in ("pooled", "embeddings", "fused", "belief", "next_latent"):
            self.stage_moments[name].add(fact[name])
        coordinates = fact["embeddings"] if fact["target_all"] is None else fact["target_all"]
        if fact["target_all"] is not None:
            self.stage_moments.setdefault("target_embeddings", qualify.EmbeddingMoments()).add(fact["target_all"])
        if self.partition_slices is not None:
            for moments, s in zip(self.partition_moments, self.partition_slices):
                moments.add(coordinates[..., s])
        self.token_elements.add(tokens.reshape(b * t1, n * w))
        self.within_image_std += float(tokens.double().std(dim=2, unbiased=False).mean()) * b * t1
        self.adjacent_token_sse += sse(tokens[:, 1:], tokens[:, :-1])
        self.adjacent_token_elements += tokens[:, 1:].numel()
        self.frames += b * t1
        self.attention.add(pool_attention_weights(model, tokens))
        # Factual prediction versus persistence and per-position errors.
        target, prediction = fact["target_latent"], fact["next_latent"]
        persistence = coordinates[:, :-fact["horizon"]]
        self.factual.add(prediction.numel(), prediction=sse(prediction, target),
                         persistence=sse(persistence, target))
        if self.partition_slices is not None:
            for acc, s in zip(self.partition_factual, self.partition_slices):
                acc.add(prediction[..., s].numel(), prediction=sse(prediction[..., s], target[..., s]), persistence=sse(persistence[..., s], target[..., s]))
        # The rolled belief's proprioception prediction against the observed position at t+H,
        # with the current position as the persistence reference.
        hz, n = fact["horizon"], fact["next_proprio"].shape[1]
        proprio_target = proprio[:, hz:hz + n]
        self.proprio_factual.add(fact["next_proprio"].numel(), prediction=sse(fact["next_proprio"], proprio_target),
                                 persistence=sse(proprio[:, :n], proprio_target))
        # The rolled belief's pixel prediction against the observed frame at t+H, with the
        # current frame as the persistence reference.
        pixel_target = rgb[:, hz:hz + n]
        # The pooled feature's reconstruction of its own frame, against the batch mean
        # frame as the reference that carries no per-frame information.
        mean_frame = rgb.mean(dim=(0, 1), keepdim=True).expand_as(rgb)
        self.reconstruction_factual.add(rgb.numel(), prediction=sse(fact["reconstruction"], rgb), persistence=sse(mean_frame, rgb))
        # The same errors under the foreground weighting (deviation from the batch mean frame).
        valid_all = torch.ones(rgb.shape[:2], dtype=torch.bool, device=rgb.device)
        weights = foreground_weights(rgb, valid_all)
        self.reconstruction_foreground.add(rgb.numel(), prediction=float((((fact["reconstruction"] - rgb).float().square()[valid_all]) * weights).sum()),
                                           persistence=float((((mean_frame - rgb).float().square()[valid_all]) * weights).sum()))
        if fact["embedding_proprio"] is not None:
            # The embedding's own readout of its frame's proprioception, against the batch
            # mean position as the reference that carries no per-frame information.
            mean_proprio = proprio.mean(dim=(0, 1), keepdim=True).expand_as(proprio)
            self.embedding_proprio_factual.add(proprio.numel(), prediction=sse(fact["embedding_proprio"], proprio), persistence=sse(mean_proprio, proprio))
        self.pixel_factual.add(fact["next_rgb"].numel(), prediction=sse(fact["next_rgb"], pixel_target),
                               persistence=sse(rgb[:, :n], pixel_target))
        block_target = block_mask = None
        if fact["next_block"] is not None:
            # The rolled belief's block-centroid prediction against the image-derived block
            # centroid H ticks ahead (held fixed under every intervention), with the current
            # frame's centroid as the persistence reference; anchor and target must both be
            # valid so prediction and persistence share their elements.
            block_targets, present = image_centroid_targets(rgb)
            block_mask = present[:, :n] & present[:, hz:hz + n]
            block_target = block_targets[:, hz:hz + n]
            self.block_factual.add(2 * int(block_mask.sum()),
                                   prediction=sse(fact["next_block"][block_mask], block_target[block_mask]),
                                   persistence=sse(block_targets[:, :n][block_mask], block_target[block_mask]))
            self.predicted_block_factual.add(2 * int(block_mask.sum()),
                                             prediction=sse(fact["predicted_block"][block_mask], block_target[block_mask]),
                                             persistence=sse(block_targets[:, :n][block_mask], block_target[block_mask]))
            moving_mask = block_mask & ((block_target - block_targets[:, :n]).norm(dim=-1) >= MOVING_CANVAS_UNITS / 256.0)
            self.moving_windows += int(moving_mask.sum()); self.valid_windows += int(block_mask.sum())
            if moving_mask.any():
                self.block_moving_factual.add(2 * int(moving_mask.sum()), prediction=sse(fact["next_block"][moving_mask], block_target[moving_mask]), persistence=sse(block_targets[:, :n][moving_mask], block_target[moving_mask]))
                self.predicted_block_moving_factual.add(2 * int(moving_mask.sum()), prediction=sse(fact["predicted_block"][moving_mask], block_target[moving_mask]), persistence=sse(block_targets[:, :n][moving_mask], block_target[moving_mask]))
            # The embedding's block readout of its own frame against the batch mean of the
            # valid centroids as the reference that carries no per-frame information.
            if present.any():
                valid_targets = block_targets[present]
                mean_block = valid_targets.mean(dim=0, keepdim=True).expand_as(valid_targets)
                self.embedding_block_factual.add(valid_targets.numel(),
                                                 prediction=sse(fact["embedding_block"][present], valid_targets),
                                                 persistence=sse(mean_block, valid_targets))
            self.block_valid_frames += int(present.sum())
            self.block_frames += present.numel()
        t = prediction.shape[1]
        if self.position is None:
            self.position = {"prediction": [0.] * t, "persistence": [0.] * t, "elements": [0] * t}
        if len(self.position["elements"]) != t:
            raise ValueError("window length changed between batches")
        for index in range(t):
            self.position["prediction"][index] += sse(prediction[:, index], target[:, index])
            self.position["persistence"][index] += sse(persistence[:, index], target[:, index])
            self.position["elements"][index] += prediction[:, index].numel()
        # Interventions with the factual target and factual prediction held fixed.
        previous = torch.cat((torch.zeros_like(actions[:, :1]), actions[:, :-1]), 1)
        flat = actions.flatten(0, 1)
        shuffled = flat[permutation.to(actions.device)].reshape_as(actions)
        self.candidate_changed += float((shuffled != actions).any(-1).float().mean())
        variants = {
            "candidate_zero": dict(candidate=torch.zeros_like(actions)),
            "candidate_shuffle": dict(candidate=shuffled),
            "previous_action_zero": dict(previous=torch.zeros_like(previous)),
            "previous_action_roll_batch": dict(previous=torch.roll(previous, 1, 0)),
            "proprio_zero": dict(proprio=torch.zeros_like(proprio)),
            "proprio_roll_batch": dict(proprio=torch.roll(proprio, 1, 0)),
            "rgb_roll_batch": dict(rgb=torch.roll(rgb, 1, 0)),
            "rgb_static_first_frame": dict(rgb=rgb[:, :1].expand_as(rgb).contiguous()),
        }
        if actions.shape[-1] == 2 and proprio.shape[-1] == 2:
            # The in-family negatives of the action contrast (planar geometry only): the executed command
            # offsets rotated about the agent; other geometries keep the eight original interventions.
            for degrees in ACTION_CONTRAST_ROTATIONS:
                variants[f"candidate_rotate_{degrees}"] = dict(candidate=counterfactual_actions(actions, proprio, degrees))
        for name, override in variants.items():
            inputs = dict(rgb=rgb, proprio=proprio, actions=actions)
            keywords = {}
            for key, value in override.items():
                (inputs if key in inputs else keywords)[key] = value
            out = forward_stages(model, inputs["rgb"], inputs["proprio"], inputs["actions"], **keywords)
            self.interventions[name].add(
                prediction.numel(), prediction_vs_factual_target=sse(out["next_latent"], target),
                prediction_shift=sse(out["next_latent"], prediction),
                belief_shift=sse(out["belief"], fact["belief"]))
            if self.partition_slices is not None and name in ("candidate_zero", "candidate_shuffle"):
                for accs, s in zip(self.partition_interventions, self.partition_slices):
                    accs[name].add(prediction[..., s].numel(), prediction_vs_factual_target=sse(out["next_latent"][..., s], target[..., s]),
                                   prediction_shift=sse(out["next_latent"][..., s], prediction[..., s]))
            self.proprio_interventions[name].add(
                fact["next_proprio"].numel(), prediction_vs_factual_target=sse(out["next_proprio"], proprio_target),
                prediction_shift=sse(out["next_proprio"], fact["next_proprio"]))
            self.pixel_interventions[name].add(
                fact["next_rgb"].numel(), prediction_vs_factual_target=sse(out["next_rgb"], pixel_target),
                prediction_shift=sse(out["next_rgb"], fact["next_rgb"]))
            self.reconstruction_interventions[name].add(
                rgb.numel(), prediction_vs_factual_target=sse(out["reconstruction"], rgb),
                prediction_shift=sse(out["reconstruction"], fact["reconstruction"]))
            if block_mask is not None:
                self.block_interventions[name].add(
                    2 * int(block_mask.sum()),
                    prediction_vs_factual_target=sse(out["next_block"][block_mask], block_target[block_mask]),
                    prediction_shift=sse(out["next_block"][block_mask], fact["next_block"][block_mask]))
                self.predicted_block_interventions[name].add(
                    2 * int(block_mask.sum()),
                    prediction_vs_factual_target=sse(out["predicted_block"][block_mask], block_target[block_mask]),
                    prediction_shift=sse(out["predicted_block"][block_mask], fact["predicted_block"][block_mask]))
                if name in ("candidate_zero", "candidate_shuffle") and moving_mask.any():
                    self.block_moving_interventions[name].add(2 * int(moving_mask.sum()), prediction_vs_factual_target=sse(out["next_block"][moving_mask], block_target[moving_mask]), prediction_shift=sse(out["next_block"][moving_mask], fact["next_block"][moving_mask]))
                    self.predicted_block_moving_interventions[name].add(2 * int(moving_mask.sum()), prediction_vs_factual_target=sse(out["predicted_block"][moving_mask], block_target[moving_mask]), prediction_shift=sse(out["predicted_block"][moving_mask], fact["predicted_block"][moving_mask]))
        # Open-loop horizons from each factual belief with the executed actions,
        # scored in the target coordinate system (EMA target when configured).
        embeddings, belief = coordinates, fact["belief"]
        for k in self.horizons:
            if t - k + 1 <= 0:
                continue
            acc = self.horizon[k]
            for start in range(t - k + 1):
                h = belief[:, start]
                for j in range(k):
                    h = h + model.transition(torch.cat((h, actions[:, start + j]), -1))
                predicted = model.predict_latent(h)
                truth = embeddings[:, start + k]
                acc.add(predicted.numel(), prediction=sse(predicted, truth),
                        persistence=sse(embeddings[:, start], truth))
        self.batches += 1

    def _moving_section(self, factual, interventions):
        """The moving-window sub-reading: prediction over persistence and the candidate ratios on the windows in
        which the block centroid moves at least MOVING_CANVAS_UNITS over the horizon."""
        if not factual.elements:
            return None
        mse = factual.mse()
        return {"threshold_canvas_units": MOVING_CANVAS_UNITS, "moving_fraction_of_valid_windows": self.moving_windows / max(self.valid_windows, 1), "elements": factual.elements,
                "mse": mse, "prediction_over_persistence": qualify.ratio(mse["prediction"], mse["persistence"]),
                "interventions": {name: {"prediction_over_factual_prediction": qualify.ratio(acc.mse()["prediction_vs_factual_target"], mse["prediction"]),
                                         "prediction_shift_over_persistence": qualify.ratio(acc.mse()["prediction_shift"], mse["persistence"])} for name, acc in interventions.items() if acc.elements}}

    def report(self):
        if self.batches == 0:
            raise ValueError("no batches were measured")
        stages = {name: moments.report() for name, moments in self.stage_moments.items()}
        token = self.token_elements.report()
        adjacent = self.adjacent_token_sse / self.adjacent_token_elements
        token.update(within_image_spatial_std_mean=self.within_image_std / self.frames,
                     adjacent_frame_token_mse=adjacent,
                     adjacent_frame_over_across_observation_variance=qualify.ratio(
                         adjacent, token["across_observation_variance_mean"]))
        factual = self.factual.mse()
        prediction_variance = stages["next_latent"]["covariance_trace"] / stages["next_latent"]["dimension"]
        belief_variance = stages["belief"]["covariance_trace"] / stages["belief"]["dimension"]
        interventions = {}
        for name, acc in self.interventions.items():
            if not acc.elements:
                continue  # an intervention family the checkpoint's geometry does not support
            mse = acc.mse()
            interventions[name] = {
                "mse": mse,
                "prediction_over_factual_prediction": qualify.ratio(mse["prediction_vs_factual_target"], factual["prediction"]),
                "prediction_over_persistence": qualify.ratio(mse["prediction_vs_factual_target"], factual["persistence"]),
                "prediction_shift_over_prediction_variance": qualify.ratio(mse["prediction_shift"], prediction_variance),
                "belief_shift_over_belief_variance": qualify.ratio(mse["belief_shift"], belief_variance),
                "elements": acc.elements}
        horizons = {}
        for k, acc in self.horizon.items():
            if acc.elements:
                mse = acc.mse()
                horizons[str(k)] = {"mse": mse, "elements": acc.elements,
                                    "prediction_over_persistence": qualify.ratio(mse["prediction"], mse["persistence"]),
                                    "persistence_over_one_step_persistence": qualify.ratio(mse["persistence"], factual["persistence"])}
        proprio_factual = self.proprio_factual.mse()
        proprio_interventions = {}
        for name, acc in self.proprio_interventions.items():
            if not acc.elements:
                continue
            mse = acc.mse()
            proprio_interventions[name] = {
                "mse": mse,
                "prediction_over_factual_prediction": qualify.ratio(mse["prediction_vs_factual_target"], proprio_factual["prediction"]),
                "prediction_shift_over_persistence": qualify.ratio(mse["prediction_shift"], proprio_factual["persistence"]),
                "elements": acc.elements}
        reconstruction_factual = self.reconstruction_factual.mse()
        reconstruction_interventions = {}
        for name, acc in self.reconstruction_interventions.items():
            if not acc.elements:
                continue
            mse = acc.mse()
            reconstruction_interventions[name] = {
                "mse": mse,
                "prediction_over_factual_prediction": qualify.ratio(mse["prediction_vs_factual_target"], reconstruction_factual["prediction"]),
                "prediction_shift_over_mean_frame": qualify.ratio(mse["prediction_shift"], reconstruction_factual["persistence"]),
                "elements": acc.elements}
        pixel_factual = self.pixel_factual.mse()
        pixel_interventions = {}
        for name, acc in self.pixel_interventions.items():
            if not acc.elements:
                continue
            mse = acc.mse()
            pixel_interventions[name] = {
                "mse": mse,
                "prediction_over_factual_prediction": qualify.ratio(mse["prediction_vs_factual_target"], pixel_factual["prediction"]),
                "prediction_shift_over_persistence": qualify.ratio(mse["prediction_shift"], pixel_factual["persistence"]),
                "elements": acc.elements}
        block_section = embedding_block_section = None
        if self.block_factual.elements:
            block_factual = self.block_factual.mse()
            block_interventions = {}
            for name, acc in self.block_interventions.items():
                if not acc.elements:
                    continue
                mse = acc.mse()
                block_interventions[name] = {
                    "mse": mse,
                    "prediction_over_factual_prediction": qualify.ratio(mse["prediction_vs_factual_target"], block_factual["prediction"]),
                    "prediction_shift_over_persistence": qualify.ratio(mse["prediction_shift"], block_factual["persistence"]),
                    "elements": acc.elements}
            block_section = {"mse": block_factual, "elements": self.block_factual.elements,
                             "valid_fraction": self.block_valid_frames / max(self.block_frames, 1),
                             "prediction_over_persistence": qualify.ratio(block_factual["prediction"], block_factual["persistence"]),
                             "interventions": block_interventions,
                             "note": "block head on the rolled belief against the image-derived block centroid H ticks ahead (palette soft mask, model units); persistence is the current frame's centroid; anchor and target valid; untrained when the objective has no block_weight"}
        predicted_block_section = None
        if self.predicted_block_factual.elements:
            pb = self.predicted_block_factual.mse()
            pb_interventions = {}
            for name, acc in self.predicted_block_interventions.items():
                if not acc.elements:
                    continue
                mse = acc.mse()
                pb_interventions[name] = {"mse": mse, "prediction_over_factual_prediction": qualify.ratio(mse["prediction_vs_factual_target"], pb["prediction"]),
                                          "prediction_shift_over_persistence": qualify.ratio(mse["prediction_shift"], pb["persistence"]), "elements": acc.elements}
            predicted_block_section = {"mse": pb, "elements": self.predicted_block_factual.elements, "prediction_over_persistence": qualify.ratio(pb["prediction"], pb["persistence"]),
                                       "interventions": pb_interventions, "moving": self._moving_section(self.predicted_block_moving_factual, self.predicted_block_moving_interventions),
                                       "note": "the predicted latent decoded by the embedding block head (weights detached) against the image-derived block centroid H ticks ahead; persistence is the current frame's centroid; anchor and target valid; untrained when the objective has no predicted_block_weight"}
        if block_section is not None:
            block_section["moving"] = self._moving_section(self.block_moving_factual, self.block_moving_interventions)
        if self.embedding_block_factual.elements:
            embedding_block = self.embedding_block_factual.mse()
            embedding_block_section = {"mse": {"prediction": embedding_block["prediction"], "batch_mean": embedding_block["persistence"]},
                                       "elements": self.embedding_block_factual.elements,
                                       "prediction_over_batch_mean": qualify.ratio(embedding_block["prediction"], embedding_block["persistence"]),
                                       "note": "linear head on the projected embedding against the image-derived block centroid of the same frame; the reference is the batch mean centroid over valid frames"}
        position = {"prediction_mse": [s / e for s, e in zip(self.position["prediction"], self.position["elements"])],
                    "persistence_mse": [s / e for s, e in zip(self.position["persistence"], self.position["elements"])],
                    "elements_per_position": self.position["elements"]}
        position["prediction_over_persistence"] = [qualify.ratio(p, q) for p, q in
                                                   zip(position["prediction_mse"], position["persistence_mse"])]
        partitions = None
        if self.partition_slices is not None:
            partitions = {}
            for label, s, acc, accs, moments in zip(PARTITION_LABELS, self.partition_slices, self.partition_factual, self.partition_interventions, self.partition_moments):
                mse = acc.mse()
                summary = moments.report()
                partitions[label] = {"width": s.stop - s.start, "mse": mse, "elements": acc.elements,
                                     "prediction_over_persistence": qualify.ratio(mse["prediction"], mse["persistence"]),
                                     "target_coordinates": {"covariance_trace": summary["covariance_trace"], "covariance_effective_rank": summary["covariance_effective_rank"],
                                                            "population_std_min": summary["population_std_min"]},
                                     "interventions": {name: {"prediction_over_factual_prediction": qualify.ratio(a.mse()["prediction_vs_factual_target"], mse["prediction"])} for name, a in accs.items() if a.elements}}
        return {"batches": self.batches, "frames": self.frames, "stages": stages, "tokens": token, "partitions": partitions,
                "target_coordinate_system": "ema-target" if self.model.config.target_mode == "ema" else "online-projector",
                "pool_attention": self.attention.report(),
                "factual": {"mse": factual, "elements": self.factual.elements,
                            "prediction_over_persistence": qualify.ratio(factual["prediction"], factual["persistence"]),
                            "prediction_variance_per_dimension": prediction_variance,
                            "belief_variance_per_dimension": belief_variance},
                "interventions": interventions, "horizons": horizons, "per_position": position,
                "proprio_prediction": {"mse": proprio_factual, "elements": self.proprio_factual.elements,
                                       "prediction_over_persistence": qualify.ratio(proprio_factual["prediction"], proprio_factual["persistence"]),
                                       "interventions": proprio_interventions,
                                       "note": "proprioception head on the rolled belief against the observed position H ticks ahead; persistence is the current position; untrained when the objective has no proprio_weight"},
                "pixel_prediction": {"mse": pixel_factual, "elements": self.pixel_factual.elements,
                                     "prediction_over_persistence": qualify.ratio(pixel_factual["prediction"], pixel_factual["persistence"]),
                                     "interventions": pixel_interventions,
                                     "note": "pixel head on the rolled belief against the observed frame H ticks ahead; persistence is the current frame; untrained when the objective has no pixel_weight"},
                "reconstruction": {"mse": {"prediction": reconstruction_factual["prediction"], "mean_frame": reconstruction_factual["persistence"]},
                                   "foreground_weighted_mse": {"prediction": self.reconstruction_foreground.mse()["prediction"], "mean_frame": self.reconstruction_foreground.mse()["persistence"],
                                                               "prediction_over_mean_frame": qualify.ratio(self.reconstruction_foreground.mse()["prediction"], self.reconstruction_foreground.mse()["persistence"])},
                                   "elements": self.reconstruction_factual.elements,
                                   "prediction_over_mean_frame": qualify.ratio(reconstruction_factual["prediction"], reconstruction_factual["persistence"]),
                                   "interventions": reconstruction_interventions,
                                   "note": "pixel head on the pooled visual feature against the frame it came from; the reference is the batch mean frame; untrained when the objective has no reconstruction_weight"},
                "embedding_proprio_prediction": ({"mse": {"prediction": self.embedding_proprio_factual.mse()["prediction"], "batch_mean": self.embedding_proprio_factual.mse()["persistence"]},
                                                  "elements": self.embedding_proprio_factual.elements,
                                                  "prediction_over_batch_mean": qualify.ratio(self.embedding_proprio_factual.mse()["prediction"], self.embedding_proprio_factual.mse()["persistence"]),
                                                  "note": "linear head on the projected embedding against the observed proprioception of the same frame; the reference is the batch mean position"}
                                                 if self.embedding_proprio_factual.elements else None),
                "block_prediction": block_section,
                "embedding_block_prediction": embedding_block_section,
                "predicted_block_prediction": predicted_block_section,
                "candidate_shuffle_changed_fraction_mean": self.candidate_changed / self.batches}


def gradient_norms(model, batch, objective, prediction_weight, directions):
    """Backpropagate each loss term separately and report per-group L2 norms."""
    groups = parameter_groups(model)
    counts = {name: sum(p.numel() for _, p in members) for name, members in groups.items()}
    seen, trainable = set(), 0
    for parameter in model.parameters():
        if parameter.requires_grad and id(parameter) not in seen:
            seen.add(id(parameter))
            trainable += parameter.numel()
    if sum(counts.values()) != trainable:
        raise ValueError("parameter groups must cover every trainable parameter exactly once")
    stages = forward_stages(model, batch["rgb"], batch["proprio"], batch["actions"])
    every = torch.ones(stages["next_latent"].shape[:2], dtype=torch.bool, device=stages["next_latent"].device)
    partition_weighting = objective.get("latent_partition_weighting", "none")
    prediction = partitioned_prediction_loss(model, stages["next_latent"].float(), stages["target_latent"].float(), every, partition_weighting)
    partition_terms = {}
    slices = model.latent_partition_slices() if hasattr(model, "latent_partition_slices") else None
    if slices is not None:
        # The share of the prediction term each partition carries: 1/3 under the equal weighting, its
        # width over the latent width under the plain mean, so the three terms sum to the prediction term.
        d = stages["next_latent"].shape[-1]
        for label, s in zip(PARTITION_LABELS, slices):
            share = (1. / len(slices) if partition_weighting == "equal" else (0. if label == "block" else 1. / len(slices)) if partition_weighting == "equal_without_block" else (s.stop - s.start) / d)
            partition_terms[f"prediction_{label}"] = share * F.mse_loss(stages["next_latent"][..., s].float(), stages["target_latent"][..., s].float())
    common = stages["embeddings"]
    regularizer = sigreg(common, knots=objective["sigreg_knots"], projections=objective["sigreg_projections"],
                         directions=directions)
    variance = variance_floor(common, target_std=objective.get("variance_target_std", 1.),
                              epsilon=objective.get("variance_epsilon", 1e-4))
    partition_sigreg_weight = objective.get("partition_sigreg_weight", 0.)
    partition_regularizer = partition_sigreg_term(model, common, objective["sigreg_knots"], objective["sigreg_projections"], directions=directions) if (partition_sigreg_weight and slices is not None) else None
    hz, n = stages["horizon"], stages["next_proprio"].shape[1]
    proprio = F.mse_loss(stages["next_proprio"].float(), batch["proprio"][:, hz:hz + n].float())
    pixel = F.mse_loss(stages["next_rgb"].float(), batch["rgb"][:, hz:hz + n].float())
    if objective.get("reconstruction_weighting", "uniform") == "foreground":
        valid_all = torch.ones(batch["rgb"].shape[:2], dtype=torch.bool, device=batch["rgb"].device)
        reconstruction = ((stages["reconstruction"].float() - batch["rgb"].float()).square()[valid_all] * foreground_weights(batch["rgb"], valid_all)).mean()
    else:
        reconstruction = F.mse_loss(stages["reconstruction"].float(), batch["rgb"].float())
    sigreg_weight, variance_weight = objective["sigreg_weight"], objective.get("variance_weight", 0.)
    proprio_weight, pixel_weight = objective.get("proprio_weight", 0.), objective.get("pixel_weight", 0.)
    reconstruction_weight = objective.get("reconstruction_weight", 0.)
    embedding_proprio_weight = objective.get("embedding_proprio_weight", 0.)
    total = prediction_weight * (prediction + sigreg_weight * regularizer + variance_weight * variance + proprio_weight * proprio + pixel_weight * pixel + reconstruction_weight * reconstruction)
    terms = {"prediction": prediction, **partition_terms, "sigreg": regularizer, "variance_floor": variance, "proprio": proprio, "pixel": pixel, "reconstruction": reconstruction}
    if partition_regularizer is not None:
        total = total + prediction_weight * partition_sigreg_weight * partition_regularizer
        terms["partition_sigreg"] = partition_regularizer
    if stages["embedding_proprio"] is not None:
        embedding_proprio = F.mse_loss(stages["embedding_proprio"].float(), batch["proprio"].float())
        total = total + prediction_weight * embedding_proprio_weight * embedding_proprio
        terms["embedding_proprio"] = embedding_proprio
    block_weight = objective.get("block_weight", 0.)
    embedding_block_weight = objective.get("embedding_block_weight", 0.)
    predicted_block_weight = objective.get("predicted_block_weight", 0.)
    predicted_block_weighting = objective.get("predicted_block_weighting", "uniform")
    if stages["next_block"] is not None:
        targets, present = image_centroid_targets(batch["rgb"])
        block_mask = present[:, hz:hz + n]
        # A batch without a valid block target has no block terms (the objective would raise); the
        # report then omits them rather than carrying a NaN into the JSON.
        if block_mask.any() and present.any():
            block = F.mse_loss(stages["next_block"][block_mask].float(), targets[:, hz:hz + n][block_mask].float())
            embedding_block = F.mse_loss(stages["embedding_block"][present].float(), targets[present].float())
            total = total + prediction_weight * (block_weight * block + embedding_block_weight * embedding_block)
            terms["block"] = block
            terms["embedding_block"] = embedding_block
            if predicted_block_weighting == "displacement":
                moving_mask = block_mask & present[:, :n]
                weights = displacement_weights(targets[:, :n].float(), targets[:, hz:hz + n].float(), moving_mask)
                predicted_block = ((stages["predicted_block"].float() - targets[:, hz:hz + n].float()).square().mean(-1) * weights)[moving_mask].mean()
            else:
                predicted_block = F.mse_loss(stages["predicted_block"][block_mask].float(), targets[:, hz:hz + n][block_mask].float())
            total = total + prediction_weight * predicted_block_weight * predicted_block
            terms["predicted_block"] = predicted_block
    action_contrast_weight = objective.get("action_contrast_weight", 0.)
    if action_contrast_weight and objective.get("action_conditioning", True):
        # The contrast term is reported only for checkpoints whose objective carries it.
        every = torch.ones(stages["next_latent"].shape[:2], dtype=torch.bool, device=stages["next_latent"].device)
        contrast_delta, contrast_normalize = objective.get("action_contrast_delta", 0.02), bool(objective.get("action_contrast_normalize", False))
        action_contrast, _ = action_contrast_term(model, stages, batch["proprio"], batch["actions"], every,
                                                  delta=contrast_delta, normalize=contrast_normalize)
        total = total + prediction_weight * action_contrast_weight * action_contrast
        terms["action_contrast"] = action_contrast
    terms["objective_total"] = total
    result = {"term_values": {name: float(value.detach()) for name, value in terms.items()},
              "objective_weights": {"prediction_weight": prediction_weight, "sigreg_weight": sigreg_weight,
                                    "variance_weight": variance_weight, "proprio_weight": proprio_weight, "pixel_weight": pixel_weight,
                                    "reconstruction_weight": reconstruction_weight, "embedding_proprio_weight": embedding_proprio_weight,
                                    "block_weight": block_weight, "embedding_block_weight": embedding_block_weight, "predicted_block_weight": predicted_block_weight, "predicted_block_weighting": predicted_block_weighting,
                                    "action_contrast_weight": action_contrast_weight, "action_contrast_delta": objective.get("action_contrast_delta"),
                                    "action_contrast_normalize": bool(objective.get("action_contrast_normalize", False)) if action_contrast_weight else objective.get("action_contrast_normalize"),
                                    "latent_partition_weighting": partition_weighting, "partition_sigreg_weight": partition_sigreg_weight},
              "parameter_counts": counts,
              "parameter_norms": {name: math.sqrt(sum(float(p.detach().double().square().sum()) for _, p in members))
                                  for name, members in groups.items()},
              "gradient_norms": {}}
    for name, value in terms.items():
        model.zero_grad(set_to_none=True)
        value.backward(retain_graph=True)
        norms, total_square = {}, 0.
        for group, members in groups.items():
            square = 0.
            missing = 0
            for _, parameter in members:
                if parameter.grad is None:
                    missing += 1
                    continue
                if not torch.isfinite(parameter.grad).all():
                    raise ValueError(f"nonfinite gradient in {group} for term {name}")
                square += float(parameter.grad.detach().double().square().sum())
            norms[group] = {"l2": math.sqrt(square), "parameters_without_gradient": missing,
                            "parameter_tensors": len(members)}
            total_square += square
        norms["total_l2"] = math.sqrt(total_square)
        result["gradient_norms"][name] = norms
    model.zero_grad(set_to_none=True)
    return result


def _mean_gradient_norms(records):
    if not records:
        return None
    result = {}
    for term in records[0]["gradient_norms"]:
        result[term] = {}
        for group in records[0]["gradient_norms"][term]:
            values = [record["gradient_norms"][term][group] for record in records]
            if group == "total_l2":
                result[term][group] = sum(values) / len(values)
            else:
                result[term][group] = sum(value["l2"] for value in values) / len(values)
    return result


def diagnose(snapshots, manifest, *, batch_size=8, max_batches=16, gradient_batches=4,
             stride=None, seed=4217, device="cpu", horizons=HORIZONS):
    if type(batch_size) is not int or batch_size < 1 or type(max_batches) is not int or max_batches < 1:
        raise ValueError("batch_size and max_batches must be positive integers")
    if type(gradient_batches) is not int or gradient_batches < 0:
        raise ValueError("gradient_batches must be a nonnegative integer")
    if not snapshots:
        raise ValueError("at least one labeled snapshot is required")
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("requested device is unavailable")
    results, data_record, reference = {}, None, None
    with qualify.deterministic_rng(seed, device):
        for label, path in snapshots:
            contract, config, verified = qualify.read_contract(path)
            stride_value = contract["context_length"] if stride is None else stride
            dataset, record = qualify.developer_dataset(manifest, contract, stride_value)
            if (dataset.action_dim, dataset.proprio_dim) != (config.action_dim, config.proprio_dim):
                raise ValueError("dataset numeric dimensions differ from the model")
            identity = {key: contract.get(key) for key in ("dataset_hash", "context_length", "normalize")}
            if data_record is None:
                data_record, reference = record, identity
            elif identity != reference:
                raise ValueError(f"snapshot {label} uses a different data contract")
            model = AistheionModel(config)
            load_weights(path, model)
            model = model.to(device).eval()
            for name, tensor in model.state_dict().items():
                qualify.finite_tensor(tensor, f"checkpoint tensor {name}")
            diagnostics = Diagnostics(model, horizons)
            candidate_generator = torch.Generator(device="cpu").manual_seed(seed)
            direction_generator = torch.Generator(device="cpu").manual_seed(seed + 1)
            gradients = []
            for batch_index, start in enumerate(range(0, len(dataset), batch_size)):
                if batch_index >= max_batches:
                    break
                indices = list(range(start, min(start + batch_size, len(dataset))))
                batch = default_collate([dataset[index] for index in indices])
                if "transition_mask" in batch:
                    raise ValueError("masked/padded episodes need their own registered evaluator")
                for key in ("rgb", "proprio", "actions"):
                    batch[key] = batch[key].to(device)
                    qualify.finite_tensor(batch[key], key)
                permutation = torch.randperm(batch["actions"].shape[0] * batch["actions"].shape[1],
                                             generator=candidate_generator)
                diagnostics.add_batch(batch, permutation)
                if batch_index < gradient_batches:
                    directions = torch.randn(config.latent_dim, contract["objective"]["sigreg_projections"],
                                             generator=direction_generator).to(device)
                    with torch.enable_grad():
                        measured = gradient_norms(model, batch, contract["objective"],
                                                  contract["prediction_weight"], directions)
                    measured["batch_index"] = batch_index
                    gradients.append(measured)
            summary = diagnostics.report()
            summary["gradients"] = {"batches": gradients, "mean_gradient_l2": _mean_gradient_norms(gradients)}
            results[label] = {"snapshot": verified, "objective": contract["objective"],
                              "unique_parameters": unique_parameters(model),
                              "prediction_horizon": config.prediction_horizon, **summary}
            del model
    return {"schema_version": 1, "status": "measured", "scientific_gate_passed": None,
            "scope": "developer-same-model-information-content-diagnostics", "data": data_record,
            "evaluation": {"seed": seed, "batch_size": batch_size, "max_batches": max_batches,
                           "gradient_batches": gradient_batches, "horizons": list(horizons),
                           "device": str(device), "precision": "fp32", "deterministic_algorithms": True,
                           "tf32": False, "torch_version": torch.__version__,
                           "cuda_version": torch.version.cuda, "entrypoint_sha256": file_sha256(__file__),
                           "qualify_entrypoint_sha256": file_sha256(qualify.__file__)},
            "interpretation": {
                "coordinates": "All errors use the evaluated checkpoint's own online-projector embeddings; raw values are not comparable across checkpoints.",
                "interventions": "Roll/zero/static replacements change one named input source; the factual target and factual prediction are held fixed. They are not physical counterfactuals or trained controls.",
                "horizons": "Open-loop rollouts reuse the one-step transition beyond its training horizon; persistence at horizon k is the k-step embedding displacement.",
                "attention": "Normalized entropy near 1 means the learned query attends almost uniformly; it does not by itself prove that pooled features lack scene information.",
                "gradients": "Per-term norms are local geometry at the snapshot on a fixed batch subset with fixed SIGReg directions; they are not a training trajectory.",
                "null_ratios": "A zero denominator yields null, never infinity or an implicit success."},
            "snapshots": results}


def parse_snapshot(value):
    label, separator, path = value.partition("=")
    if not separator or not label or not path:
        raise argparse.ArgumentTypeError("use LABEL=PATH")
    return label, Path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=parse_snapshot, action="append", required=True,
                        help="LABEL=PATH; repeatable")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=16)
    parser.add_argument("--gradient-batches", type=int, default=4)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--seed", type=int, default=4217)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    labels = [label for label, _ in args.snapshot]
    if len(set(labels)) != len(labels):
        raise ValueError("snapshot labels must be unique")
    result = diagnose(args.snapshot, args.manifest, batch_size=args.batch_size, max_batches=args.max_batches,
                      gradient_batches=args.gradient_batches, stride=args.stride, seed=args.seed,
                      device=args.device)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "report": str(args.report)}, allow_nan=False))


if __name__ == "__main__":
    main()
