"""Latent-goal CEM with one-action execution and explicit history ownership.

No pixel decoder, hidden simulator state, reward model, or external planner is
used. Repeated belief transitions beyond one step are an unverified extension
of one-step predictive training, not a claim of learned control performance.
"""
from dataclasses import dataclass
import math
import torch

from ..contracts import ActorObservation


@dataclass(frozen=True)
class LatentMPCConfig:
    horizon: int = 4
    candidates: int = 128
    elites: int = 16
    iterations: int = 5
    cost_mode: str = "terminal"
    time_weights: tuple[float, ...] | None = None
    action_penalty: float = .001
    initial_std: float = 1.
    min_std: float = .05
    max_belief_norm: float = 10_000.
    seed: int = 0
    # Optional per-coordinate weights of the latent distance (normalized to sum 1, so uniform weights
    # give the plain mean); None keeps the whole-latent mean-squared distance.
    latent_weights: tuple[float, ...] | None = None
    # The space of the goal distance: "latent" (the imagined latent against the goal embedding) or "heads" (the
    # belief-path heads on the imagined belief, proprio_head and block_head, against the embedding heads on the goal
    # embedding: the explicit agent / block coordinates the objective trains, in the proprioception convention).
    cost_space: str = "latent"
    head_terms: tuple[str, ...] = ("agent", "block")

    def __post_init__(self):
        for name in ("horizon", "candidates", "elites", "iterations"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 1 <= self.elites <= self.candidates:
            raise ValueError("elites must not exceed candidates")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0,2**63)")
        for name in ("action_penalty", "initial_std", "min_std", "max_belief_norm"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < self.min_std <= self.initial_std or self.max_belief_norm <= 0:
            raise ValueError("positive min_std <= initial_std and max_belief_norm required")
        if self.cost_mode not in {"terminal", "weighted"}:
            raise ValueError("cost_mode must be terminal/weighted")
        if self.cost_space not in {"latent", "heads"}:
            raise ValueError("cost_space must be latent/heads")
        if not isinstance(self.head_terms, (tuple, list)) or not self.head_terms or any(term not in HEAD_TERMS for term in self.head_terms) or len(set(self.head_terms)) != len(self.head_terms):
            raise ValueError("head_terms must name distinct terms among agent/block")
        object.__setattr__(self, "head_terms", tuple(self.head_terms))
        if self.cost_space == "heads" and self.latent_weights is not None:
            raise ValueError("latent_weights apply to the latent cost space only")
        if self.time_weights is not None:
            if self.cost_mode != "weighted" or not isinstance(self.time_weights, (tuple, list)):
                raise ValueError("time_weights require weighted mode and a sequence")
            weights = tuple(self.time_weights)
            if len(weights) != self.horizon or any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
                raise ValueError("time_weights need one finite nonnegative weight per step and positive sum")
            object.__setattr__(self, "time_weights", weights)


@dataclass(frozen=True)
class LatentPlan:
    actions: torch.Tensor
    predicted_latents: torch.Tensor
    total_cost: float
    goal_cost: float
    action_cost: float
    evaluated_sequences: int
    predicted_transitions: int
    seed: int

    @property
    def first_action(self):
        """Only this action is authorized by the controller execution contract."""
        return self.actions[0].clone()


@dataclass(frozen=True)
class ControlDecision:
    action: torch.Tensor
    episode_id: str
    step_id: int
    predicted_cost: float
    evaluated_sequences: int
    execution_steps: int = 1


def _device(model):
    if model.training:
        raise ValueError("latent MPC requires model.eval(); model mode is never changed implicitly")
    if not getattr(model.config, "latent_dim", 0):
        raise ValueError("latent MPC requires a latent prediction model")
    parameters = list(model.parameters())
    if not parameters or any(p.dtype != torch.float32 for p in parameters):
        raise ValueError("the current latent planner requires FP32 model parameters")
    device = parameters[0].device
    if any(p.device != device for p in parameters):
        raise ValueError("the current planner requires a single model device")
    return device


def _finite_tensor(value, device, name):
    value = torch.as_tensor(value, device=device)
    if value.is_complex() or value.dtype == torch.bool:
        raise ValueError(f"{name} must contain real numeric values")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    return value.detach().float()


def _rgb(value, model, device):
    value = torch.as_tensor(value, device=device)
    if value.dtype == torch.uint8:
        value = value.float() / 255
    else:
        if not value.is_floating_point():
            raise ValueError("RGB must be uint8 or floating point")
        value = _finite_tensor(value, device, "RGB")
    if value.ndim == 3:
        value = value.unsqueeze(0)
    if value.shape != (1, 3, model.config.image_size, model.config.image_size):
        raise ValueError("RGB must contain exactly one configured-resolution CHW image")
    if value.min() < 0 or value.max() > 1:
        raise ValueError("floating RGB must use the training [0,1] pixel range")
    return value


@torch.no_grad()
def encode_goal(model, goal_rgb):
    """Encode a permitted image in the predictor's training-target space.

    EMA predictors use the frozen EMA target encoder/projector. Online and
    stop-gradient variants use the online encoder/projector. Goal features never
    enter the causal observation backbone or its streaming cache.
    """
    device = _device(model)
    rgb = _rgb(goal_rgb, model, device).unsqueeze(1)
    with torch.autocast(device_type=device.type, enabled=False):
        if model.config.target_mode == "ema":
            latent = model.target_projector(model.target_vision(rgb))[:, 0]
        else:
            latent = model.latent_projector(model.vision(rgb))[:, 0]
    if latent.shape != (1, model.config.latent_dim) or not torch.isfinite(latent).all():
        raise FloatingPointError("goal encoder produced invalid latent features")
    return latent.detach().clone()


@torch.no_grad()
def imagine_latent(model, belief, candidate_actions, *, max_belief_norm=10_000.):
    """No-observation rollout using exactly the trained one-step transition.

    The recurrence feeds predicted beliefs back into the transition. One-step
    training does not guarantee that this multi-step belief distribution is
    accurate. Numerical divergence raises; no substitute reward is fabricated.
    """
    device = _device(model)
    if type(max_belief_norm) not in (int, float) or not math.isfinite(max_belief_norm) or max_belief_norm <= 0:
        raise ValueError("max_belief_norm must be finite and positive")
    belief = _finite_tensor(belief, device, "belief")
    actions = _finite_tensor(candidate_actions, device, "candidate actions")
    if belief.ndim != 2 or belief.shape[1] != model.config.width or belief.shape[0] < 1:
        raise ValueError("belief must have shape [B,width]")
    if actions.ndim != 3 or actions.shape[0] != belief.shape[0] or actions.shape[1] < 1 or actions.shape[2] != model.config.action_dim:
        raise ValueError("candidate actions must have shape [B,H,action_dim]")
    if actions.abs().max() > 1:
        raise ValueError("candidate actions must be inside [-1,1]")
    latents, states = [], []
    with torch.autocast(device_type=device.type, enabled=False):
        h = belief
        if (h.norm(dim=-1) > max_belief_norm).any():
            raise FloatingPointError("initial belief exceeds the configured norm limit")
        predict = getattr(model, "predict_latent", None) or model.latent_predictor  # stubs expose the predictor only
        for action in actions.unbind(1):
            h = h + model.transition(torch.cat((h, action), dim=-1))
            z = predict(h)
            if not torch.isfinite(h).all() or not torch.isfinite(z).all() or (h.norm(dim=-1) > max_belief_norm).any():
                raise FloatingPointError("latent rollout diverged; plan rejected")
            states.append(h)
            latents.append(z)
    return {"belief": torch.stack(states, dim=1), "latent": torch.stack(latents, dim=1)}


def latent_weight_vector(latent_weights, dim, device):
    """Per-coordinate weights of the latent distance normalized to sum 1 (uniform when None)."""
    if latent_weights is None:
        return None
    weights = torch.as_tensor(tuple(latent_weights), dtype=torch.float32, device=device)
    if weights.shape != (dim,) or not torch.isfinite(weights).all() or bool((weights < 0).any()) or float(weights.sum()) <= 0:
        raise ValueError("latent_weights must be a nonnegative finite vector over the latent coordinates with a positive sum")
    return weights / weights.sum()


def partition_latent_weights(model):
    """The per-coordinate weights that make the latent distance the mean over (agent, block, rest)
    partitions of the per-partition mean-squared distance (the partition-weighted prediction loss)."""
    slices = model.latent_partition_slices()
    if slices is None:
        raise ValueError("partition_latent_weights requires model.latent_partition")
    weights = [0.] * model.config.latent_dim
    for s in slices:
        for i in range(s.start, s.stop):
            weights[i] = 1. / (len(slices) * (s.stop - s.start))
    return tuple(weights)


HEAD_TERMS = ("agent", "block")


@torch.no_grad()
def head_space_goal(model, goal_latent):
    """The goal in the heads' coordinates: the embedding position head and the embedding block head applied to the
    goal embedding (the proprioception convention canvas / 256 - 1; the block centroid in the same convention)."""
    c = model.config
    if not getattr(c, "embedding_proprio_head", False) or not getattr(c, "block_head", False):
        raise ValueError("the head-space goal requires model.embedding_proprio_head and model.block_head")
    goal = _finite_tensor(goal_latent, _device(model), "goal latent")
    if goal.ndim != 2 or goal.shape[1] != c.latent_dim:
        raise ValueError("goal latent must have shape [B,latent_dim]")
    return {"agent": model.embedding_proprio_head(goal).detach().clone(), "block": model.embedding_block_head(goal).detach().clone()}


def head_space_errors(model, beliefs, goal_heads, terms=HEAD_TERMS):
    """Per-step mean over the named terms of the mean-squared distance between the belief-path heads on imagined
    beliefs [B,H,width] (proprio_head: the agent position, block_head: the block centroid, the four-tick predictions
    the objective trains) and the goal heads; returns [B,H]."""
    if not terms or any(term not in HEAD_TERMS for term in terms) or len(set(terms)) != len(terms):
        raise ValueError("terms must name distinct terms among agent/block")
    if not getattr(model.config, "block_head", False) and "block" in terms:
        raise ValueError("the block term requires model.block_head")
    if beliefs.ndim != 3 or beliefs.shape[-1] != model.config.width:
        raise ValueError("beliefs must have shape [B,H,width]")
    errors = []
    if "agent" in terms:
        errors.append((model.proprio_head(beliefs) - goal_heads["agent"][:, None]).square().mean(dim=-1))
    if "block" in terms:
        errors.append((model.block_head(beliefs) - goal_heads["block"][:, None]).square().mean(dim=-1))
    return torch.stack(errors).mean(dim=0)


def _cost(rollout, goal, actions, config, model=None, goal_heads=None):
    latents = rollout["latent"]
    if config.cost_space == "heads":
        errors = head_space_errors(model, rollout["belief"], goal_heads, config.head_terms)
    else:
        weights = latent_weight_vector(config.latent_weights, latents.shape[-1], latents.device)
        if weights is None:
            errors = (latents - goal[:, None]).square().mean(dim=-1)
        else:
            errors = ((latents - goal[:, None]).square() * weights).sum(dim=-1)
    if config.cost_mode == "terminal":
        goal_cost = errors[:, -1]
    else:
        weights = torch.tensor(config.time_weights or (1.,) * config.horizon,
                               dtype=torch.float32, device=latents.device)
        goal_cost = (errors * (weights / weights.sum())).sum(dim=-1)
    action_cost = config.action_penalty * actions.square().mean(dim=(1, 2))
    total = goal_cost + action_cost
    if not torch.isfinite(total).all():
        raise FloatingPointError("nonfinite latent planning cost; plan rejected")
    return total, goal_cost, action_cost


@torch.no_grad()
def plan_latent(model, belief, goal_latent, config=LatentMPCConfig(), *, seed=None):
    """CEM returns the best evaluated sequence; the actor executes only its first action.

    Every iteration evaluates exactly `candidates` sequences, one of which is
    the current mean. The initial mean is zero; no unreported warm start or
    extra final-mean evaluation is used. All random draws use a private RNG.
    """
    if not isinstance(config, LatentMPCConfig):
        raise TypeError("config must be LatentMPCConfig")
    device = _device(model)
    belief = _finite_tensor(belief, device, "belief")
    goal = _finite_tensor(goal_latent, device, "goal latent")
    if belief.shape != (1, model.config.width) or goal.shape != (1, model.config.latent_dim):
        raise ValueError("planning expects exactly one belief and one goal latent")
    seed = config.seed if seed is None else seed
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0,2**63)")
    generator = torch.Generator(device=device).manual_seed(seed)
    goal_heads = head_space_goal(model, goal) if config.cost_space == "heads" else None
    mean = torch.zeros(config.horizon, model.config.action_dim, device=device)
    std = torch.full_like(mean, config.initial_std)
    best = None
    with torch.autocast(device_type=device.type, enabled=False):
        for _ in range(config.iterations):
            noise = torch.randn(config.candidates, *mean.shape, device=device, generator=generator)
            actions = (mean + std * noise).clamp(-1, 1)
            actions[0] = mean
            rollout = imagine_latent(model, belief.expand(config.candidates, -1), actions,
                                     max_belief_norm=config.max_belief_norm)
            total, goal_cost, action_cost = _cost(rollout, goal, actions, config, model, goal_heads)
            index = int(total.argmin())
            if best is None or float(total[index]) < best[0]:
                best = (float(total[index]), float(goal_cost[index]), float(action_cost[index]),
                        actions[index].clone(), rollout["latent"][index].clone())
            # Stable tie-breaking avoids device-dependent top-k ordering for ties.
            selected = actions[torch.argsort(total, stable=True)[:config.elites]]
            mean = selected.mean(dim=0).clamp(-1, 1)
            std = selected.std(dim=0, unbiased=False).clamp_min(config.min_std)
    evaluated = config.candidates * config.iterations
    return LatentPlan(best[3], best[4], best[0], best[1], best[2], evaluated,
                      evaluated * config.horizon, seed)


class LatentMPCController:
    """Episode-scoped history; only confirmed executed actions enter observation.

    Call reset, then alternate act(current_observation) and
    record_executed_action(actual_action). An environment action remap must be
    inverted into the model's normalized action coordinates before recording.
    """
    def __init__(self, model, config=LatentMPCConfig()):
        _device(model)
        if not isinstance(config, LatentMPCConfig):
            raise TypeError("config must be LatentMPCConfig")
        self.model, self.config = model, config
        self.episode_id = None
        self.last_plan = None

    @torch.no_grad()
    def reset(self, episode_id, goal_rgb):
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("episode_id must be a nonempty string")
        goal = encode_goal(self.model, goal_rgb)
        self.episode_id, self.goal_latent = episode_id, goal
        self.caches, self.last_plan = None, None
        self.previous_action = torch.zeros(1, 1, self.model.config.action_dim, device=_device(self.model))
        self.next_step, self.last_timestamp, self.awaiting_execution = 0, None, False

    @torch.no_grad()
    def act(self, observation):
        if self.episode_id is None:
            raise RuntimeError("reset must establish an episode and goal before act")
        if self.awaiting_execution:
            raise RuntimeError("record the actual executed action before the next observation")
        if isinstance(observation, dict):
            observation = ActorObservation.from_payload(observation)
        elif type(observation) is ActorObservation:
            observation = ActorObservation.from_payload(vars(observation))
        else:
            raise TypeError("act requires the allowlisted ActorObservation payload")
        if observation.episode_id != self.episode_id or type(observation.step_id) is not int or observation.step_id != self.next_step:
            raise ValueError("episode or sequential observation step mismatch; reset at boundaries")
        if self.last_timestamp is not None and observation.timestamp <= self.last_timestamp:
            raise ValueError("observation timestamps must strictly increase")
        device = _device(self.model)
        rgb = _rgb(observation.rgb, self.model, device).unsqueeze(1)
        proprio = _finite_tensor(observation.proprio, device, "proprio")
        if proprio.shape != (self.model.config.proprio_dim,):
            raise ValueError("proprio dimension differs from model config")
        with torch.autocast(device_type=device.type, enabled=False):
            belief, _, caches = self.model.observe(rgb, proprio[None, None], self.previous_action, self.caches)
            plan = plan_latent(self.model, belief[:, -1], self.goal_latent, self.config,
                               seed=(self.config.seed + self.next_step) % 2**63)
        self.caches, self.last_plan = caches, plan
        self.last_timestamp = observation.timestamp
        self.awaiting_execution = True
        return ControlDecision(plan.first_action, self.episode_id, self.next_step,
                               plan.total_cost, plan.evaluated_sequences)

    def record_executed_action(self, action):
        if self.episode_id is None or not self.awaiting_execution:
            raise RuntimeError("there is no pending single-action decision")
        action = _finite_tensor(action, _device(self.model), "executed action")
        if action.shape != (self.model.config.action_dim,) or action.abs().max() > 1:
            raise ValueError("recorded action must have shape [action_dim] and lie in [-1,1]")
        self.previous_action = action[None, None].clone()
        self.next_step += 1
        self.awaiting_execution = False
