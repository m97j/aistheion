"""Developer diagnostics for latent goal costs and registered relative-target CEM.

These helpers are not learned policies, reward functions or scientific gates.
Simulator state must remain outside the model/planner call surface.
"""
from __future__ import annotations

import numpy as np
import torch

from .latent_mpc import HEAD_TERMS, head_space_errors, imagine_latent, latent_weight_vector

CHAINED_MARGIN = 20.0  # chained targets are clipped to [margin, 512 - margin] on the native canvas


def _array(value, name):
    result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _targets(agent, r, radius, chained):
    """Anchored: every target is agent + r_t * radius (one anchor per sequence, the registered form). Chained:
    target_t = agent + sum_{s<=t} r_s * radius, clipped to the canvas margin, so a sequence can reach radius * H."""
    if chained:
        return (agent + (r * radius).cumsum(dim=-2)).clamp(CHAINED_MARGIN, 512.0 - CHAINED_MARGIN)
    return agent + r * radius


def target_coordinates(agent_xy, relative, radius=40.0, *, chained=False):
    """Absolute canvas targets and model-space actions of relative candidates; anchored by default, chained
    (cumulative) when ``chained`` (a declared evaluation adaptation whose reach is radius * H)."""
    agent = _array(agent_xy, "agent")
    r = _array(relative, "relative candidates")
    if agent.shape != (2,) or r.ndim not in (2, 3) or r.shape[-1] != 2:
        raise ValueError("expected agent [2] and relative candidates [...,H,2]")
    if not np.isfinite(radius) or radius <= 0 or np.any(np.abs(r) > 1):
        raise ValueError("positive radius and candidates in [-1,1] required")
    # Match the existing evaluator's FP32 coordinate conversion exactly.
    targets = _targets(torch.as_tensor(agent).float(), torch.as_tensor(r).float(), radius, chained)
    actions = (targets / 256.0 - 1.0).clamp(-1, 1)
    return ((actions + 1.0) * 256.0).numpy(), actions


def command_to_absolute_target(target_xy, observed_agent_xy):
    """Convert one frozen canvas target to the native relative action."""
    target = _array(target_xy, "target")
    agent = _array(observed_agent_xy, "agent")
    if target.shape != (2,) or agent.shape != (2,):
        raise ValueError("target and observed agent must have shape [2]")
    command = (target - agent) / 100.0
    if np.any(np.abs(command) > 1):
        raise ValueError("fixed target cannot be executed inside the action contract")
    return command


def candidate_bank(*, seed, horizon=4, random_count=32):
    """Hold, eight fixed compass targets, then common random action sequences."""
    if type(horizon) is not int or horizon < 1 or type(random_count) is not int or random_count < 1:
        raise ValueError("positive horizon and random_count required")
    rng = np.random.default_rng(seed)
    directions = np.array([[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]], dtype=np.float32)
    bank = [np.zeros((horizon,2), dtype=np.float32)]
    names = ["hold"]
    for i,direction in enumerate(directions):
        bank.append(np.repeat(direction[None], horizon, axis=0))
        names.append(f"compass_{i}")
    for i in range(random_count):
        bank.append(np.clip(rng.standard_normal((horizon,2)), -1,1).astype(np.float32))
        names.append(f"random_{i}")
    return names, np.stack(bank)


@torch.no_grad()
def relative_cem_plan(model, belief, goal, agent_xy, *, seed, radius=40.0,
                      horizon=4, candidates=128, elites=16, iterations=5,
                      action_penalty=.001, min_std=.05, latent_weights=None,
                      goal_heads=None, head_terms=HEAD_TERMS, chained=False):
    """Instrument the existing developer CEM without changing its search rule.

    Returns the full best evaluated sequence for native replay. All candidate
    targets remain anchored to the same observed current position unless ``chained``
    (cumulative targets, a declared evaluation adaptation). ``latent_weights``
    (per-coordinate, normalized to sum 1) replaces the whole-latent mean-squared goal
    distance by a weighted one; None keeps the registered distance. ``goal_heads`` (the
    output of ``head_space_goal``) replaces the latent distance by the head-space distance
    over ``head_terms`` (the belief-path heads on the imagined terminal belief).
    """
    if goal_heads is not None and latent_weights is not None:
        raise ValueError("latent_weights apply to the latent cost only")
    weights = latent_weight_vector(latent_weights, goal.shape[-1], goal.device)
    if belief.shape != (1, model.config.width) or goal.shape != (1, model.config.latent_dim):
        raise ValueError("one belief and one goal embedding required")
    if not 1 <= elites <= candidates or min(horizon, iterations) < 1:
        raise ValueError("invalid CEM dimensions")
    if not np.isfinite([radius, action_penalty, min_std]).all() or radius <= 0 or action_penalty < 0 or min_std <= 0:
        raise ValueError("invalid CEM scale")
    if belief.device.type != "cpu" or goal.device.type != "cpu":
        raise ValueError("this registered diagnostic is CPU-only")
    agent = torch.from_numpy(_array(agent_xy, "agent")).float()
    if agent.shape != (2,):
        raise ValueError("agent must have shape [2]")
    generator = torch.Generator().manual_seed(seed)
    mean = torch.zeros(horizon,2)
    std = torch.ones(horizon,2)
    best = None
    for _ in range(iterations):
        noise = torch.randn(candidates,horizon,2,generator=generator)
        relative = (mean + std * noise).clamp(-1,1)
        relative[0] = mean
        actions = (_targets(agent, relative, radius, chained) / 256.0 - 1.0).clamp(-1,1)
        rollout = imagine_latent(model, belief.expand(candidates,-1), actions)
        if goal_heads is not None:
            goal_cost = head_space_errors(model, rollout["belief"], goal_heads, head_terms)[:, -1]
        else:
            predicted = rollout["latent"][:,-1]
            goal_cost = (predicted-goal).square().mean(-1) if weights is None else ((predicted-goal).square() * weights).sum(-1)
        total = goal_cost + action_penalty * relative.square().mean((1,2))
        if not torch.isfinite(total).all():
            raise FloatingPointError("nonfinite CEM cost")
        index = int(total.argmin())
        if best is None or float(total[index]) < best["total_cost"]:
            best = {"total_cost":float(total[index]), "goal_cost":float(goal_cost[index]),
                    "relative":relative[index].numpy().copy()}
        elite = relative[torch.argsort(total, stable=True)[:elites]]
        mean = elite.mean(0).clamp(-1,1)
        std = elite.std(0,unbiased=False).clamp_min(min_std)
    best["evaluated_sequences"] = candidates * iterations
    return best


def average_ranks(values):
    """One-based ranks with equal values assigned their average rank."""
    values = _array(values, "rank values")
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("at least two rank values required")
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values),dtype=np.float64)
    start=0
    while start<len(values):
        end=start+1
        while end<len(values) and values[order[end]]==values[order[start]]:
            end+=1
        result[order[start:end]]=(start+1+end)/2.0
        start=end
    return result


def rank_correlation(first, second, flat_tolerance=1e-9):
    first,second=_array(first,"first"),_array(second,"second")
    if first.shape!=second.shape or first.ndim!=1 or len(first)<2:
        raise ValueError("paired vectors of length >=2 required")
    if np.ptp(first)<=flat_tolerance or np.ptp(second)<=flat_tolerance:
        return None
    return float(np.corrcoef(average_ranks(first),average_ranks(second))[0,1])


def ranking_diagnostic(predicted_total, realized_total, physical_distance):
    """Separate prediction ranking from the latent metric's physical ranking."""
    predicted=_array(predicted_total,"predicted costs")
    realized=_array(realized_total,"realized costs")
    physical=_array(physical_distance,"physical distances")
    if predicted.ndim!=1 or predicted.shape!=realized.shape or predicted.shape!=physical.shape or len(predicted)<2:
        raise ValueError("at least two paired candidate outcomes required")
    chosen=int(predicted.argmin()); metric=int(realized.argmin()); best=int(physical.argmin())
    return {
        "candidates":len(predicted),
        "prediction_to_realized_cost_spearman":rank_correlation(predicted,realized),
        "realized_cost_to_physical_distance_spearman":rank_correlation(realized,physical),
        "prediction_to_physical_distance_spearman":rank_correlation(predicted,physical),
        "selected_indices":{"predicted":chosen,"realized_metric":metric,"physical":best},
        "physical_distance":{"predicted_choice":float(physical[chosen]),"realized_metric_choice":float(physical[metric]),"best_in_bank":float(physical[best])},
        "physical_regret":{"predicted_choice":float(physical[chosen]-physical[best]),"realized_metric_choice":float(physical[metric]-physical[best])},
        "physical_distance_range":float(np.ptp(physical)),
        "realized_cost_range":float(np.ptp(realized)),
    }


class AgentBlockContacts:
    """Observe agent-block post-solve callbacks while preserving the native one.

    Attach after every native reset. Counts exclude reset-settling contacts and
    exclude wall/block-wall collisions. The callback does not alter physics.
    """
    def __init__(self, env):
        self.count=0
        original=env._handle_collision
        def callback(arbiter,space,data):
            original(arbiter,space,data)
            bodies=[s.body for s in arbiter.shapes]
            if ((bodies[0] is env.agent and bodies[1] is env.block)
                    or (bodies[1] is env.agent and bodies[0] is env.block)):
                self.count+=len(arbiter.contact_point_set.points)
        env.space.on_collision(0,0,post_solve=callback)
