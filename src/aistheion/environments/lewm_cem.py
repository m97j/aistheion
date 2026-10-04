"""Original pinned CEM/policy modules behind an explicit RGB/goal actor boundary."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np

from .pusht import audit_installed_source


@dataclass(frozen=True)
class CEMConfig:
    horizon: int = 5
    receding_horizon: int = 5
    action_block: int = 5
    samples: int = 300
    iterations: int = 30
    elites: int = 30
    seed: int = 42

    def __post_init__(self):
        if any(type(getattr(self, key)) is not int or getattr(self, key) < 1
               for key in ("horizon", "receding_horizon", "action_block", "samples", "iterations", "elites")):
            raise ValueError("CEM sizes must be positive integers")
        if self.action_block != 5 or self.receding_horizon > self.horizon:
            raise ValueError("author model requires five raw actions per tick and a valid receding horizon")
        if not 2 <= self.elites <= self.samples:
            raise ValueError("original unbiased elite std requires at least two elites")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("invalid policy seed")


class ActionScaler:
    """Persisted numeric transform; training/evaluation statistics are identified separately."""
    def __init__(self, mean, scale):
        self.mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        self.scale = np.asarray(scale, dtype=np.float64).reshape(-1)
        if self.mean.shape != (2,) or self.scale.shape != (2,) or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError("action mean/scale must be finite two-vectors with positive scale")

    def transform(self, value):
        return (value - self.mean) / self.scale

    def inverse_transform(self, value):
        return value * self.scale + self.mean


class FiniteCostBoundary:
    """Validate each actual model cost call without changing solver/model arithmetic."""
    def __init__(self, model):
        self.model = model
        self.calls = 0
        self.candidate_sequences = 0

    def get_cost(self, info, candidates):
        import torch
        if set(info) != {"pixels", "goal", "action"}:
            raise ValueError("upstream model actor input violates RGB/goal/action allowlist")
        cost = self.model.get_cost(info, candidates)
        if cost.shape != candidates.shape[:2] or not torch.isfinite(cost).all():
            raise ValueError("nonfinite or malformed learned CEM cost")
        self.calls += 1
        self.candidate_sequences += candidates.shape[0] * candidates.shape[1]
        return cost


class LeWMCEMPolicy:
    """Use the unchanged 0.0.6 WorldModelPolicy and CEMSolver on one live slot.

    Model weights are provided by the caller. No pretrained weight loading,
    training, environment access or privileged reset data is done here.
    ``preprocess_pixels`` must be the checkpoint's explicit image transform.
    """
    def __init__(self, model, preprocess_pixels, action_mean, action_scale,
                 *, config=CEMConfig(), normalization_provenance: str):
        import torch
        from gymnasium.spaces import Box
        self.source = audit_installed_source()
        from stable_worldmodel.policy import PlanConfig, WorldModelPolicy
        from stable_worldmodel.solver.cem import CEMSolver
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("CEM requires model.eval() and requires_grad_(False)")
        if not normalization_provenance:
            raise ValueError("normalization provenance is required")
        self.config, self.normalization_provenance = config, normalization_provenance
        self.boundary = FiniteCostBoundary(model)
        self.solver = CEMSolver(model=self.boundary, batch_size=1, num_samples=config.samples,
                               n_steps=config.iterations, topk=config.elites, var_scale=1.,
                               device=next(model.parameters()).device, seed=config.seed)
        plan = PlanConfig(horizon=config.horizon, receding_horizon=config.receding_horizon,
                          history_len=1, action_block=5, warm_start=True)
        self.policy = WorldModelPolicy(solver=self.solver, config=plan,
            process={"action": ActionScaler(action_mean, action_scale)},
            transform={"pixels": preprocess_pixels, "goal": preprocess_pixels})
        # The original solver computes action width from shape[1:], i.e. it
        # expects a batched Box even for one environment.
        self.policy.set_env(SimpleNamespace(num_envs=1,
            action_space=Box(low=-1., high=1., shape=(1, 2), dtype=np.float32)))
        self.previous = np.zeros((1, 1, 2), dtype=np.float64)
        self.next_step = 0
        self.episode_id = None
        self.pending = False

    def act(self, observation, goal):
        if self.pending:
            raise RuntimeError("record the applied action before requesting another action")
        if self.episode_id is None:
            self.episode_id = observation.episode_id
        if observation.episode_id != self.episode_id or observation.step_id != self.next_step:
            raise ValueError("policy requires a contiguous single-episode observation stream")
        if observation.rgb.shape != (3, 224, 224) or goal.rgb.shape != (3, 224, 224):
            raise ValueError("author model actor requires RGB224")
        info = {"pixels": observation.rgb.transpose(1, 2, 0)[None, None].copy(),
                "goal": goal.rgb.transpose(1, 2, 0)[None, None].copy(),
                "action": self.previous.copy()}
        action = np.asarray(self.policy.get_action(info), dtype=np.float64).reshape(-1)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("original CEM produced an invalid action")
        self.pending = True
        return action

    def record_executed_action(self, applied):
        value = np.asarray(applied, dtype=np.float64)
        if not self.pending or value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError("a finite applied action must match a pending decision")
        self.previous = value.reshape(1, 1, 2).copy()
        self.pending = False
        self.next_step += 1

    @property
    def evidence(self):
        return {"source": self.source, "config": asdict(self.config),
                "normalization_provenance": self.normalization_provenance,
                "model_cost_calls": self.boundary.calls,
                "candidate_sequences": self.boundary.candidate_sequences,
                "original_cem_and_policy_source": True,
                "original_full_evaluator_reproduction": False,
                "candidate_or_action_clipping": False,
                "observation_history_ticks": 1,
                "execution_block_raw_steps": self.config.receding_horizon * 5}
