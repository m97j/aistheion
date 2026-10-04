"""Local, proposed interface v0.1. No sibling repository contract is amended."""
from dataclasses import dataclass
from typing import Protocol
import numpy as np


@dataclass(frozen=True)
class ActorObservation:
    rgb: np.ndarray
    proprio: np.ndarray
    timestamp: float
    episode_id: str
    step_id: int

    @classmethod
    def from_payload(cls, payload):
        expected = {"rgb", "proprio", "timestamp", "episode_id", "step_id"}
        if set(payload) != expected:
            raise ValueError("actor payload violates explicit allowlist")
        obj = cls(**payload)
        if obj.rgb.ndim != 3 or obj.rgb.shape[0] != 3 or obj.rgb.dtype != np.uint8:
            raise ValueError("actor RGB must be CHW uint8")
        if not np.isfinite(obj.proprio).all() or not np.isfinite(obj.timestamp):
            raise ValueError("nonfinite actor observation")
        return obj


@dataclass(frozen=True)
class ControlAction:
    domain: str
    control_mode: str
    values: np.ndarray
    units: str
    duration_steps: int = 1

    def validate(self, dimension, low=-1., high=1.):
        if self.values.shape != (dimension,) or not np.isfinite(self.values).all():
            raise ValueError("invalid control action shape/value")
        if np.any(self.values < low) or np.any(self.values > high) or self.duration_steps < 1:
            raise ValueError("control bounds/duration violated")


@dataclass(frozen=True)
class PlannerRequest:
    """Estimated belief only; no private simulator state or future observation."""
    estimated_belief: np.ndarray
    goal_id: str
    environment_id: str
    step_id: int


class Planner(Protocol):
    def propose(self, request: PlannerRequest) -> str: ...


class NullPlanner:
    """Executable independent stub, not an axiom-world integration."""
    def propose(self, request):
        if not np.isfinite(request.estimated_belief).all():
            raise ValueError("invalid belief")
        return "local-policy"


CAPABILITIES = {"schema_version": "0.1-proposed", "atc_connected": False,
                "axiom_connected": False, "snapshot_restore": False,
                "counterfactual_replay_verified": False}

