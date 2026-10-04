"""Deterministic engineering fixture, never evidence of robotics generalization."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .data import SCHEMA_VERSION, audit_manifest, file_sha256, write_manifest


class CueReachEnv:
    """Remember a brief visual target cue and control a planar point.

    State transition is x[t+1] = clip(x[t] + 0.12 * clip(a[t], -1, 1)).
    RGB and proprio contain current position; the target is visible only in the
    first cue_steps observations. Full horizon is retained after first success.
    Hidden target and distance are returned only to the evaluator in info.
    """

    action_dim = 2
    proprio_dim = 2
    action_scale = 0.12
    dt = 0.1

    def __init__(self, horizon: int = 32, image_size: int = 32, cue_steps: int = 3):
        if type(horizon) is not int or horizon < 2 or image_size < 8 or not 1 <= cue_steps < horizon:
            raise ValueError("require horizon>=2, image_size>=8 and 1<=cue_steps<horizon")
        self.horizon, self.image_size, self.cue_steps = horizon, image_size, cue_steps
        self._closed = True

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        self._rng = np.random.default_rng(seed)
        self._position = self._rng.uniform(-0.8, 0.8, size=2).astype(np.float32)
        self._target = self._rng.uniform(-0.75, 0.75, size=2).astype(np.float32)
        self._step = 0
        self._closed = False
        return self._observation()

    def _observation(self) -> dict[str, Any]:
        image = np.full((3, self.image_size, self.image_size), 18, dtype=np.uint8)
        image[:, (0, -1), :] = 65
        image[:, :, (0, -1)] = 65

        def draw(point: np.ndarray, color: tuple[int, int, int], radius: int) -> None:
            pixel = np.rint((point + 1.0) * 0.5 * (self.image_size - 3)).astype(int) + 1
            x, y = np.clip(pixel, 1, self.image_size - 2)
            image[:, max(1, y - radius): min(self.image_size - 1, y + radius + 1), max(1, x - radius): min(self.image_size - 1, x + radius + 1)] = np.asarray(color, dtype=np.uint8)[:, None, None]

        if self._step < self.cue_steps:
            draw(self._target, (240, 65, 55), 1)
        draw(self._position, (65, 155, 240), 0)
        return {"rgb": image, "proprio": self._position.copy(), "timestamp": np.float64(self._step * self.dt)}

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self._closed:
            raise RuntimeError("call reset before stepping or after the horizon")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.all(np.isfinite(action)):
            raise ValueError("action must be finite [2]")
        applied = np.clip(action, -1.0, 1.0)
        self._position = np.clip(self._position + self.action_scale * applied, -0.95, 0.95).astype(np.float32)
        self._step += 1
        distance = float(np.linalg.norm(self._target - self._position))
        success = distance <= 0.12
        truncated = self._step >= self.horizon
        self._closed = truncated
        info = {"hidden_target": self._target.copy(), "distance": distance, "success": bool(success), "cue_visible": self._step < self.cue_steps, "applied_action": applied.copy()}
        return self._observation(), float(success) - distance, False, truncated, info


def generate_fixture_dataset(output_dir: str | Path, episodes: int = 24, horizon: int = 32, seed: int = 0, image_size: int = 32, cue_steps: int = 3) -> Path:
    """Generate disjoint scene groups with expert-plus-exploration trajectories.

    The privileged generator knows target coordinates; the exported learner
    allowlist contains no target, rewards, success, or hidden-state arrays.
    """
    output_dir = Path(output_dir)
    if type(episodes) is not int or episodes < 6:
        raise ValueError("at least six episodes required for nonempty train/dev/test")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("fixture output directory must be new or empty")
    environment = CueReachEnv(horizon=horizon, image_size=image_size, cue_steps=cue_steps)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_end = max(2, int(0.6 * episodes))
    dev_end = min(episodes - 1, max(train_end + 1, int(0.8 * episodes)))
    records = []
    for index in range(episodes):
        episode_seed = int(seed) + index * 104729
        rng = np.random.default_rng(episode_seed + 17)
        obs = environment.reset(episode_seed)
        rgbs, proprios, timestamps = [obs["rgb"]], [obs["proprio"]], [obs["timestamp"]]
        actions, terminated, truncated = [], [], []
        for _ in range(horizon):
            expert = (environment._target - obs["proprio"]) / environment.action_scale
            # Some independent interventions prevent constant expert actions.
            action = rng.uniform(-1.0, 1.0, size=2) if rng.random() < 0.2 else expert + rng.normal(0, 0.12, size=2)
            action = np.clip(action, -1.0, 1.0).astype(np.float32)
            next_obs, _, term, trunc, _ = environment.step(action)
            actions.append(action)
            terminated.append(term)
            truncated.append(trunc)
            rgbs.append(next_obs["rgb"])
            proprios.append(next_obs["proprio"])
            timestamps.append(next_obs["timestamp"])
            obs = next_obs
        name = f"episode_{index:06d}.npz"
        path = output_dir / name
        with path.open("xb") as handle:
            np.savez_compressed(handle, rgb=np.asarray(rgbs, dtype=np.uint8), proprio=np.asarray(proprios, dtype=np.float32), actions=np.asarray(actions, dtype=np.float32), timestamps=np.asarray(timestamps, dtype=np.float64), terminated=np.asarray(terminated, dtype=np.bool_), truncated=np.asarray(truncated, dtype=np.bool_))
        split = "train" if index < train_end else "dev" if index < dev_end else "test"
        records.append({"path": name, "sha256": file_sha256(path), "episode_id": f"cue_reach_{episode_seed}", "group_id": f"scene_seed_{episode_seed}", "split": split, "length": horizon, "seed": episode_seed})
    manifest = {"schema_version": SCHEMA_VERSION, "dataset_id": f"cue-reach-v1-seed{seed}-n{episodes}-t{horizon}", "source_url": "local://aistheion/src/aistheion/fixtures.py", "source_revision": "cue-reach-engineering-v1", "license": "Local engineering fixture; no third-party dataset content", "evidence_tier": "engineering_fixture", "generator": {"seed": seed, "episodes": episodes, "horizon": horizon, "image_size": image_size, "cue_steps": cue_steps, "action_scale": environment.action_scale, "dt_seconds": environment.dt, "policy": "privileged target controller plus 20 percent random interventions and Gaussian action noise", "termination": "fixed horizon truncation; success does not terminate", "split_unit": "independent scene seed, assigned before windowing"}, "evidence_limit": "Correctness and throughput fixture only. Not scientific robotics, generalization, or final-scale evidence.", "episodes": records}
    manifest["generator_source_sha256"] = file_sha256(Path(__file__))
    manifest["dataset_id"] += f"-image{image_size}-cue{cue_steps}"
    result = write_manifest(output_dir / "manifest.json", manifest)
    audit = audit_manifest(result)
    if not audit["valid"]:
        raise RuntimeError("generated fixture failed audit: " + "; ".join(audit["errors"]))
    return result
