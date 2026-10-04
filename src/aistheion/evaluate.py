"""Actual closed-loop fixture evaluation, explicitly engineering evidence."""
import time
import numpy as np
import torch
from .engine import sync


def evaluate_fixture(model, seeds, *, horizon=32, context_length=16, intervention="none", device="cpu"):
    from .fixtures import CueReachEnv
    if intervention not in {"none", "memory_reset", "zero_past_actions"}:
        raise ValueError("unknown intervention")
    model.eval()
    rows = []
    for seed in seeds:
        env = CueReachEnv(horizon=horizon, image_size=model.config.image_size)
        obs = env.reset(seed=seed)
        history, actions, rewards = [obs], [], []
        latency = []
        terminated, truncated, info = False, False, {}
        with torch.no_grad():
            for _ in range(horizon):
                start_index = max(0, len(history)-context_length)
                if intervention == "memory_reset":
                    start_index = len(history)-1
                observed = history[start_index:]
                rgb = torch.from_numpy(np.stack([o["rgb"] for o in observed])).float().unsqueeze(0).to(device) / 255
                prop = torch.from_numpy(np.stack([o["proprio"] for o in observed])).float().unsqueeze(0).to(device)
                # Window contract resets previous action at its first observation,
                # exactly as training. Prefix before window is never smuggled in.
                prev = [np.zeros(model.config.action_dim, dtype=np.float32)]
                prev += actions[start_index:len(history)-1]
                pa = torch.from_numpy(np.stack(prev)).float().unsqueeze(0).to(device)
                if intervention == "zero_past_actions":
                    pa.zero_()
                sync(device)
                begin = time.perf_counter()
                _, policy, _ = model.observe(rgb, prop, pa)
                sync(device)
                latency.append(time.perf_counter()-begin)
                action = policy[0, -1].cpu().numpy()
                obs, reward, terminated, truncated, info = env.step(action)
                actions.append(action)
                rewards.append(float(reward))
                history.append(obs)
                if terminated or truncated:
                    break
        rows.append({"seed": seed, "steps": len(actions), "return": sum(rewards),
                     "success": bool(info.get("success", False)), "terminated": bool(terminated),
                     "truncated": bool(truncated), "mean_policy_seconds": float(np.mean(latency)),
                     "actions": [a.tolist() for a in actions]})
    return {"evidence_tier": "engineering_fixture", "scientific_conclusion": "none",
            "environment": "CueReachEnv", "intervention": intervention,
            "context_length": context_length, "episodes": rows,
            "success_rate": float(np.mean([r["success"] for r in rows])),
            "mean_return": float(np.mean([r["return"] for r in rows]))}

