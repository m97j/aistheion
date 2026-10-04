"""Bounded independent CEM baseline; caller supplies an allowed goal image.

This consumes learned action-conditioned predictions, not private simulator state.
It is implemented and unit tested; benchmark control quality is unverified.
"""
import torch


@torch.no_grad()
def cem_plan(model, belief, goal_rgb, *, horizon=4, candidates=32, elites=8,
             iterations=3, seed=0, action_penalty=.001):
    if belief.shape[0] != 1 or not 1 <= elites <= candidates or min(horizon,iterations)<=0:
        raise ValueError("CEM expects one belief and positive valid search settings")
    device=belief.device
    generator=torch.Generator(device=device).manual_seed(seed)
    shape=(horizon,model.config.action_dim)
    mean=torch.zeros(shape,device=device)
    std=torch.ones_like(mean)
    for _ in range(iterations):
        actions=(mean+std*torch.randn((candidates,*shape),device=device,generator=generator)).clamp(-1,1)
        predictions=model.imagine(belief.expand(candidates,-1),actions)["rgb"][:,-1]
        cost=(predictions-goal_rgb).square().flatten(1).mean(1)+action_penalty*actions.square().mean((1,2))
        if not torch.isfinite(cost).all():
            raise FloatingPointError("CEM cost is nonfinite")
        chosen=actions[cost.topk(elites,largest=False).indices]
        mean=chosen.mean(0)
        std=chosen.std(0,unbiased=False).clamp_min(.05)
    return mean.clamp(-1,1)

