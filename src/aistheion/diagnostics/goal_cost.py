"""Evaluator-only image interventions and paired goal-cost decomposition.

A goal matched to the realized future agent is an oracle diagnostic. It must not
be passed to a deployed planner or reported as an equally informed policy.
"""
from __future__ import annotations
import numpy as np
import torch


class StaticStateRenderer:
    """Render explicit poses without physics or mutation of the rollout adapter.

    Use a dedicated adapter with the same registered seed/background/geometry.
    Overlapping shapes are allowed for factorial diagnostics and are flagged.
    """
    def __init__(self,adapter):
        self.adapter=adapter

    def render(self,state):
        state=np.asarray(state,dtype=np.float64)
        if state.shape!=(7,) or not np.isfinite(state).all():
            raise ValueError("finite evaluator state of width seven required")
        env=self.adapter.env
        env.agent.position=state[:2].tolist()
        env.agent.velocity=state[-2:].tolist()
        env.block.angle=float(state[4])
        env.block.position=state[2:4].tolist()
        env.block.velocity=(0,0);env.block.angular_velocity=0
        for body in (env.agent,env.block):
            for shape in body.shapes:shape.cache_bb()
        radius=max(shape.radius for shape in env.agent.shapes)
        clearance=min(shape.point_query(state[:2].tolist()).distance for shape in env.block.shapes)-radius
        rgb=np.ascontiguousarray(env.render().transpose(2,0,1))
        actual=np.asarray(env._get_obs())
        if np.max(abs(actual[:4]-state[:4]))>1e-9:
            raise ValueError("static intervention changed the specified positions")
        return rgb,{"agent_block_clearance":float(clearance),
                    "penetration_gt1":bool(clearance < -1),
                    "physics_steps":0}


def factorial_states(actual,goal):
    actual=np.asarray(actual,dtype=np.float64);goal=np.asarray(goal,dtype=np.float64)
    if actual.shape!=(7,) or goal.shape!=(7,) or not np.isfinite([actual,goal]).all():
        raise ValueError("finite actual and goal evaluator states required")
    matched=goal.copy();matched[:2]=actual[:2];matched[-2:]=actual[-2:]
    fixed=actual.copy();fixed[:2]=goal[:2];fixed[-2:]=goal[-2:]
    return matched,fixed


def factor_costs(actual,fixed_agent,matched_goal,original_goal):
    """Four encoded images; report signed interactions without additive claims."""
    shapes=[z.shape for z in (actual,fixed_agent,matched_goal)]
    if len(set(shapes))!=1 or actual.ndim!=2 or original_goal.shape not in (actual.shape,(1,actual.shape[1])):
        raise ValueError("paired [candidate,latent] features required")
    if not all(torch.isfinite(x).all() for x in (actual,fixed_agent,matched_goal,original_goal)):
        raise ValueError("finite features required")
    block=fixed_agent-original_goal
    agent=matched_goal-original_goal
    interaction=actual-fixed_agent-matched_goal+original_goal
    mse=lambda x:x.square().mean(-1)
    full=mse(actual-original_goal)
    return {"original_goal":full,"agent_matched_goal":mse(actual-matched_goal),
            "agent_fixed_scene":mse(block),"agent_only":mse(agent),
            "interaction":mse(interaction),"signed_agent_effect":full-mse(block),
            "decomposition_error":(actual-original_goal-block-agent-interaction).abs().max(-1).values}
