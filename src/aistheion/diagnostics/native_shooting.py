"""Bounded native shooting utilities, not a learned or online policy.

Four body-frame command pulses include signed withdrawal/braking attempts.
All proposal selection uses privileged full-horizon native costs.
"""
import numpy as np
from .contact_action_bank import contact_cases, rotation

PHASES = ((2,6),(6,12),(12,18),(18,24))


def contract():
    return dict(unit="T76", cases=contact_cases(), horizon=24, resolution=96,
        blackout=[3,7], fork_tick=2, phases=[list(p) for p in PHASES],
        parameters="four signed body-frame command vectors; world components clipped to +/-0.4",
        iterations=4, population=32, elites=8, parameter_bound=.4,
        initial_mean=[[0.,.14],[0.,.08],[0.,.02],[0.,0.]],
        initial_std=.10, minimum_std=.015,
        sampling="NumPy PCG64; seed 760100+10*anchor+(kind==rotation); same seed for paired signs",
        incumbent_slot=0, antithetic_sampling=False,
        references="all seven original T75 feedback programs; same cases/physics/goals",
        objective="unchanged T75 endpoint sqrt(d^2+(45*wrapped_angle)^2)",
        criteria=dict(distance=20., angle=float(np.pi/9), relative_hold_improvement=.2,
                      required_competent_cases=8),
        budget=dict(native_attempts=52224, full_resets=2176, complete_runs=2,
                    phase_seconds=1200, gpu_hours=0, training_updates=0),
        scientific_admission=False, deployable_baseline=False)


def validate_contract(c):
    if c != contract():raise ValueError("native shooting contract changed")
    return c


def expand(parameters, angle):
    p=np.asarray(parameters)
    if p.shape!=(4,2) or p.dtype.kind not in "fiu" or not np.isfinite(p).all() or np.max(abs(p))>.4:
        raise ValueError("finite bounded four-phase parameters required")
    if not np.isfinite(angle):raise ValueError("finite reference angle required")
    commands=np.zeros((24,2),np.float32)
    for vec,(start,end) in zip(p,PHASES):
        commands[start:end]=np.clip(rotation(angle)@vec,-.4,.4).astype(np.float32)
    return commands


def candidates(rng, mean, std, incumbent=None):
    mean=np.asarray(mean);std=np.asarray(std)
    if mean.shape!=(4,2) or std.shape!=(4,2) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):
        raise ValueError("finite four-phase distribution required")
    p=np.clip(rng.normal(mean,std,size=(32,4,2)),-.4,.4)
    p[0]=mean if incumbent is None else incumbent
    return p


def update(population, costs):
    p=np.asarray(population);x=np.asarray(costs)
    if p.shape!=(32,4,2) or x.shape!=(32,) or not np.isfinite(p).all() or not np.isfinite(x).all():
        raise ValueError("complete finite population and scores required")
    order=np.argsort(x,kind="stable")
    elites=p[order[:8]]
    return elites.mean(axis=0),np.maximum(elites.std(axis=0),.015),int(order[0])


def seed(case):
    return 760100+10*case["anchor"]+int(case["kind"]=="rotation")
