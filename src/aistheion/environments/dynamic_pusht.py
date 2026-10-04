"""Separate reset-time dynamic-state contract over the pinned native backend.

Velocity and damping intervention occurs only after a complete native reset
and its settling, before control tick zero. This is not snapshot restoration.
The original PushT adapter and upstream package are unchanged.
"""
from dataclasses import dataclass
import numpy as np
from .pusht import make_pusht, array_hash


@dataclass(frozen=True)
class InitialMotion:
    block_velocity: tuple[float, float] = (0., 0.)
    block_angular_velocity: float = 0.
    damping: float = 0.

    def validate(self):
        velocity = np.asarray(self.block_velocity)
        scalars = np.asarray([self.block_angular_velocity, self.damping])
        if velocity.shape != (2,) or scalars.shape != (2,) or velocity.dtype.kind not in "fiu" or scalars.dtype.kind not in "fiu":
            raise ValueError("finite numeric motion fields required")
        values = np.concatenate((velocity, scalars))
        if not np.isfinite(values).all():
            raise ValueError("finite numeric motion fields required")
        if np.max(abs(values[:2])) > 40 or abs(values[2]) > .4 or values[3] not in (0., 1.):
            raise ValueError("outside the registered dynamic probe range")
        return self


class DynamicPushTEpisode:
    """Composition wrapper; privileged physics stays outside ActorObservation."""
    def __init__(self, base):
        self.base = base
        self.reset_receipt = None

    @property
    def actor(self):
        return self.base.actor

    @property
    def ended(self):
        return self.base.ended

    @property
    def contract(self):
        return dict(self.base.contract, contract_id="swm-pusht-dynamic-init-v1",
                    initialization="full native reset, then explicit motion/force/damping before tick zero",
                    block_velocity_units="canvas_coordinate/s",
                    block_angular_velocity_units="radian/s",
                    damping_scope="whole space; explicit environment condition, not an actor treatment",
                    snapshot_restore=False, scientific_admission=False)

    def evaluator_state(self, *, access):
        if access != "evaluator_only":
            raise ValueError("physics telemetry is evaluator-only")
        native = self.base.env
        block = native.block
        state = dict(state7=np.asarray(native._get_obs(),dtype=np.float64).tolist(),
                     block_velocity=list(block.velocity),
                     block_angular_velocity=float(block.angular_velocity),
                     block_angle_unwrapped=float(block.angle),
                     block_com_world=list(block.local_to_world(block.center_of_gravity)),
                     block_force=list(block.force), block_torque=float(block.torque),
                     space_damping=float(native.space.damping),
                     gravity=list(native.space.gravity),
                     block_mass=float(block.mass), block_moment=float(block.moment))
        flat = [*state["state7"], *state["block_velocity"], state["block_angular_velocity"],
                state["block_angle_unwrapped"], *state["block_com_world"], *state["block_force"],
                state["block_torque"], state["space_damping"], *state["gravity"],
                state["block_mass"], state["block_moment"]]
        if not np.isfinite(flat).all():
            raise ValueError("nonfinite dynamic telemetry")
        return state

    def reset(self, *, seed, episode_id, state, goal_state, motion, access):
        if access != "evaluator_only" or not isinstance(motion, InitialMotion):
            raise ValueError("explicit evaluator initialization contract required")
        motion.validate()
        actor, goal = self.base.reset(seed=seed,episode_id=episode_id,
                                      options={"state":state,"goal_state":goal_state})
        try:
            before = self.evaluator_state(access=access)
            native = self.base.env
            native.space.damping = motion.damping
            native.block.velocity = tuple(motion.block_velocity)
            native.block.angular_velocity = motion.block_angular_velocity
            native.block.force = (0.,0.)
            native.block.torque = 0.
            raw = np.asarray(native._get_obs())
            refreshed = self.base._observation({"proprio":raw[[0,1,5,6]]},episode_id,0)
            if not np.array_equal(actor.proprio,refreshed.proprio) or not np.array_equal(actor.rgb,refreshed.rgb):
                raise ValueError("motion-only initialization changed visible tick-zero packet")
            self.base.actor = refreshed
            after = self.evaluator_state(access=access)
            np.testing.assert_array_equal(after["state7"],before["state7"])
            np.testing.assert_array_equal(after["block_velocity"],motion.block_velocity)
            if after["block_angular_velocity"] != motion.block_angular_velocity or after["space_damping"] != motion.damping:
                raise ValueError("initial physics assignment did not take effect")
            self.reset_receipt = dict(before=before,after=after,
                                      rgb_hash=array_hash(refreshed.rgb),
                                      goal_hash=array_hash(goal.rgb),
                                      control_time=0.,additional_initialization_physics_steps=0,
                                      full_reset=True,snapshot_restore=False)
            return refreshed,goal
        except Exception:
            self.base.ended = True
            raise

    def step(self, command):
        return self.base.step(command)

    def close(self):
        self.base.close()


def make_dynamic_pusht(**kwargs):
    return DynamicPushTEpisode(make_pusht(**kwargs))


def probe_cases():
    """New engineering namespace, with shared pose and no outcome filtering."""
    motions=(("stationary",(0.,0.),0.),("right",(40.,0.),0.),
             ("left",(-40.,0.),0.),("ccw",(0.,0.),.4),("cw",(0.,0.),-.4))
    return [dict(case_id=f"dynamic-state-73-engineering-d{int(d)}-{name}",
                 family_id="dynamic-state-73-engineering-shared-pose",
                 role="engineering",name=name,seed=730100,
                 state=[60.,60.,256.,200.,0.,0.,0.],
                 goal_state=[20.,20.,350.,200.,0.,0.,0.],
                 block_velocity=list(v),block_angular_velocity=w,damping=d)
            for d in (0.,1.) for name,v,w in motions]


def probe_command(tick):
    if type(tick) is not int or not 0<=tick<12:raise ValueError("invalid probe tick")
    # A fixed, remote-agent pulse checks commands without contacting the block.
    return np.array([.1 if tick in (8,9) else 0.,0.],dtype=np.float32)


def probe_scene(rgb,tick):
    a=np.asarray(rgb)
    if a.shape!=(3,96,96) or a.dtype!=np.uint8 or type(tick) is not int or not 0<=tick<=12:
        raise ValueError("invalid observation")
    out=a.copy()
    if 3<=tick<7:out.fill(0)
    return out


def validate_contract(c):
    expected=dict(unit="T73",horizon=12,resolution=96,blackout=[3,7],cases=probe_cases(),
                  budget=dict(native_attempts=600,phase_seconds=300,complete_runs=2,
                              full_resets=40,gpu_hours=0,training_updates=0),
                  scientific_admission=False,controller_evaluation=False)
    for key,value in expected.items():
        if c.get(key)!=value:raise ValueError("dynamic probe contract changed: "+key)
    return c
