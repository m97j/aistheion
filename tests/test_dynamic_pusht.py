"""Unit tests use a fake backend; native capability is tested by registered runs."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
from test_pusht_env import FakePushT
from aistheion.environments.pusht import PushTAdapter
from aistheion.environments.dynamic_pusht import (
    DynamicPushTEpisode,InitialMotion,probe_cases,probe_command,probe_scene,validate_contract)


class FakeDynamic(FakePushT):
    def _get_obs(self):
        return self.state.copy()

    def reset(self,seed,options):
        raw,info=super().reset(seed,options)
        self.space=SimpleNamespace(damping=0.,gravity=(0.,0.))
        self.block=SimpleNamespace(velocity=(0.,0.),angular_velocity=0.,angle=float(self.state[4]),
            force=(0.,0.),torque=0.,center_of_gravity=(0.,45.),mass=1.,moment=10.,
            local_to_world=lambda x:tuple(self.state[2:4]+np.array(x)))
        return raw,info

def make():
    return DynamicPushTEpisode(PushTAdapter(FakeDynamic(),resolution=8))

def reset(env,motion,identity="one",access="evaluator_only"):
    return env.reset(seed=123,episode_id=identity,state=np.array([60,60,256,200,0,0,0]),
                     goal_state=np.array([20,20,350,200,0,0,0]),motion=motion,access=access)


@pytest.mark.parametrize("motion",[InitialMotion(),InitialMotion((40,0),0,1),InitialMotion((0,0),-.4,1)])
def test_reset_assigns_only_hidden_fields_and_does_not_advance_clock(motion):
    env=make();actor,goal=reset(env,motion)
    np.testing.assert_array_equal(actor.proprio,[60,60,0,0])
    assert actor.step_id==0 and actor.timestamp==0
    assert set(vars(actor))=={"rgb","proprio","timestamp","step_id","episode_id"}
    assert not actor.rgb.flags.writeable and not actor.proprio.flags.writeable
    assert env.reset_receipt["full_reset"] and not env.reset_receipt["snapshot_restore"]
    assert env.reset_receipt["before"]["space_damping"]==0
    assert env.reset_receipt["after"]["block_velocity"]==list(motion.block_velocity)
    assert env.reset_receipt["after"]["block_angular_velocity"]==motion.block_angular_velocity
    assert env.reset_receipt["after"]["space_damping"]==motion.damping
    assert env.reset_receipt["additional_initialization_physics_steps"]==0


def test_new_episode_uses_fresh_space_and_clears_previous_motion():
    env=make();reset(env,InitialMotion((40,0),.4,1))
    old=env.base.env.space
    env.step([.1,0])
    reset(env,InitialMotion(),"two")
    assert env.base.env.space is not old
    assert env.actor.step_id==0
    assert env.evaluator_state(access="evaluator_only")["block_velocity"]==[0,0]


@pytest.mark.parametrize("access",["actor",None,""])
def test_evaluator_contract_is_explicit(access):
    env=make()
    with pytest.raises(ValueError):reset(env,InitialMotion(),access=access)
    with pytest.raises(ValueError):env.evaluator_state(access=access)


@pytest.mark.parametrize("velocity,omega,damping",[
    ((41,0),0,1),((0,0),.5,1),((0,0),0,.5),((float("nan"),0),0,1),
    ((0,0),float("inf"),1),((0,0),0,-1),((0,),0,1),(4,0,1),(("0","0"),0,1)])
def test_invalid_motion_rejected_before_reset(velocity,omega,damping):
    env=make()
    with pytest.raises(ValueError):reset(env,InitialMotion(velocity,omega,damping))
    assert env.base.actor is None


def test_telemetry_is_detached_and_not_a_snapshot():
    env=make();reset(env,InitialMotion((40,0),0,1))
    state=env.evaluator_state(access="evaluator_only")
    state["block_velocity"][0]=-100
    assert env.evaluator_state(access="evaluator_only")["block_velocity"]==[40,0]
    assert env.contract["snapshot_restore"] is False


@pytest.mark.parametrize("tick",range(13))
def test_probe_observation_window_without_mutating_rgb(tick):
    rgb=np.full((3,96,96),123,np.uint8)
    out=probe_scene(rgb,tick)
    assert np.all(out==(0 if 3<=tick<7 else 123))
    out.fill(2);assert np.all(rgb==123)


def test_command_program_is_fixed_and_initial_prefix_does_not_act():
    a=np.stack([probe_command(t) for t in range(12)])
    assert np.count_nonzero(a)==2
    assert np.all(a[:8]==0)
    np.testing.assert_array_equal(a[8:10,0],np.full(2,.1,np.float32))


@pytest.mark.parametrize("tick",[-1,12,True,1.5])
def test_invalid_control_tick(tick):
    with pytest.raises(ValueError):probe_command(tick)


def test_new_probe_bank_is_balanced_and_independently_copied():
    a=probe_cases()
    assert len(a)==10 and len({x["case_id"] for x in a})==10
    assert all(x["role"]=="engineering" for x in a)
    assert len({tuple(x["state"]) for x in a})==1
    a[0]["state"][0]=999
    assert probe_cases()[0]["state"][0]==60


@pytest.mark.parametrize("key",["cases","budget","horizon","blackout","controller_evaluation","scientific_admission"])
def test_registered_contract_drift_rejected(key):
    c=json.loads((Path(__file__).resolve().parents[1]/"configs/evaluation/dynamic_state_v1.json").read_text(encoding="utf-8"))
    validate_contract(c);c[key]=None
    with pytest.raises(ValueError):validate_contract(c)
