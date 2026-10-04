"""No native physics: exercise event, access, accounting and retention boundaries."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from aistheion.environments.early_interception import (
    InterceptionError, NativeBudget, EventMonitor, actor_packet, overlay_goal, command32)
from aistheion.diagnostics.early_interception_audit import retain_references, check_pairs

ROOT=Path(__file__).resolve().parents[1]


def plan():
    return json.loads((ROOT/"configs/evaluation/early_interception_t86_plan_v1.json").read_text())


@pytest.mark.parametrize("tick",[0,2,3,9,10,20])
def test_mask_boundaries_and_no_hidden_fields(tick):
    raw=np.full((3,96,96),91,dtype=np.uint8)
    goal=np.zeros_like(raw)
    packet=actor_packet(raw,[1,2,3,4],[.1,0],goal,tick)
    assert set(packet)=={"masked_rgb","proprio_xy_vxy","previous_applied_action","goal_rgb","step_id","timestamp"}
    assert np.all(packet["masked_rgb"]==(0 if 3<=tick<10 else 91))
    assert raw.max()==91
    packet["proprio_xy_vxy"][0]=99
    assert packet["timestamp"]==tick*.1


@pytest.mark.parametrize("command",[[.4000001,0],[float("nan"),0],[True,False],[0,0,0],["0","1"]])
def test_invalid_action_rejected(command):
    with pytest.raises(InterceptionError):
        command32(command)


def test_float32_endpoint_not_rejected_or_silently_clipped():
    a=np.array([.4,-.4],dtype=np.float32)
    np.testing.assert_array_equal(command32(a),a)
    assert command32([.4,-.4]).dtype==np.float32
    with pytest.raises(InterceptionError):
        command32([float(a[0]),0.])


def test_goal_overlay_is_derived_from_geometry_only():
    rgb=np.zeros((3,96,96),dtype=np.uint8)
    a=overlay_goal(rgb,[256,265],[1,0])
    rows,cols=np.where(a[0]==255)
    assert set(cols)=={41,42,53,54}
    assert set(rows)==set(range(96))
    assert not rgb.any()
    np.testing.assert_array_equal(a,overlay_goal(rgb,[256,265],[1,0]))


def test_first_exit_latches_before_return_and_before_reveal():
    m=EventMonitor([0,0],[1,0],0)
    m.observe(19,[100,0],[40,0],0,0)  # Not in the monitored interval.
    assert m.first_exit is None
    m.observe(20,[0,0],[40,0],0,0)
    m.observe(95,[30,0],[40,0],0,0)
    m.observe(96,[29,0],[0,0],0,0)
    assert m.first_exit["time"]==pytest.approx(.95)
    assert not m.metrics(20)["success"]


def test_endpoint_cannot_erase_lateral_or_rotation_failure():
    m=EventMonitor([0,0],[1,0],0)
    m.observe(20,[0,41],[0,0],.6,0)
    m.observe(200,[0,0],[0,0],0,0)
    assert m.metrics(20)["survived_to_20"]
    assert not m.metrics(20)["success"]


def test_success_inclusive_limits_and_unfinished_episode():
    m=EventMonitor([0,0],[1,0],0)
    m.observe(20,[0,40],[3,4],0,.1)
    assert not m.metrics(3)["success"]
    assert m.metrics(20)["success"]
    with pytest.raises(InterceptionError):
        m.observe(21,[0,0],[float("nan"),0],0,0)


def test_budget_counts_settling_and_reopens(tmp_path):
    p=tmp_path/"budget.json"
    b=NativeBudget(plan(),p,clock=lambda:100)
    b.begin("native_conformance","reset")
    for _ in range(2): b.before_step(.01)
    b.finish()
    b.begin("native_conformance","action")
    for _ in range(10): b.before_step(.01)
    b.finish()
    b=NativeBudget(plan(),p,clock=lambda:101)
    assert b.state["resets"]==1 and b.state["actions"]==1
    assert b.state["reserved_steps"]==b.state["actual_steps"]==12


def test_failure_retains_reservation_and_blocks_resume(tmp_path):
    p=tmp_path/"budget.json";b=NativeBudget(plan(),p)
    b.begin("native_conformance","reset");b.before_step(.01)
    with pytest.raises(InterceptionError): b.finish(False)
    s=json.loads(p.read_text())
    assert s["reserved_steps"]==2 and s["actual_steps"]==1 and s["pending"]["failed"]
    with pytest.raises(InterceptionError): NativeBudget(plan(),p)


def test_stage_cap_cannot_borrow_other_stage_slots(tmp_path):
    q=plan();q["stages"][1]["native_resets_max"]=0
    b=NativeBudget(q,tmp_path/"budget.json")
    with pytest.raises(InterceptionError):b.begin("native_conformance","reset")
    assert b.state["resets"]==0


def test_wall_cap_and_extra_steps_fail_before_physics(tmp_path):
    now=[100.]
    b=NativeBudget(plan(),tmp_path/"budget.json",clock=lambda:now[0])
    b.begin("native_conformance","reset")
    b.before_step(.01);b.before_step(.01)
    with pytest.raises(InterceptionError):b.before_step(.01)
    b.finish()
    now[0]+=2700
    with pytest.raises(InterceptionError):b.begin("native_conformance","action")


def test_required_old_success_blocks_weaker_new_reference():
    old=dict(reference_id="old",verified=True,identity_sha256="same",pair_id="p",
             kind="common",successes=[True,True])
    weak=dict(old,reference_id="new",successes=[False,False])
    out=retain_references("p","same",[True,True],[old,weak],["old","new"])
    assert out["blockers"]==["old"] and not out["finite_screen"]


@pytest.mark.parametrize("change",[{"verified":False},{"identity_sha256":"other"},{"pair_id":"other"}])
def test_unverified_or_incompatible_required_reference_cannot_pass(change):
    ref=dict(reference_id="old",verified=True,identity_sha256="same",pair_id="p",
             kind="common",successes=[False,False]);ref.update(change)
    assert not retain_references("p","same",[True,True],[ref],["old"])["finite_screen"]


def test_missing_reference_or_sign_cannot_pass():
    assert not retain_references("p","same",[True,True],[],["old"])["finite_screen"]
    assert not retain_references("p","same",[True,False],[],[])["finite_screen"]
    with pytest.raises(ValueError):check_pairs([])


def test_new_adapter_ignores_native_goal_ending_and_guards_its_own_end():
    from types import SimpleNamespace
    from aistheion.environments.early_interception import EarlyInterception
    episode=EarlyInterception.__new__(EarlyInterception)
    episode.ended=False;episode.tick=2;episode.episode_id="opaque";episode.stage="native_conformance"
    episode.actions=[];episode.controls=[]
    episode.monitor=SimpleNamespace(first_exit=None)
    raw=dict(state=np.array([1.,2.,256.,220.,0.,0.,0.]),proprio=np.array([1.,2.,0.,0.]))
    observer=SimpleNamespace(substep=0)
    def begin(tick):observer.substep=10
    observer.begin=begin;episode.observer=observer
    native=SimpleNamespace(latest_action=None,_get_obs=lambda:raw["state"])
    def step(action):
        native.latest_action=action
        return raw,-10.,True,False,{}
    native.step=step;episode.native=native
    episode.budget=SimpleNamespace(begin=lambda *args:None,finish=lambda valid:None)
    episode.dynamic=SimpleNamespace(base=SimpleNamespace(_observation=lambda *args:SimpleNamespace(rgb=np.zeros((3,96,96),np.uint8),proprio=raw["proprio"])))
    episode.observations=[]
    def record(*args):episode.observations.append({"step_id":episode.tick})
    episode._record=record
    episode.step([0.,0.])
    assert episode.tick==3 and not episode.ended and episode.controls[0]["native_terminated"]
    episode.ended=True
    with pytest.raises(InterceptionError):episode.step([0.,0.])


def test_atomic_replace_retries_only_identical_io(tmp_path, monkeypatch):
    import errno
    import aistheion.environments.early_interception as module
    path=tmp_path/"state.json";path.write_text('{"old":true}')
    real=module.os.replace;calls=[];delays=[]
    def locked(src,dst):
        calls.append(Path(src).read_bytes())
        if len(calls)<4:raise PermissionError(errno.EACCES,"injected Windows-style sharing denial")
        return real(src,dst)
    monkeypatch.setattr(module.os,"replace",locked)
    assert module.atomic_json_replace(path,{"counter":10},sleep=delays.append)==3
    assert delays==[.02,.04,.08] and len(set(calls))==1
    assert json.loads(path.read_text())=={"counter":10}
    assert not path.with_suffix(".tmp").exists()


def test_permanent_write_failure_preserves_both_states(tmp_path,monkeypatch):
    import errno
    import aistheion.environments.early_interception as module
    path=tmp_path/"state.json";path.write_text('{"counter":1}')
    delays=[]
    def locked(*args):raise PermissionError(errno.EACCES,"persistent denial")
    monkeypatch.setattr(module.os,"replace",locked)
    with pytest.raises(PermissionError):
        module.atomic_json_replace(path,{"counter":2},sleep=delays.append)
    assert len(delays)==5 and sum(delays)==pytest.approx(.62)
    assert json.loads(path.read_text())=={"counter":1}
    assert json.loads(path.with_suffix(".tmp").read_text())=={"counter":2}
    with pytest.raises(InterceptionError):NativeBudget(plan(),path)


def test_unrelated_io_failure_is_not_retried(tmp_path,monkeypatch):
    import errno
    import aistheion.environments.early_interception as module
    def full(*args):raise OSError(errno.ENOSPC,"disk full")
    monkeypatch.setattr(module.os,"replace",full)
    delays=[]
    with pytest.raises(OSError):module.atomic_json_replace(tmp_path/"s.json",{},sleep=delays.append)
    assert not delays


@pytest.mark.parametrize("arguments,code",[( ["--help"],0),( ["register","--unit",str(ROOT/"work/research/unused_registration")],2)])
def test_runner_requires_explicit_local_registration_metadata(arguments,code):
    import subprocess,sys
    result=subprocess.run([sys.executable,str(ROOT/"scripts/run_early_interception.py"),*arguments],capture_output=True,text=True)
    assert result.returncode==code,result.stderr
    if code==2:assert "requires --parent, --label and --registrant" in result.stderr
    assert not (ROOT/"work/research/unused_registration").exists()
