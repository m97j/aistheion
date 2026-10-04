"""Sensor-only rollout integration and falsifiable physical replay evidence."""
from copy import deepcopy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aistheion.environments.po_audit import POAuditContract
from aistheion.environments.po_policy import run_policy_episode
from aistheion.environments.po_visibility import SceneBlackoutContract
from aistheion.environments.pusht import array_hash


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/validate_scene_visibility.py"
SPEC = importlib.util.spec_from_file_location("scene_visibility_workflow_test", SCRIPT)
workflow = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(workflow)


class RecordingActor:
    """Record the literal permitted call surface without reading audit state."""
    def reset(self):
        self.calls = []
        self.clears = 0

    def clear_memory(self):
        self.clears += 1

    def observe(self, rgb, proprio, previous_action, **kwargs):
        assert set(kwargs) == {"step_id"}
        self.calls.append((rgb.copy(), np.array(proprio, copy=True),
                           np.array(previous_action, copy=True), kwargs["step_id"]))
        return np.array([.7, -.4], dtype=np.float32)


@pytest.mark.parametrize("tick,hidden", [(3, False), (4, True), (5, True), (6, False)])
def test_wrapper_changes_only_scheduled_scene_and_keeps_audit_outside_actor(tick, hidden):
    actor = RecordingActor()
    wrapper = workflow.RecordedScenePolicy(actor, SceneBlackoutContract(
        windows=((4, 6),), decision_tick=4, horizon=7))
    rgb = np.arange(3 * 288 * 224, dtype=np.uint32).reshape(3, 288, 224).astype(np.uint8)
    proprio = np.array([13., -8., 1.3, -.2], dtype=np.float32)
    previous = np.array([.25, -.125], dtype=np.float64)
    originals = [value.copy() for value in (rgb, proprio, previous)]
    command = wrapper.observe(rgb, proprio, previous, step_id=tick)
    seen_rgb, seen_prop, seen_previous, seen_tick = actor.calls[0]
    np.testing.assert_array_equal(command, np.array([.7, -.4], dtype=np.float32))
    np.testing.assert_array_equal(seen_prop, proprio)
    np.testing.assert_array_equal(seen_previous, previous)
    assert seen_prop.dtype == proprio.dtype and seen_previous.dtype == previous.dtype
    assert seen_tick == tick
    np.testing.assert_array_equal(seen_rgb[:, :64], rgb[:, :64])
    np.testing.assert_array_equal(seen_rgb[:, 64:], np.zeros_like(rgb[:, 64:]) if hidden else rgb[:, 64:])
    for current, original in zip((rgb, proprio, previous), originals):
        np.testing.assert_array_equal(current, original)
    record = wrapper.observations[0]
    assert record["actor_rgb_sha256"] == array_hash(seen_rgb)
    assert record["proprio_sha256"] == array_hash(seen_prop)
    assert record["previous_action_sha256"] == array_hash(seen_previous)
    assert record["audit"]["evaluator_only"] is True
    assert record["audit"]["scene_visible"] is not hidden
    wrapper.clear_memory()
    assert actor.clears == 1 and len(wrapper.observations) == 1
    wrapper.reset()
    assert not wrapper.observations and not actor.calls


def test_wrapper_rejects_evaluator_fields_as_actor_inputs():
    wrapper = workflow.RecordedScenePolicy(RecordingActor(), SceneBlackoutContract())
    with pytest.raises(TypeError):
        wrapper.observe(np.zeros((3, 288, 224), dtype=np.uint8), np.zeros(4), np.zeros(2),
                        step_id=0, scene_visible=True, required_target=1)


@pytest.mark.parametrize("sensor", ["rgb", "proprio", "previous"])
def test_mutating_actor_is_rejected_without_changing_external_sensors(sensor):
    class MutatingActor(RecordingActor):
        def observe(self, rgb, proprio, previous_action, **kwargs):
            values = {"rgb": rgb, "proprio": proprio, "previous": previous_action}
            values[sensor].flat[0] = 23
            return super().observe(rgb, proprio, previous_action, **kwargs)

    rgb = np.full((3, 288, 224), 7, dtype=np.uint8)
    proprio, previous = np.zeros(4), np.zeros(2)
    wrapper = workflow.RecordedScenePolicy(MutatingActor(), SceneBlackoutContract())
    with pytest.raises(ValueError, match="policy mutated"):
        wrapper.observe(rgb, proprio, previous, step_id=0)
    np.testing.assert_array_equal(rgb, np.full_like(rgb, 7))
    np.testing.assert_array_equal(proprio, np.zeros(4))
    np.testing.assert_array_equal(previous, np.zeros(2))
    assert wrapper.observations == []


def test_wrapper_uses_declared_cue_geometry_for_portable_sensor_contract():
    contract = SceneBlackoutContract(windows=((2, 3),), decision_tick=2, horizon=3,
        cue_strip_height=2, scene_height=3, width=4)
    actor = RecordingActor()
    wrapper = workflow.RecordedScenePolicy(actor, contract)
    rgb = np.full(contract.image_shape, 71, dtype=np.uint8)
    wrapper.observe(rgb, np.zeros(4), np.zeros(2), step_id=2)
    seen = actor.calls[0][0]
    np.testing.assert_array_equal(seen[:, :2], rgb[:, :2])
    assert np.all(seen[:, 2:] == 0)
    assert wrapper.observations[0]["cue_strip_sha256"] == array_hash(rgb[:, :2])
    assert wrapper.observations[0]["scene_zero"] is True


def trace_fixture():
    return {"records": [{
        "native_transition": {"episode_id": "first-run", "control_tick": 18,
            "applied_command": [.2, -.1], "reward": .13, "terminated": False,
            "truncated": False, "rgb_sha256": "frame-a", "timestamp": 1.8},
        "native_evaluator": {"episode_id": "first-run", "step_id": 19,
            "state": [1., 2., 3., 4., 5., 6., 7.], "native_success": False},
        "task_evaluator": {"success": False, "failure": False, "control_tick": 19},
    }]}


@pytest.mark.parametrize("section,key,value", [
    ("native_transition", "control_tick", 17),
    ("native_transition", "applied_command", [.2, .1]),
    ("native_transition", "reward", .14),
    ("native_transition", "terminated", True),
    ("native_transition", "truncated", True),
    ("native_transition", "rgb_sha256", "different-frame"),
    ("native_transition", "timestamp", 1.9),
    ("native_evaluator", "step_id", 18),
    ("native_evaluator", "state", [1., 2., 3., 4., 5., 6., 8.]),
    ("native_evaluator", "native_success", True),
    ("task_evaluator", "success", True),
])
def test_physical_signature_detects_changes_beyond_final_success(section, key, value):
    first = trace_fixture()
    changed = deepcopy(first)
    changed["records"][0][section][key] = value
    assert workflow.trace_signature(first) != workflow.trace_signature(changed)


def test_physical_signature_ignores_only_run_identifiers_and_preserves_order():
    first = trace_fixture()
    renamed = deepcopy(first)
    for section in ("native_transition", "native_evaluator"):
        renamed["records"][0][section]["episode_id"] = "fresh-process-run"
    assert workflow.trace_signature(first) == workflow.trace_signature(renamed)
    later = deepcopy(first["records"][0])
    later["native_evaluator"]["step_id"] = 20
    first["records"].append(later)
    assert workflow.trace_signature(first) != workflow.trace_signature({"records": list(reversed(first["records"]))})


def test_real_native_observation_references_preserve_ticks_across_distinct_episode_ids():
    first = trace_fixture()
    trace = first["records"][0]["native_transition"]
    trace.update(observation_id="first-run:18", next_observation_id="first-run:19",
                 final_observation_id=None, next_reset_observation_id=None)
    renamed = deepcopy(first)
    row = renamed["records"][0]
    row["native_transition"].update(episode_id="second-run", observation_id="second-run:18",
                                    next_observation_id="second-run:19")
    row["native_evaluator"]["episode_id"] = "second-run"
    assert workflow.trace_signature(first) == workflow.trace_signature(renamed)
    row["native_transition"]["next_observation_id"] = "second-run:20"
    assert workflow.trace_signature(first) != workflow.trace_signature(renamed)
    row["native_transition"]["next_observation_id"] = "unrelated-run:19"
    with pytest.raises(ValueError, match="crosses"):
        workflow.trace_signature(renamed)


def replay_fixture():
    return [{"descriptor_sha256": "descriptor", "visibility_name": "blackout",
        "visibility_contract": SceneBlackoutContract(windows=((4, 6),),
            decision_tick=4, horizon=7).to_dict(),
        "actor_observations": [{"tick": 4, "input_sha256": "input-rgb",
            "actor_rgb_sha256": "observed-rgb", "proprio_sha256": "observed-proprio",
            "previous_action_sha256": "observed-command", "cue_strip_sha256": "cue",
            "scene_zero": True, "audit": {"evaluator_only": True, "scene_visible": False}}],
        "reset_evidence": {"assignment_invariance_checked": True},
        "physical_signature": "native-physical-evidence", "final": {"success": True}}]


@pytest.mark.parametrize("field,replacement", [
    ("tick", 5), ("input_sha256", "changed"), ("actor_rgb_sha256", "changed"),
    ("proprio_sha256", "changed"), ("previous_action_sha256", "changed"),
    ("cue_strip_sha256", "changed"), ("scene_zero", False),
    ("audit", {"evaluator_only": False, "scene_visible": True}),
])
def test_fresh_process_signature_covers_complete_consumed_sensor_audit(field, replacement):
    first = replay_fixture()
    changed = deepcopy(first)
    changed[0]["actor_observations"][0][field] = replacement
    assert workflow.replay_signature(first, []) != workflow.replay_signature(changed, [])


@pytest.mark.parametrize("field,replacement", [
    ("descriptor_sha256", "other-descriptor"), ("visibility_name", "visible"),
    ("visibility_contract", SceneBlackoutContract().to_dict()),
    ("reset_evidence", {"assignment_invariance_checked": False}),
    ("physical_signature", "other-physical-evidence"), ("final", {"success": False}),
])
def test_fresh_process_signature_covers_reset_visibility_physics_and_task(field, replacement):
    first = replay_fixture()
    changed = deepcopy(first)
    changed[0][field] = replacement
    assert workflow.replay_signature(first, []) != workflow.replay_signature(changed, [])


def test_fresh_process_signature_covers_comparisons_and_actor_order():
    first = replay_fixture()
    later = deepcopy(first[0]["actor_observations"][0])
    later["tick"] = 5
    first[0]["actor_observations"].append(later)
    changed = deepcopy(first)
    changed[0]["actor_observations"].reverse()
    assert workflow.replay_signature(first, []) != workflow.replay_signature(changed, [])
    assert workflow.replay_signature(first, []) != workflow.replay_signature(first, [{"equal": True}])


@pytest.mark.parametrize("tamper", ["none", "status", "physical_record", "actor_record",
    "reset", "comparisons", "stored_signature"])
def test_loaded_comparison_record_is_recomputed_instead_of_trusting_stored_hash(tamper):
    episodes = replay_fixture()
    episodes[0]["records"] = trace_fixture()["records"]
    episodes[0]["physical_signature"] = workflow.trace_signature(episodes[0])
    report = {"status": "passed", "episodes": episodes, "comparisons": []}
    report["replay_signature"] = workflow.replay_signature(episodes, [])
    if tamper == "status":
        report["status"] = "failed"
    elif tamper == "physical_record":
        episodes[0]["records"][0]["native_evaluator"]["state"][0] += 1
    elif tamper == "actor_record":
        episodes[0]["actor_observations"][0]["actor_rgb_sha256"] = "altered-pixels"
    elif tamper == "reset":
        episodes[0]["reset_evidence"]["assignment_invariance_checked"] = False
    elif tamper == "comparisons":
        report["comparisons"].append({"falsified": True})
    elif tamper == "stored_signature":
        report["replay_signature"] = "forged-summary"
    if tamper == "none":
        workflow.validate_replay_record(report)
    else:
        with pytest.raises(ValueError, match="comparison"):
            workflow.validate_replay_record(report)


def test_blackout_applies_to_next_observation_without_shifting_applied_action(monkeypatch):
    import aistheion.environments.po_policy as module

    initial = [50., 50., 200., 200., 0., 0., 0.]
    targets = [[100., 100., 200., 200., 0., 0., 0.],
               [300., 300., 200., 200., 0., 0., 0.]]
    descriptor = dict(required_target=1, side=0, episode_id="episode", record_sha256="record",
        family_id="family", pair_id="pair", split="dev", treatment="retained")
    contract = POAuditContract(cue_windows=((0, 2),), cue_roi=(0, 64, 0, 64),
        decision_tick=4, history_observations=5)

    def prefix(adapter, **kwargs):
        adapter.po_reset_evidence = {"mode": "common_neutral_reset_then_goal_assignment",
                                    "assignment_invariance_checked": True}
        frames = []
        for tick in range(5):
            rgb = np.full((3, 288, 224), 21, dtype=np.uint8)
            rgb[:, :64] = 17 if tick < 2 else 0
            frames.append(SimpleNamespace(actor=dict(rgb=rgb, proprio=np.full(4, tick),
                previous_action=np.zeros(2), step_id=tick)))
        return frames, [{}] * 4

    monkeypatch.setattr(module, "collect_prefix", prefix)

    class Adapter:
        horizon = 7
        ended = False
        step_number = 4

        def step(self, command):
            self.step_number += 1
            final = self.step_number == 7
            return SimpleNamespace(actor=SimpleNamespace(step_id=self.step_number,
                rgb=np.full((3, 224, 224), 30 + self.step_number, dtype=np.uint8),
                proprio=np.full(4, self.step_number)),
                evaluator={"state": targets[1] if final else initial,
                           "privileged_marker": "must-not-enter-actor"},
                trace={"terminated": final, "truncated": False, "native_truncated": False,
                       "applied_command": [.25, -.125]})

    actor = RecordingActor()
    wrapper = workflow.RecordedScenePolicy(actor, SceneBlackoutContract(
        windows=((5, 6),), decision_tick=4, horizon=7))
    result = run_policy_episode(Adapter(), wrapper,
        family=dict(initial_state=initial, targets=targets, prefix_commands=[[0., 0.]] * 4),
        descriptor=descriptor, contract=contract, plan=None,
        cues=(np.zeros((3, 224, 224), dtype=np.uint8),) * 2, free_horizon=3)
    assert result["final"]["success"] and result["free_actions"] == 3
    assert [call[3] for call in actor.calls] == list(range(7))
    # The action at tick 4 produces observation 5; its applied value is input at 5.
    np.testing.assert_array_equal(actor.calls[4][2], [0., 0.])
    for tick in (5, 6):
        np.testing.assert_array_equal(actor.calls[tick][2], [.25, -.125])
        np.testing.assert_array_equal(actor.calls[tick][1], np.full(4, tick))
    assert np.all(actor.calls[4][0][:, 64:] == 21)
    assert np.all(actor.calls[5][0][:, 64:] == 0)
    assert np.all(actor.calls[6][0][:, 64:] == 36)
    assert [row["tick"] for row in wrapper.observations] == list(range(7))
    # A terminal observation is scored by the environment and requires no next action.
    assert 7 not in [call[3] for call in actor.calls]
