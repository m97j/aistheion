"""Actor information, streaming history and native ending integration checks."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aistheion.environments.po_audit import POAuditContract
from aistheion.environments.po_policy import StreamingPOPolicy, run_policy_episode
from aistheion.models import ModelConfig, AistheionModel


def statistics():
    return {"proprio": {"mean": [3., 7., 0., -2.], "std": [2., 4., 3., 5.]},
            "actions": {"mean": [.1, -.2], "std": [.3, .4]}}


@pytest.mark.parametrize("temporal", ["attention", "gru", "hybrid"])
def test_streaming_actor_matches_full_reset_origin_history(temporal):
    torch.manual_seed(321)
    torch.set_num_threads(1)
    config = ModelConfig(image_size=8, patch_size=4, width=16, heads=2,
        spatial_layers=1, temporal_layers=2, temporal=temporal,
        vision_pool="mean", proprio_dim=4)
    model = AistheionModel(config).eval()
    policy = StreamingPOPolicy(model, normalization=statistics(), normalize_proprio=True)
    rng = np.random.default_rng(219)
    rgb = rng.integers(0, 256, (6, 3, 8, 8), dtype=np.uint8)
    proprio = rng.normal(size=(6, 4)).astype(np.float32)
    previous = rng.uniform(-1, 1, (6, 2)).astype(np.float32)
    previous[0] = 0
    streamed = np.stack([policy.observe(image, prop, action, step_id=tick)
        for tick, (image, prop, action) in enumerate(zip(rgb, proprio, previous))])
    stats = statistics()["proprio"]
    normalized = (proprio - np.asarray(stats["mean"], dtype=np.float32)) / np.asarray(stats["std"], dtype=np.float32)
    with torch.inference_mode():
        _, full, _ = model.observe(torch.tensor(rgb).float().unsqueeze(0) / 255,
            torch.tensor(normalized).unsqueeze(0), torch.tensor(previous).unsqueeze(0))
    np.testing.assert_allclose(streamed, full[0].numpy(), atol=3e-6, rtol=3e-5)
    policy.reset()
    np.testing.assert_allclose(policy.observe(rgb[0], proprio[0], previous[0], step_id=0),
                               streamed[0], atol=1e-7)


class RecorderModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(image_size=8, image_height=16, proprio_dim=4, action_dim=2)
        self.calls = []

    def observe(self, rgb, proprio, previous, caches):
        self.calls.append((rgb.clone(), proprio.clone(), previous.clone(), caches))
        return torch.zeros(1, 1, 2), torch.tensor([[[.5, -.5]]]), len(self.calls)


def test_separate_proprio_normalization_keeps_raw_executed_actions():
    model = RecorderModel()
    policy = StreamingPOPolicy(model, normalization=statistics(), normalize_proprio=True,
                               normalize_actions=False)
    image = np.zeros((3, 16, 8), dtype=np.uint8)
    prop = np.array([5., 11., 3., 3.], dtype=np.float32)
    np.testing.assert_array_equal(policy.observe(image, prop, [0., 0.], step_id=0), [.5, -.5])
    policy.clear_memory()
    policy.observe(image, prop, [.2, -.7], step_id=1)
    np.testing.assert_array_equal(model.calls[0][1].numpy(), np.ones((1, 1, 4)))
    np.testing.assert_array_equal(model.calls[1][2].numpy(), np.array([[[.2, -.7]]], dtype=np.float32))
    assert model.calls[1][3] is None
    assert policy.next_tick == 2


def test_normalized_previous_action_zero_sentinel_is_only_at_episode_reset():
    model = RecorderModel()
    policy = StreamingPOPolicy(model, normalization=statistics(), normalize_actions=True)
    image = np.zeros((3, 16, 8), dtype=np.uint8)
    action = policy.observe(image, np.zeros(4), [0, 0], step_id=0)
    np.testing.assert_allclose(action, [.25, -.4])
    np.testing.assert_array_equal(model.calls[0][2].numpy(), np.zeros((1, 1, 2)))
    policy.clear_memory()
    policy.observe(image, np.zeros(4), [0, 0], step_id=1)
    np.testing.assert_allclose(model.calls[1][2].numpy(), [[[-1 / 3, .5]]])


@pytest.mark.parametrize("defect", ["missing_cue_panel", "skipped_tick", "nonzero_reset_action", "future_label", "nan_proprio"])
def test_actor_rejects_information_and_alignment_contract_violations(defect):
    policy = StreamingPOPolicy(RecorderModel(), normalization=statistics())
    kwargs = {"rgb": np.zeros((3, 16, 8), dtype=np.uint8), "proprio": np.zeros(4),
              "previous_action": np.zeros(2), "step_id": 0}
    if defect == "missing_cue_panel":
        kwargs["rgb"] = np.zeros((3, 8, 8), dtype=np.uint8)
    elif defect == "skipped_tick":
        kwargs["step_id"] = 1
    elif defect == "nonzero_reset_action":
        kwargs["previous_action"][0] = .2
    elif defect == "future_label":
        kwargs["required_target"] = 1
    else:
        kwargs["proprio"][0] = np.nan
    with pytest.raises((TypeError, ValueError)):
        policy.observe(**kwargs)
    assert policy.next_tick == 0


class CueMemoryPolicy:
    """Synthetic information witness, not a trained or physical policy result."""
    def reset(self):
        self.memory = 0
        self.calls = []
        self.memory_clears = 0

    def clear_memory(self):
        self.memory = 0
        self.memory_clears += 1

    def observe(self, rgb, proprio, previous_action, *, step_id):
        self.calls.append((step_id, np.array(previous_action), np.array(rgb)))
        if rgb[0, 0, 0]:
            self.memory = 1
        return np.array([1 if self.memory else -1, 0], dtype=np.float32)


@pytest.mark.parametrize("intervention,success", [("full", True), ("reset_at_decision", False),
    ("current_only", False), ("visible_latest_cue", True), ("visible_cue_at_decision", True)])
def test_native_first_choice_integration_and_history_interventions(monkeypatch, intervention, success):
    import aistheion.environments.po_policy as module
    targets = [[100., 100., 200., 200., 0., 0., 0.],
               [300., 300., 200., 200., 0., 0., 0.]]
    descriptor = dict(required_target=1, side=0, episode_id="episode", record_sha256="record",
                      family_id="family", pair_id="pair", split="dev", treatment="retained")
    family = dict(initial_state=[50., 50., 200., 200., 0., 0., 0.], targets=targets,
                  prefix_commands=[[0., 0.]] * 4)
    contract = POAuditContract(cue_windows=((0, 2),), cue_roi=(0, 64, 0, 64),
                              decision_tick=4, history_observations=5)
    def prefix(adapter, **kwargs):
        assert np.array_equal(kwargs["neutral_goal_state"], module.NEUTRAL_GOAL)
        adapter.po_reset_evidence = {"mode": "common_neutral_reset_then_goal_assignment",
                                    "assignment_invariance_checked": True}
        frames = []
        for tick in range(5):
            rgb = np.zeros((3, 288, 224), dtype=np.uint8)
            if tick < 2:
                rgb[:, :64, :64] = 255
            frames.append(SimpleNamespace(actor=dict(rgb=rgb, proprio=np.zeros(4),
                previous_action=np.zeros(2), step_id=tick)))
        return frames, [{}] * 4
    monkeypatch.setattr(module, "collect_prefix", prefix)
    class Adapter:
        horizon = 5
        ended = False
        def step(self, command):
            selected = int(command[0] > 0)
            return SimpleNamespace(actor=SimpleNamespace(step_id=5),
                evaluator={"state": targets[selected]},
                trace={"terminated": selected == 1, "truncated": selected != 1,
                       "adapter_time_limit": True, "native_truncated": False})
    policy, adapter = CueMemoryPolicy(), Adapter()
    result = run_policy_episode(adapter, policy, family=family, descriptor=descriptor,
        contract=contract, plan=SimpleNamespace(), cues=(np.zeros((3, 224, 224), dtype=np.uint8),
            np.full((3, 224, 224), 255, dtype=np.uint8)), free_horizon=1, intervention=intervention)
    assert result["final"]["success"] is success
    assert result["final"]["failure"] is not success
    assert not result["final"]["truncated"]
    assert [row[0] for row in policy.calls] == list(range(5))
    assert result["policy_observations"] == 5 and adapter.ended


def test_evaluator_deadline_must_match_native_adapter():
    with pytest.raises(ValueError, match="exact deadline"):
        run_policy_episode(SimpleNamespace(horizon=7), CueMemoryPolicy(),
            family={"targets": [[100., 100., 200., 200., 0., 0., 0.],
                                [300., 300., 200., 200., 0., 0., 0.]]},
            descriptor={"required_target": 1}, contract=SimpleNamespace(decision_tick=4),
            plan=None, cues=None, free_horizon=1)


def test_next_actor_input_is_native_applied_command_and_current_render(monkeypatch):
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
        return [SimpleNamespace(actor=dict(rgb=np.zeros((3, 288, 224), dtype=np.uint8),
            proprio=np.zeros(4), previous_action=np.zeros(2), step_id=tick)) for tick in range(5)], [{}] * 4
    monkeypatch.setattr(module, "collect_prefix", prefix)
    class Adapter:
        horizon = 6
        ended = False
        step_number = 4
        def step(self, command):
            self.step_number += 1
            final = self.step_number == 6
            return SimpleNamespace(actor=SimpleNamespace(step_id=self.step_number,
                rgb=np.full((3, 224, 224), 29, dtype=np.uint8), proprio=np.ones(4)),
                evaluator={"state": targets[1] if final else initial},
                trace={"terminated": final, "truncated": False, "native_truncated": False,
                       "applied_command": [.25, -.125]})
    policy = CueMemoryPolicy()
    result = run_policy_episode(Adapter(), policy,
        family=dict(initial_state=initial, targets=targets, prefix_commands=[[0., 0.]] * 4),
        descriptor=descriptor, contract=contract, plan=None,
        cues=(np.zeros((3, 224, 224), dtype=np.uint8),) * 2, free_horizon=2)
    assert result["final"]["success"] and result["free_actions"] == 2
    np.testing.assert_array_equal(policy.calls[-1][1], [.25, -.125])
    assert not policy.calls[-1][2][:, :64].any()
    np.testing.assert_array_equal(policy.calls[-1][2][:, 64:], np.full((3, 224, 224), 29))


def test_visible_cue_at_decision_reshows_the_cue_for_one_window_then_blanks(monkeypatch):
    import aistheion.environments.po_policy as module
    initial = [50., 50., 200., 200., 0., 0., 0.]
    targets = [[100., 100., 200., 200., 0., 0., 0.],
               [300., 300., 200., 200., 0., 0., 0.]]
    descriptor = dict(required_target=1, side=0, episode_id="episode", record_sha256="record",
        family_id="family", pair_id="pair", split="dev", treatment="conflict")
    contract = POAuditContract(cue_windows=((0, 2), (4, 6)), cue_roi=(0, 64, 0, 64),
        decision_tick=8, history_observations=9)
    def prefix(adapter, **kwargs):
        adapter.po_reset_evidence = {"mode": "common_neutral_reset_then_goal_assignment",
                                    "assignment_invariance_checked": True}
        return [SimpleNamespace(actor=dict(rgb=np.zeros((3, 288, 224), dtype=np.uint8),
            proprio=np.zeros(4), previous_action=np.zeros(2), step_id=tick)) for tick in range(9)], [{}] * 8
    monkeypatch.setattr(module, "collect_prefix", prefix)
    class Adapter:
        horizon = 12
        ended = False
        step_number = 8
        def step(self, command):
            self.step_number += 1
            final = self.step_number == 12
            return SimpleNamespace(actor=SimpleNamespace(step_id=self.step_number,
                rgb=np.full((3, 224, 224), 29, dtype=np.uint8), proprio=np.ones(4)),
                evaluator={"state": targets[1] if final else initial},
                trace={"terminated": final, "truncated": False, "native_truncated": False,
                       "applied_command": [.25, -.125]})
    cues = (np.zeros((3, 224, 224), dtype=np.uint8), np.full((3, 224, 224), 255, dtype=np.uint8))
    policy = CueMemoryPolicy()
    result = run_policy_episode(Adapter(), policy,
        family=dict(initial_state=initial, targets=targets, prefix_commands=[[0., 0.]] * 8),
        descriptor=descriptor, contract=contract, plan=None, cues=cues, free_horizon=4,
        intervention="visible_cue_at_decision")
    assert result["final"]["success"] and result["free_actions"] == 4
    panels = [bool(call[2][:, :64, :64].any()) for call in policy.calls]
    assert panels[:8] == [False] * 8  # the scripted prefix frames are given as recorded
    assert panels[8:] == [True, True, False, False]  # one cue window of the required cue, then blank
    assert np.all(policy.calls[8][2][:, :64, :64] == 255) and not policy.calls[8][2][:, :64, 64:].any()
    np.testing.assert_array_equal(policy.calls[-1][2][:, 64:], np.full((3, 224, 224), 29))
    # the original form keeps the panel lit at every free tick
    policy2 = CueMemoryPolicy()
    run_policy_episode(Adapter(), policy2, family=dict(initial_state=initial, targets=targets, prefix_commands=[[0., 0.]] * 8),
        descriptor=descriptor, contract=contract, plan=None, cues=cues, free_horizon=4, intervention="visible_latest_cue")
    assert [bool(call[2][:, :64, :64].any()) for call in policy2.calls][8:] == [True] * 4


def test_corpus_identity_gate_requires_explicit_foreign_corpus_request():
    import importlib.util
    from pathlib import Path as _Path
    spec = importlib.util.spec_from_file_location("evaluate_po_policy", _Path(__file__).resolve().parents[1] / "scripts" / "evaluate_po_policy.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    config = {"dataset_hash": "a" * 64, "normalization": {"actions": {"mean": [0.0, 0.0]}}}
    same = {"manifest_sha256": "a" * 64}; other = {"manifest_sha256": "b" * 64}
    assert module.corpus_identity_gate(config, same, config["normalization"]) is None
    with pytest.raises(ValueError, match="recomputed train-only moments"):
        module.corpus_identity_gate(config, same, {"actions": {"mean": [1.0, 0.0]}})
    with pytest.raises(ValueError, match="not trained on the supplied episode manifest"):
        module.corpus_identity_gate(config, other, {"actions": {"mean": [1.0, 0.0]}})
    record = module.corpus_identity_gate(config, other, {"actions": {"mean": [1.0, 0.0]}}, allow_foreign_corpus=True)
    assert record == {"training_dataset_hash": "a" * 64, "evaluation_dataset_hash": "b" * 64, "normalization": "the checkpoint's training moments (no recomputation on the foreign corpus)", "requested": True}
