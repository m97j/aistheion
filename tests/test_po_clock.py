"""Information restrictions and deterministic cue/clock retrieval checks."""
import numpy as np
import pytest

from aistheion.environments.po_clock import CueClockPolicy, cue_template


def prototypes():
    actions = np.zeros((21, 2), dtype=np.float32)
    actions[18:] = [[.1, -.2], [.3, -.4], [.5, -.6]]
    return [{"cue": np.full((3, 64, 64), 40, dtype=np.uint8), "actions": actions},
            {"cue": np.full((3, 64, 64), 210, dtype=np.uint8), "actions": -actions}]


def image(cue=0, scene=17):
    rgb = np.full((3, 288, 224), scene, dtype=np.uint8)
    rgb[:, :64] = 0
    rgb[:, :64, :64] = cue
    return rgb


def feed_prefix(policy, *, first=40, final=None):
    for tick in range(18):
        cue = first if tick < 2 else final if final is not None and 4 <= tick < 6 else 0
        action = policy.observe(image(cue), np.zeros(4), np.zeros(2), step_id=tick)
        np.testing.assert_array_equal(action, [0., 0.])


def test_latest_observed_conflicting_cue_selects_train_actions_by_absolute_tick():
    policy = CueClockPolicy(prototypes())
    feed_prefix(policy, final=210)
    np.testing.assert_array_equal(policy.observe(image(), np.zeros(4), np.zeros(2), step_id=18),
                                  prototypes()[1]["actions"][18])
    assert policy.selected_index == 1 and policy.selected_distance == 0
    np.testing.assert_array_equal(policy.observe(image(), np.zeros(4), np.zeros(2), step_id=19),
                                  prototypes()[1]["actions"][19])


def test_prototype_ties_use_stored_train_order_without_hidden_identifiers():
    rows = prototypes()
    rows[1]["cue"] = rows[0]["cue"].copy()
    policy = CueClockPolicy(rows)
    feed_prefix(policy)
    np.testing.assert_array_equal(policy.observe(image(), np.zeros(4), np.zeros(2), step_id=18),
                                  rows[0]["actions"][18])
    assert policy.selected_index == 0


def test_scene_proprio_and_previous_commands_do_not_change_clock_selection():
    left, right = CueClockPolicy(prototypes()), CueClockPolicy(prototypes())
    feed_prefix(left)
    feed_prefix(right)
    a = left.observe(image(scene=0), np.zeros(4), np.zeros(2), step_id=18)
    b = right.observe(image(scene=255), np.full(4, 5000.), np.array([.7, -.8]), step_id=18)
    np.testing.assert_array_equal(a, b)
    assert left.selected_distance == right.selected_distance


def test_memory_clear_loses_cue_and_exhausted_prototype_returns_zero():
    policy = CueClockPolicy(prototypes())
    feed_prefix(policy)
    policy.clear_memory()
    np.testing.assert_array_equal(policy.observe(image(), np.zeros(4), np.zeros(2), step_id=18), [0, 0])
    assert policy.selected_index is None and policy.memory_clears == 1
    policy.reset()
    feed_prefix(policy)
    for tick in range(18, 21):
        policy.observe(image(), np.zeros(4), np.zeros(2), step_id=tick)
    np.testing.assert_array_equal(policy.observe(image(), np.zeros(4), np.zeros(2), step_id=21), [0, 0])


def test_template_extraction_uses_latest_visible_prefix_cue_only():
    rgb = np.stack([image(40 if tick < 2 else 210 if 4 <= tick < 6 else 0) for tick in range(22)])
    rgb[19] = image(99)
    np.testing.assert_array_equal(cue_template(rgb), np.full((3, 64, 64), 210, dtype=np.uint8))
    with pytest.raises(ValueError, match="no visible cue"):
        cue_template(np.stack([image() for _ in range(22)]))


@pytest.mark.parametrize("defect", ["future_label", "missing_panel", "skipped_tick", "nan", "nonzero_reset_command"])
def test_invalid_or_privileged_observer_input_is_rejected(defect):
    policy = CueClockPolicy(prototypes())
    kwargs = dict(rgb=image(40), proprio=np.zeros(4), previous_action=np.zeros(2), step_id=0)
    if defect == "future_label":
        kwargs["required_target"] = 1
    elif defect == "missing_panel":
        kwargs["rgb"] = np.zeros((3, 224, 224), dtype=np.uint8)
    elif defect == "skipped_tick":
        kwargs["step_id"] = 1
    elif defect == "nan":
        kwargs["proprio"][0] = np.nan
    else:
        kwargs["previous_action"][0] = .2
    with pytest.raises((TypeError, ValueError)):
        policy.observe(**kwargs)
