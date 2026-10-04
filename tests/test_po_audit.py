"""Adversarial synthetic transcript tests; no simulator or policy-quality claim."""
from dataclasses import replace

import numpy as np
import pytest

from aistheion.contracts import ActorObservation
from aistheion.environments.po_audit import (
    AuditFrame, POAuditContract, audit_pair, make_pair_plan, model_packet,
)


def fixture(conflict=False):
    contract = POAuditContract(cue_windows=((0, 1), (2, 3)) if conflict else ((0, 1),),
                              cue_roi=(0, 2, 0, 2), decision_tick=5,
                              history_observations=6)
    plan = make_pair_plan(pair_index=2, family_root=103, cue_root=907, contract=contract)
    targets = (np.array([50., 50., 100., 100., 0., 0., 0.]),
               np.array([400., 400., 400., 400., 0., 0., 0.]))
    sides = []
    for side in range(2):
        frames = []
        for tick in range(6):
            state = np.array([40., 40., 230., 230., 0., 0., 0.])
            rgb = np.zeros((3, 8, 8), dtype=np.uint8)
            event = contract.event_at(tick)
            cue = None if event is None else plan.cue_values[side][event]
            if cue is not None:
                rgb[:, :2, :2] = 90 if cue == 0 else 170
            actor = ActorObservation(rgb, state[[0, 1, 5, 6]], tick * .1, f"metadata-only-{side}", tick)
            packet = model_packet(actor, rendered_rgb=rgb, previous_action=np.zeros(2))
            command = None if tick == 5 else np.zeros(2, dtype=np.float32)
            frames.append(AuditFrame(packet, state, cue, command, None if command is None else command.copy()))
        sides.append(frames)
    return sides, dict(contract=contract, plan=plan, evaluator_targets=targets)


@pytest.mark.parametrize("conflict", [False, True])
def test_paired_prefix_acceptance_is_not_a_memory_or_native_rendering_claim(conflict):
    sides, args = fixture(conflict)
    report = audit_pair(*sides, **args)
    assert report["status"] == "paired_prefix_checks_passed"
    assert not report["memory_requirement_validated"]
    assert not report["native_renderer_validated"]
    assert not report["action_externalization_after_first_free_action_audited"]
    assert report["hidden_gap_ticks"] == (2 if conflict else 4)
    assert len(report["audit_identity_sha256"]) == 64
    assert report == audit_pair(*sides, **args)


def test_separate_seed_domains_and_counterfactual_cue_assignment():
    contract = POAuditContract()
    base = dict(pair_index=0, family_root=5, cue_root=11, contract=contract)
    first = make_pair_plan(**base)
    other = make_pair_plan(**(base | {"cue_root": 12}))
    assert first.family_seed == other.family_seed
    assert first.cue_seed != other.cue_seed
    assert first.cue_values[0][0] != first.cue_values[1][0]
    with pytest.raises(ValueError, match="separately registered"):
        make_pair_plan(**(base | {"cue_root": 5}))


def test_packet_excludes_episode_identity_and_copies_arrays():
    sides, _ = fixture()
    packet = sides[0][0].actor
    assert "episode_id" not in packet
    assert "cue_value" not in packet
    assert "goal_id" not in packet
    assert not packet["goal_rgb"].any()
    rgb = np.zeros((3, 8, 8), dtype=np.uint8)
    actor = ActorObservation(rgb, np.zeros(4), 0., "a", 0)
    copied = model_packet(actor, rendered_rgb=rgb, previous_action=np.zeros(2))
    rgb[:] = 255
    actor.proprio[:] = 5
    assert not copied["rgb"].any() and not copied["proprio"].any()


@pytest.mark.parametrize("key", ["state", "goal_state", "episode_id", "cue_value", "goal_id", "seed", "reward"])
def test_privileged_or_identity_fields_in_actual_consumed_packet_rejected(key):
    sides, args = fixture()
    sides[0][3].actor[key] = 0
    with pytest.raises(ValueError, match="allowlist"):
        audit_pair(*sides, **args)


def test_persistent_goal_rejected_even_if_both_sides_receive_identical_image():
    sides, args = fixture()
    for side in sides:
        side[2].actor["goal_rgb"][:] = 120
    with pytest.raises(ValueError, match="persistent goal"):
        audit_pair(*sides, **args)


def test_native_goal_overlay_or_other_gap_rgb_shortcut_is_rejected():
    sides, args = fixture()
    sides[1][2].actor["rgb"][:, 4:6, 4:6] = 170
    with pytest.raises(ValueError, match="hidden-gap RGB"):
        audit_pair(*sides, **args)


def test_cue_dependent_background_during_allowed_cue_is_also_rejected():
    sides, args = fixture()
    sides[1][0].actor["rgb"][:, 7, 7] = 255
    with pytest.raises(ValueError, match="non-cue RGB"):
        audit_pair(*sides, **args)


def test_missing_visible_cue_and_wrong_cue_timing_are_rejected():
    sides, args = fixture()
    sides[1][0].actor["rgb"][:] = sides[0][0].actor["rgb"]
    with pytest.raises(ValueError, match="not visibly different"):
        audit_pair(*sides, **args)
    sides, args = fixture()
    sides[1][2] = replace(sides[1][2], cue_value=1)
    with pytest.raises(ValueError, match="event schedule"):
        audit_pair(*sides, **args)


def test_cue_externalized_in_actions_is_rejected_before_prefix_diverges():
    sides, args = fixture()
    action = np.array([.1, 0], dtype=np.float32)
    sides[1][0] = replace(sides[1][0], command_after=action, applied_after=action.copy())
    with pytest.raises(ValueError, match="action externalization"):
        audit_pair(*sides, **args)


def test_proprio_or_physical_state_externalization_is_rejected():
    sides, args = fixture()
    sides[1][3].physical_state[0] += 1
    sides[1][3].actor["proprio"][0] += 1
    with pytest.raises(ValueError, match="physical states"):
        audit_pair(*sides, **args)


def test_action_history_alignment_clock_nonfinite_and_ending_boundary():
    sides, args = fixture()
    sides[0][3].actor["previous_action"][0] = .1
    with pytest.raises(ValueError, match="previous/applied"):
        audit_pair(*sides, **args)
    sides, args = fixture()
    sides[0][3].actor["timestamp"] += .01
    with pytest.raises(ValueError, match="clock"):
        audit_pair(*sides, **args)
    sides, args = fixture()
    sides[0][3].actor["proprio"][0] = np.nan
    with pytest.raises(ValueError, match="finite numeric"):
        audit_pair(*sides, **args)
    sides, args = fixture()
    sides[0][5] = replace(sides[0][5], command_after=np.zeros(2))
    with pytest.raises(ValueError, match="first free action"):
        audit_pair(*sides, **args)


def test_action_clipping_and_incomplete_prefix_are_rejected():
    sides, args = fixture()
    sides[0][0] = replace(sides[0][0], command_after=np.array([1.1, 0]),
                         applied_after=np.array([1., 0], dtype=np.float32))
    with pytest.raises(ValueError, match="bounded-action"):
        audit_pair(*sides, **args)
    with pytest.raises(ValueError, match="complete paired prefix"):
        audit_pair(sides[0][:-1], sides[1], **args)


def test_identical_or_overlapping_success_regions_do_not_form_a_valid_pair():
    sides, args = fixture()
    targets = args["evaluator_targets"]
    with pytest.raises(ValueError, match="overlap"):
        audit_pair(*sides, **(args | {"evaluator_targets": (targets[0], targets[0].copy())}))
    close = targets[0].copy()
    close[0] += 39
    with pytest.raises(ValueError, match="overlap"):
        audit_pair(*sides, **(args | {"evaluator_targets": (targets[0], close)}))


def test_target_and_contract_identity_are_bound_to_report():
    sides, args = fixture()
    first = audit_pair(*sides, **args)
    changed = args["evaluator_targets"][1].copy()
    changed[0] += 1
    second = audit_pair(*sides, **(args | {"evaluator_targets": (args["evaluator_targets"][0], changed)}))
    assert first["transcript_sha256"] == second["transcript_sha256"]
    assert first["audit_identity_sha256"] != second["audit_identity_sha256"]


def test_noncanonical_goal_angle_cannot_change_the_native_success_geometry():
    sides, args = fixture()
    changed = args["evaluator_targets"][1].copy()
    changed[4] = 3 * np.pi
    with pytest.raises(ValueError, match="target angles"):
        audit_pair(*sides, **(args | {"evaluator_targets": (args["evaluator_targets"][0], changed)}))


@pytest.mark.parametrize("override", [
    {"cue_windows": ((0, 2), (1, 3))}, {"decision_tick": 2},
    {"history_observations": 2}, {"control_dt": .2},
    {"cue_roi": (0, 0, 0, 2)},
])
def test_invalid_or_unequal_information_contract_rejected(override):
    with pytest.raises(ValueError):
        POAuditContract(**override)


def test_conflict_requires_authoritative_change_not_repeated_same_cue():
    sides, args = fixture(conflict=True)
    plan = replace(args["plan"], cue_values=((0, 0), (1, 1)))
    with pytest.raises(ValueError, match="changed cue"):
        audit_pair(*sides, **(args | {"plan": plan}))


@pytest.mark.parametrize("flag", ["terminated", "truncated"])
def test_prefix_after_success_or_time_limit_cannot_be_recycled_as_a_pair(flag):
    sides, args = fixture()
    sides[0][3] = replace(sides[0][3], **{flag: True})
    with pytest.raises(ValueError, match="ended or implicitly reset"):
        audit_pair(*sides, **args)


def test_reveal_contract_shows_the_authoritative_cue_at_the_decision_observation_only_when_declared():
    reveal = POAuditContract(cue_windows=((0, 2), (18, 19)), decision_tick=18, history_observations=19, reveal_at_decision=True)
    assert reveal.event_at(18) == 1 and reveal.event_at(17) is None and reveal.event_at(1) == 0
    with pytest.raises(ValueError, match="hidden gap"):
        POAuditContract(cue_windows=((0, 2), (18, 19)), decision_tick=18, history_observations=19)
    for windows in (((0, 2), (17, 19)), ((0, 2), (4, 6))):
        with pytest.raises(ValueError, match="exactly at the decision"):
            POAuditContract(cue_windows=windows, decision_tick=18, history_observations=19, reveal_at_decision=True)
    single = POAuditContract(cue_windows=((18, 19),), decision_tick=18, history_observations=19, reveal_at_decision=True)
    assert single.event_at(18) == 0 and single.event_at(0) is None  # a reveal without an earlier cue is a valid no-memory contract
    with pytest.raises(ValueError, match="boolean"):
        POAuditContract(cue_windows=((0, 2), (18, 19)), decision_tick=18, history_observations=19, reveal_at_decision=1)
