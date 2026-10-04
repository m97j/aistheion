"""Fixed sensor blackout boundaries, immutable plans, and information limits."""
from dataclasses import FrozenInstanceError
import hashlib
import json

import numpy as np
import pytest

from aistheion.environments.po_visibility import (
    SceneBlackoutContract, apply_scene_blackout, visibility_diagnostic,
)


def image(contract):
    values = np.arange(np.prod(contract.image_shape), dtype=np.uint32).reshape(contract.image_shape)
    return (values % 255 + 1).astype(np.uint8)


@pytest.mark.parametrize("tick, blacked", [
    (0, False), (17, False), (18, True), (21, True), (22, False),
    (29, False), (30, True), (31, True), (32, False), (173, False),
])
def test_half_open_windows_preserve_the_entire_cue_strip(tick, blacked):
    contract = SceneBlackoutContract(windows=((18, 22), (30, 32)))
    original = image(contract)
    before = original.copy()
    output = apply_scene_blackout(original, observation_tick=tick, contract=contract)
    np.testing.assert_array_equal(output[:, :64, :], original[:, :64, :])
    np.testing.assert_array_equal(output[:, 64:, :], 0 if blacked else original[:, 64:, :])
    np.testing.assert_array_equal(original, before)
    assert output.flags.c_contiguous and not np.shares_memory(output, original)
    diagnostic = visibility_diagnostic(observation_tick=tick, contract=contract)
    assert diagnostic["scene_visible"] is (not blacked)
    assert diagnostic["blacked_spatial_pixels"] == (224 * 224 if blacked else 0)
    assert diagnostic["evaluator_only"] is True


def test_geometry_is_declared_and_does_not_infer_objects_from_pixels():
    contract = SceneBlackoutContract(windows=((2, 6),), decision_tick=2, horizon=5,
                                     cue_strip_height=3, scene_height=7, width=9)
    original = image(contract)
    assert contract.image_shape == (3, 10, 9)
    assert contract.scene_rectangle == (3, 10, 0, 9)
    for tick in (2, 5):
        output = apply_scene_blackout(original, observation_tick=tick, contract=contract)
        np.testing.assert_array_equal(output[:, :3], original[:, :3])
        assert not output[:, 3:].any()
    diagnostic = visibility_diagnostic(observation_tick=5, contract=contract)
    assert diagnostic["scene_rectangle_y0_y1_x0_x1"] == [3, 10, 0, 9]


@pytest.mark.parametrize("noncontiguous", [False, True])
def test_empty_schedule_and_read_only_inputs_always_produce_independent_writable_copy(noncontiguous):
    contract = SceneBlackoutContract()
    original = image(contract)
    if noncontiguous:
        original = original[:, :, ::-1]
    before = original.copy()
    original.flags.writeable = False
    output = apply_scene_blackout(original, observation_tick=18, contract=contract)
    np.testing.assert_array_equal(output, before)
    output[0, 0, 0] = 0
    np.testing.assert_array_equal(original, before)
    assert output.flags.writeable and output.flags.c_contiguous
    assert visibility_diagnostic(observation_tick=173, contract=contract)["window_index"] is None


def test_identity_roundtrip_hash_and_nested_outputs_are_immutable():
    contract = SceneBlackoutContract(windows=((18, 22), (22, 25)))
    identity = contract.to_dict()
    assert SceneBlackoutContract.from_dict(json.loads(contract.to_json())) == contract
    assert contract.sha256 == hashlib.sha256(contract.to_json().encode("utf-8")).hexdigest()
    changed = SceneBlackoutContract(windows=((18, 25),))
    assert changed.sha256 != contract.sha256
    assert visibility_diagnostic(observation_tick=22, contract=contract)["window_index"] == 1
    identity["windows"][0][0] = 999
    identity["width"] = 9
    assert contract.windows == ((18, 22), (22, 25)) and contract.width == 224
    with pytest.raises(FrozenInstanceError):
        contract.horizon = 9
    with pytest.raises(TypeError):
        contract.windows[0][0] = 999
    diagnostic = visibility_diagnostic(observation_tick=18, contract=contract)
    assert json.loads(json.dumps(diagnostic, allow_nan=False)) == diagnostic
    diagnostic["scene_rectangle_y0_y1_x0_x1"][0] = 0
    assert contract.scene_rectangle[0] == 64


@pytest.mark.parametrize("kwargs", [
    {"windows": [(18, 22)]}, {"windows": ([18, 22],)},
    {"windows": ((18,),)}, {"windows": ((18, 20, 22),)},
    {"windows": ((18.0, 22),)}, {"windows": ((18, True),)},
    {"windows": ((-1, 22),)}, {"windows": ((17, 22),)},
    {"windows": ((18, 18),)}, {"windows": ((22, 18),)},
    {"windows": ((18, 175),)}, {"windows": ((18, 22), (21, 25))},
    {"windows": ((22, 25), (18, 20))}, {"decision_tick": 0},
    {"decision_tick": 174}, {"horizon": 0}, {"horizon": True},
    {"cue_strip_height": 0}, {"scene_height": -1}, {"width": 2.5},
    {"width": np.int64(224)}, {"windows": ((18, float("nan")),)},
])
def test_invalid_or_ambiguous_plan_values_are_rejected(kwargs):
    with pytest.raises(ValueError):
        SceneBlackoutContract(**kwargs)


@pytest.mark.parametrize("defect", [
    "unknown_goal", "missing_width", "schema_version", "timing", "fill_bool",
    "fill_nonzero", "float_tick", "tuple_windows", "tuple_window", "string_windows",
])
def test_serialized_contract_does_not_accept_unrecorded_semantics(defect):
    identity = SceneBlackoutContract(windows=((18, 22),)).to_dict()
    if defect == "unknown_goal":
        identity["required_target"] = 1
    elif defect == "missing_width":
        del identity["width"]
    elif defect == "schema_version":
        identity["schema_version"] = "sensorimotor.scene-blackout.v2"
    elif defect == "timing":
        identity["timing"] = "action_tick_inclusive"
    elif defect == "fill_bool":
        identity["fill_value"] = False
    elif defect == "fill_nonzero":
        identity["fill_value"] = 255
    elif defect == "float_tick":
        identity["windows"][0][0] = 18.0
    elif defect == "tuple_windows":
        identity["windows"] = ((18, 22),)
    elif defect == "tuple_window":
        identity["windows"] = [(18, 22)]
    else:
        identity["windows"] = "18:22"
    with pytest.raises(ValueError):
        SceneBlackoutContract.from_dict(identity)


@pytest.mark.parametrize("tick", [-1, 174, True, 18.0, np.int64(18), None])
def test_transform_and_diagnostic_agree_on_invalid_observation_ticks(tick):
    contract = SceneBlackoutContract()
    with pytest.raises(ValueError):
        apply_scene_blackout(image(contract), observation_tick=tick, contract=contract)
    with pytest.raises(ValueError):
        visibility_diagnostic(observation_tick=tick, contract=contract)


@pytest.mark.parametrize("defect", ["float", "hwc", "scene_only", "list", "hidden_state", "target"])
def test_actor_transform_rejects_wrong_layout_and_privileged_arguments(defect):
    contract = SceneBlackoutContract(windows=((18, 22),))
    rgb = image(contract)
    kwargs = dict(observation_tick=18, contract=contract)
    if defect == "float":
        rgb = rgb.astype(np.float32) / 255
    elif defect == "hwc":
        rgb = rgb.transpose(1, 2, 0)
    elif defect == "scene_only":
        rgb = rgb[:, 64:]
    elif defect == "list":
        rgb = rgb.tolist()
    else:
        kwargs[defect] = 1
    with pytest.raises((TypeError, ValueError)):
        apply_scene_blackout(rgb, **kwargs)


def test_diagnostic_cannot_accept_actor_pixels_or_hidden_state():
    contract = SceneBlackoutContract()
    for name, value in (("rgb", image(contract)), ("hidden_state", [1, 2]), ("selected_goal", 1)):
        with pytest.raises(TypeError):
            visibility_diagnostic(observation_tick=0, contract=contract, **{name: value})
