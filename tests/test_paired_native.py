import numpy as np
import pytest
from aistheion.diagnostics.paired_native import (
    collection_cases, paired_candidates, state_key, protected_identities,
    claim_identity, payload_hash,
)


def test_frozen_group_split_balances_all_sides_and_separates_seeds():
    rows = collection_cases()
    assert rows == collection_cases()
    assert len({state_key(r["state"]) for r in rows}) == 72
    assert len({r["seed"] for r in rows}) == 72
    for role, count in (("fit", 48), ("calibration", 12), ("audit", 12)):
        chosen = [r for r in rows if r["role"] == role]
        assert len(chosen) == count
        assert [sum(r["family"] == f"side-{i}" for r in chosen) for i in range(4)] == [count//4]*4


def test_fresh_bank_has_constant_random_and_smooth_actions():
    names, x = paired_candidates(490000)
    assert x.shape == (49, 4, 2) and np.isfinite(x).all() and abs(x).max() <= 1
    assert len(set(names)) == 49
    np.testing.assert_array_equal(x[:9], np.repeat(x[:9, :1], 4, axis=1))
    np.testing.assert_allclose(np.diff(x[41:], axis=1), np.repeat(x[41:, :1], 3, axis=1), atol=1e-7)
    assert not np.array_equal(x[9:41], paired_candidates(490001)[1][9:41])


def test_protected_descendant_and_goal_are_detected():
    a = [1., 2., 3., 4., .5, 0., 0.]
    b = [6., 7., 8., 9., .6, 0., 0.]
    states, images, seeds = protected_identities({"seed": 12, "goal_state": a,
        "candidates": [{"trace": [{"state": b, "rgb_sha256": "abc"}]}]})
    assert states == {state_key(a), state_key(b)} and images == {"abc"} and seeds == {12}
    with pytest.raises(ValueError, match="protected"):
        claim_identity(state_key(b), "fit", {}, states)


def test_shared_state_cannot_cross_groups_but_replay_can():
    owner = {}
    claim_identity("state", "group1", owner)
    claim_identity("state", "group1", owner)
    with pytest.raises(ValueError, match="shared"):
        claim_identity("state", "group2", owner)


def test_pose_guard_ignores_velocity_and_wraps_angle():
    a = [1, 2, 3, 4, .5, 0, 0]
    b = [1, 2, 3, 4, .5+2*np.pi, 20, 30]
    assert state_key(a) == state_key(b)
    with pytest.raises(ValueError):
        state_key([1, 2])


def test_content_hash_binds_dtype_shape_and_values():
    x = {"rgb": np.zeros((3, 2, 2), np.uint8)}
    assert payload_hash(x) == payload_hash(dict(x))
    assert payload_hash(x) != payload_hash({"rgb": x["rgb"].astype(float)})
    assert payload_hash(x) != payload_hash({"rgb": np.ones((3, 2, 2), np.uint8)})
