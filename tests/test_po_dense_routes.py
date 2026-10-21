"""Task amendment A4: dense routes (advance to the next waypoint on arrival; the dwell is a cap)."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from aistheion.environments.po_reachability import (canonical_hash, candidate_recipe, discover_targets,
                                                    validate_constructed_family)


class _KinematicAdapter:
    """The agent moves 40 units per unit command and drags the block by the same vector while it moves toward a block within reach."""

    def __init__(self, initial):
        self.state = np.asarray(initial, dtype=np.float64).copy(); self.step_id = 0
        self.env = SimpleNamespace(_get_obs=lambda: self.state.copy())

    def reset(self, *, seed, episode_id, options):
        self.state = np.asarray(options["state"], dtype=np.float64).copy(); self.step_id = 0
        return SimpleNamespace(proprio=np.array([*self.state[:2], 0., 0.]), step_id=0), None

    def step(self, command):
        move = np.asarray(command, dtype=np.float64) * 40.
        toward = self.state[2:4] - self.state[:2]
        self.state[:2] += move
        if np.linalg.norm(toward) < 120. and float(np.dot(move, toward)) > 0:
            self.state[2:4] += move
        self.step_id += 1
        return SimpleNamespace(actor=SimpleNamespace(proprio=np.array([*self.state[:2], 0., 0.]), step_id=self.step_id),
                               trace={"terminated": False, "truncated": False, "applied_command": list(map(float, command))},
                               evaluator={"state": self.state.tolist()})


def test_recipe_carries_the_tolerance_and_rejects_bad_values():
    assert "advance_tolerance" not in candidate_recipe()
    dense = candidate_recipe(advance_tolerance=5.)
    assert dense["advance_tolerance"] == 5. and dense["waypoint_advance"].startswith("on_arrival")
    assert dense != candidate_recipe()
    for bad in (0., 51., 5, "5"):
        with pytest.raises(ValueError):
            candidate_recipe(advance_tolerance=bad)


def test_discovery_advances_on_arrival_and_records_waypoint_ticks(monkeypatch):
    import aistheion.environments.po_reachability as module
    monkeypatch.setattr(module, "hidden_physics_probe", lambda adapter: {})
    fixed, dense = candidate_recipe(ticks_per_waypoint=16), candidate_recipe(ticks_per_waypoint=16, advance_tolerance=5.)
    out_fixed = discover_targets(_KinematicAdapter(fixed["initial_state"]), fixed, seed=1, identity_prefix="t")
    out_dense = discover_targets(_KinematicAdapter(dense["initial_state"]), dense, seed=1, identity_prefix="t")
    for index in (0, 1):
        assert len(out_fixed["commands"][index]) == len(fixed["routes"][index]) * 16
        ticks = out_dense["discovery"][index]["waypoint_ticks"]
        assert len(ticks) == len(dense["routes"][index]) and all(1 <= t <= 16 for t in ticks) and sum(ticks) == len(out_dense["commands"][index])
        assert ticks[-1] == 16 and all(t < 16 for t in ticks[:-1])
        assert len(out_dense["commands"][index]) < len(out_fixed["commands"][index])
    assert "waypoint_ticks" in out_fixed["discovery"][0] and all(t == 16 for t in out_fixed["discovery"][0]["waypoint_ticks"])


def _dense_fixture():
    recipe = candidate_recipe(ticks_per_waypoint=16, advance_tolerance=5.)
    targets, commands, discovery = [], [], []
    for index, delta in enumerate((-70., 90.)):
        target = np.asarray(recipe["initial_state"]).copy(); target[2:4] += [0., delta]
        ticks = [3] * (len(recipe["routes"][index]) - 1) + [16]; route = [[0., 0.]] * sum(ticks)
        rows = [dict(native_transition=dict(applied_command=c), native_evaluator=dict(state=target.tolist())) for c in route]
        targets.append(target.tolist()); commands.append(route)
        discovery.append(dict(status="passed", route_index=index, commands_sha256=canonical_hash(route), records=rows, final_observed_state=target.tolist(), block_displacement=abs(delta), waypoint_ticks=ticks))
    return dict(recipe=recipe, seed=123, targets=targets, commands=commands, discovery=discovery, target_sha256=canonical_hash(targets))


@pytest.mark.parametrize("mutation", [None, "ticks_missing", "ticks_count", "ticks_over_cap", "ticks_sum", "last_not_at_cap"])
def test_dense_construction_validation(mutation):
    family = _dense_fixture(); recipe = copy.deepcopy(family["recipe"])
    if mutation == "ticks_missing":
        del family["discovery"][0]["waypoint_ticks"]
    elif mutation == "ticks_count":
        family["discovery"][0]["waypoint_ticks"].append(1)
    elif mutation == "ticks_over_cap":
        family["discovery"][0]["waypoint_ticks"][0] = 17
    elif mutation == "ticks_sum":
        family["discovery"][0]["waypoint_ticks"][0] = 4
    elif mutation == "last_not_at_cap":
        family["discovery"][0]["waypoint_ticks"][-1] = 15; family["discovery"][0]["waypoint_ticks"][0] = 4
    if mutation is None:
        assert validate_constructed_family(family, expected_recipe=recipe, expected_seed=123) is family
    else:
        with pytest.raises(ValueError):
            validate_constructed_family(family, expected_recipe=recipe, expected_seed=123)
