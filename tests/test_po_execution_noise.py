"""Task amendment A5: execution noise on the scripted teacher with clean labels (the DART form)."""
import copy

import numpy as np
import pytest

from aistheion.environments.po_reachability import (canonical_hash, candidate_recipe, discover_targets,
                                                    validate_constructed_family, waypoint_command)
from tests.test_po_dense_routes import _KinematicAdapter


def test_recipe_carries_the_noise_and_rejects_bad_values():
    assert "execution_noise" not in candidate_recipe()
    noisy = candidate_recipe(execution_noise=.05)
    assert noisy["execution_noise"] == .05 and noisy["execution_noise_form"].startswith("gaussian_per_tick")
    assert noisy != candidate_recipe()
    for bad in (0., .51, 1, "0.05"):
        with pytest.raises(ValueError):
            candidate_recipe(execution_noise=bad)


def test_discovery_executes_noisy_commands_and_records_clean_labels(monkeypatch):
    import aistheion.environments.po_reachability as module
    monkeypatch.setattr(module, "hidden_physics_probe", lambda adapter: {})
    clean, noisy = candidate_recipe(ticks_per_waypoint=16), candidate_recipe(ticks_per_waypoint=16, execution_noise=.05)
    out_clean = discover_targets(_KinematicAdapter(clean["initial_state"]), clean, seed=7, identity_prefix="t")
    out_noisy = discover_targets(_KinematicAdapter(noisy["initial_state"]), noisy, seed=7, identity_prefix="t")
    again = discover_targets(_KinematicAdapter(noisy["initial_state"]), noisy, seed=7, identity_prefix="t")
    assert "labels" not in out_clean and len(out_noisy["labels"]) == 2
    for index in (0, 1):
        executed, labels = np.asarray(out_noisy["commands"][index]), np.asarray(out_noisy["labels"][index])
        assert executed.shape == labels.shape == (len(noisy["routes"][index]) * 16, 2)
        assert np.all(abs(executed) <= noisy["action_limit"]) and np.all(abs(labels) <= noisy["action_limit"])
        assert not np.array_equal(executed, labels)
        # The first label is the clean command from the shared initial state; later labels are corrections from perturbed states.
        first = waypoint_command(np.array([*noisy["initial_state"][:2], 0., 0.]), noisy["routes"][index][0], action_limit=noisy["action_limit"])
        assert np.allclose(labels[0], first) and np.allclose(out_clean["commands"][index][0], first)
        assert out_noisy["discovery"][index]["labels_sha256"] == canonical_hash(out_noisy["labels"][index])
        assert out_noisy["discovery"][index]["commands_sha256"] == canonical_hash(out_noisy["commands"][index])
        # Deterministic per family seed and route.
        assert again["commands"][index] == out_noisy["commands"][index] and again["labels"][index] == out_noisy["labels"][index]
    other = discover_targets(_KinematicAdapter(noisy["initial_state"]), noisy, seed=8, identity_prefix="t")
    assert other["commands"][0] != out_noisy["commands"][0]


def _noisy_fixture():
    recipe = candidate_recipe(ticks_per_waypoint=16, execution_noise=.05)
    targets, commands, labels, discovery = [], [], [], []
    for index, delta in enumerate((-70., 90.)):
        target = np.asarray(recipe["initial_state"]).copy(); target[2:4] += [0., delta]
        length = len(recipe["routes"][index]) * 16
        route = [[.01 * index, .02]] * length; clean = [[0., 0.]] * length
        rows = [dict(native_transition=dict(applied_command=c), native_evaluator=dict(state=target.tolist())) for c in route]
        targets.append(target.tolist()); commands.append(route); labels.append(clean)
        discovery.append(dict(status="passed", route_index=index, commands_sha256=canonical_hash(route), labels_sha256=canonical_hash(clean), records=rows, final_observed_state=target.tolist(), block_displacement=abs(delta), waypoint_ticks=[16] * len(recipe["routes"][index])))
    return dict(recipe=recipe, seed=123, targets=targets, commands=commands, labels=labels, discovery=discovery, target_sha256=canonical_hash(targets))


@pytest.mark.parametrize("mutation", [None, "labels_missing", "label_hash", "label_length", "label_over_limit", "labels_without_noise"])
def test_noisy_construction_validation(mutation):
    family = _noisy_fixture(); recipe = copy.deepcopy(family["recipe"])
    if mutation == "labels_missing":
        del family["labels"]
    elif mutation == "label_hash":
        family["labels"][0][0] = [.1, .1]
    elif mutation == "label_length":
        family["labels"][1] = family["labels"][1][:-1]; family["discovery"][1]["labels_sha256"] = canonical_hash(family["labels"][1])
    elif mutation == "label_over_limit":
        family["labels"][0] = [[.6, 0.]] * len(family["labels"][0]); family["discovery"][0]["labels_sha256"] = canonical_hash(family["labels"][0])
    elif mutation == "labels_without_noise":
        recipe = candidate_recipe(ticks_per_waypoint=16); family["recipe"] = recipe
    if mutation is None:
        assert validate_constructed_family(family, expected_recipe=recipe, expected_seed=123) is family
    else:
        with pytest.raises(ValueError):
            validate_constructed_family(family, expected_recipe=recipe, expected_seed=123)
