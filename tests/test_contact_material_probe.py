import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
from aistheion.diagnostics.contact_material_probe import cases, impulse_metrics, validate_contract
from aistheion.environments.contact_materials import ContactObserver, shape_role

CONTRACT = Path(__file__).resolve().parents[1] / "configs/evaluation/contact_material_probe_v2.json"


def config():
    return json.loads(CONTRACT.read_text())


def event(mu=0., impulse=(4., 0.)):
    return dict(normal=[1., 0.], impulse=list(impulse), arbiter_friction=mu, shape_friction=[mu, 1.])


def test_fixed_programs_and_pairs():
    c = validate_contract(config())
    rows = cases(c)
    assert len(rows) == 16
    assert len({r["case_id"] for r in rows}) == 16
    for left, right in zip(rows[:8], rows[8:]):
        assert left["state"] == right["state"]
        assert left["seed"] == right["seed"]
        assert left["commands"] == right["commands"]
        u = np.array(left["commands"])
        assert u.shape == (8, 2) and abs(u).max() <= .4
        np.testing.assert_array_equal(u[4:], 0)
    np.testing.assert_allclose(rows[1]["commands"][0], [-.1, .04], atol=1e-8)


@pytest.mark.parametrize("key,value", [("unit", "T76"), ("horizon", 9), ("resolution", 224),
    ("world_component_limit", 1), ("status", "DRAFT_NOT_EXECUTED")])
def test_contract_rejects_scope_drift(key, value):
    c = config()
    c[key] = value
    with pytest.raises(ValueError):
        validate_contract(c)


@pytest.mark.parametrize("mu,j,cone,zero", [
    (0, (4, 0), True, True), (0, (4, .01), False, False),
    (1, (4, 3), True, True), (1, (4, 5), False, True),
    (0, (0, 0), True, True), (1, (0, 1), False, True),
    (1, (-4, -3), True, True)])
def test_friction_cone_including_zero_normal(mu, j, cone, zero):
    m = impulse_metrics(event(mu, j), config()["numeric_checks"])
    assert m["cone_ok"] == cone and m["zero_friction_ok"] == zero


def test_rotation_and_reversal_preserve_absolute_projections():
    e = event(1., (4., 3.))
    baseline = impulse_metrics(e, config()["numeric_checks"])
    r = np.array([[np.cos(.7), -np.sin(.7)], [np.sin(.7), np.cos(.7)]])
    e["normal"] = (-r @ e["normal"]).tolist()
    e["impulse"] = (-r @ e["impulse"]).tolist()
    m = impulse_metrics(e, config()["numeric_checks"])
    assert m["normal_abs"] == pytest.approx(baseline["normal_abs"])
    assert m["tangent_abs"] == pytest.approx(baseline["tangent_abs"])


def test_bad_normal_product_and_nonfinite():
    e = event()
    e["normal"] = [2., 0.]
    assert not impulse_metrics(e, config()["numeric_checks"])["unit_ok"]
    e = event(1.)
    e["shape_friction"] = [0., 0.]
    assert not impulse_metrics(e, config()["numeric_checks"])["product_ok"]
    e["impulse"][0] = float("nan")
    with pytest.raises(ValueError):
        impulse_metrics(e, config()["numeric_checks"])


def test_body_identity_is_not_body_attribute():
    agent, block, wall = object(), object(), object()
    native = NS(agent=agent, block=block, space=NS(static_body=wall))
    assert shape_role(native, NS(body=agent)) == "agent"
    assert shape_role(native, NS(body=block)) == "block"
    assert shape_role(native, NS(body=wall)) == "wall"
    with pytest.raises(ValueError):
        shape_role(native, NS(body=object()))


def test_callback_exception_is_not_silently_lost():
    observer = ContactObserver.__new__(ContactObserver)
    observer.errors = []
    def fail(*args):
        raise ValueError("test callback")
    observer.original_callback = fail
    observer._post_solve(None, None, None)
    assert observer.errors == [{"type": "ValueError", "message": "test callback"}]


def test_clock_rejects_skips_and_short_control():
    observer = ContactObserver.__new__(ContactObserver)
    observer.inside, observer.tick, observer.substep = False, -1, 0
    observer.begin(0)
    with pytest.raises(ValueError):
        observer.begin(1)
    observer.substep = 10
    with pytest.raises(ValueError):
        observer.begin(2)
    observer.begin(1)


def material_fixture():
    class Shape:
        def __init__(self, body, radius=15):
            self.body, self.radius, self.offset = body, radius, (0., 0.)
            self.friction, self.elasticity = 0., 0.
    agent = NS(body_type=1, KINEMATIC=1, friction=1.)
    block = NS(mass=1., moment=3000., center_of_gravity=(0., 45.), friction=1.)
    wall = object()
    shapes = [Shape(agent), Shape(block), Shape(block)] + [Shape(wall) for _ in range(4)]
    space = NS(shapes=shapes, static_body=wall, damping=1.)
    native = NS(agent=agent, block=block, space=space, _get_obs=lambda: np.zeros(7))
    actor = NS(step_id=0, rgb=np.zeros((3, 96, 96), np.uint8), proprio=np.zeros(4), episode_id="test")
    base = NS(env=native, _observation=lambda *args: actor)
    episode = NS(actor=actor, base=base, ended=False, evaluator_state=lambda **kwargs: {"state": [0.]})
    return episode, shapes


def test_material_assignment_updates_shapes_and_preserves_body_attributes():
    from aistheion.environments.contact_materials import apply_materials
    episode, shapes = material_fixture()
    receipt = apply_materials(episode, 1.)
    assert [s.friction for s in shapes] == [1., 1., 1., 0., 0., 0., 0.]
    assert episode.base.env.agent.friction == episode.base.env.block.friction == 1.
    assert receipt["additional_initialization_physics_steps"] == 0
    assert all(row["friction"] == 0 for row in receipt["before"])


@pytest.mark.parametrize("change", ["tick", "ended", "source", "moment", "damping"])
def test_material_guard_rejects_incompatible_reset(change):
    from aistheion.environments.contact_materials import apply_materials
    episode, shapes = material_fixture()
    if change == "tick":
        episode.actor.step_id = 1
    elif change == "ended":
        episode.ended = True
    elif change == "source":
        shapes[0].friction = 1.
    elif change == "moment":
        episode.base.env.block.moment = 100.
    else:
        episode.base.env.space.damping = 0.
    with pytest.raises(ValueError):
        apply_materials(episode, 1.)


def test_callback_preserves_original_then_copies_ordered_values():
    class Shape:
        friction = 1.
    a, b = Shape(), Shape()
    observer = ContactObserver.__new__(ContactObserver)
    observer.events, observer.errors = [], []
    observer.tick, observer.substep, observer.inside = 2, 4, True
    observer.ids = {a: {"id": "agent-0", "body": "agent"}, b: {"id": "block-0", "body": "block"}}
    called = []
    observer.original_callback = lambda *args: called.append("original")
    normal, impulse = [0., 1.], [2., 3.]
    arbiter = NS(shapes=[a, b], normal=normal, total_impulse=impulse, friction=1.,
        contact_point_set=NS(points=[NS(point_a=[1., 2.], point_b=[1., 3.], distance=-1.)]))
    observer._post_solve(arbiter, None, None)
    assert called == ["original"] and not observer.errors
    row = observer.events[0]
    assert row["agent_block"] and row["bodies"] == ["agent", "block"]
    assert row["time_after"] == .24
    normal[0], impulse[0] = 99, 99
    assert row["normal"] == [0., 1.] and row["impulse"] == [2., 3.]
