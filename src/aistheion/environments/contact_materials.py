"""Explicit shape-material intervention and observation-only contact telemetry.

Only the separate engineering condition changes friction. Native source, mass,
inertia, body types, wall materials, and the original callback are preserved.
"""
import json
import numpy as np
from .pusht import array_hash


def shape_role(native, shape):
    if shape.body is native.agent:
        return "agent"
    if shape.body is native.block:
        return "block"
    if shape.body is native.space.static_body:
        return "wall"
    raise ValueError("unknown collision body")


def shape_geometry(shape):
    if hasattr(shape, "get_vertices"):
        return dict(kind="polygon", vertices=sorted([list(v) for v in shape.get_vertices()]))
    if hasattr(shape, "a") and hasattr(shape, "b"):
        return dict(kind="segment", endpoints=sorted([list(shape.a), list(shape.b)]), radius=float(shape.radius))
    if hasattr(shape, "offset"):
        return dict(kind="circle", offset=list(shape.offset), radius=float(shape.radius))
    raise ValueError("unsupported shape geometry")


def inventory(native):
    rows = [(shape_role(native, s), shape_geometry(s), s) for s in native.space.shapes]
    rows.sort(key=lambda r: (r[0], json.dumps(r[1], sort_keys=True)))
    counts, result = {}, []
    for role, geometry, shape in rows:
        index = counts.get(role, 0)
        counts[role] = index + 1
        result.append((shape, dict(id=f"{role}-{index}", body=role, geometry=geometry,
                                  friction=float(shape.friction), elasticity=float(shape.elasticity))))
    return result


def apply_materials(episode, friction):
    """Assign actual shape coefficients at tick zero without stepping physics."""
    if friction not in (0., 1.) or episode.actor.step_id != 0 or episode.ended:
        raise ValueError("explicit friction 0/1 at active tick zero required")
    native = episode.base.env
    before = episode.evaluator_state(access="evaluator_only")
    rows = inventory(native)
    roles = [r["body"] for _, r in rows]
    if sorted(roles) != ["agent", "block", "block", "wall", "wall", "wall", "wall"]:
        raise ValueError("unexpected source topology")
    if native.agent.body_type != native.agent.KINEMATIC or native.block.mass != 1 or native.block.moment != 3000:
        raise ValueError("source body contract changed")
    if list(native.block.center_of_gravity) != [0., 45.] or native.space.damping != 1:
        raise ValueError("source center of gravity or damping changed")
    if any(r["friction"] != 0 or r["elasticity"] != 0 for _, r in rows):
        raise ValueError("full-reset source materials changed")
    if next(r["geometry"]["radius"] for _, r in rows if r["body"] == "agent") != 15:
        raise ValueError("agent radius changed")
    for shape, row in rows:
        if row["body"] in ("agent", "block"):
            shape.friction = friction
    after = episode.evaluator_state(access="evaluator_only")
    refreshed = episode.base._observation(
        {"proprio": np.asarray(native._get_obs())[[0, 1, 5, 6]]}, episode.actor.episode_id, 0)
    if before != after or not np.array_equal(refreshed.rgb, episode.actor.rgb) or not np.array_equal(refreshed.proprio, episode.actor.proprio):
        raise ValueError("material intervention changed initial state or pixels")
    assigned = [r for _, r in inventory(native)]
    if any(r["friction"] != (0 if r["body"] == "wall" else friction) for r in assigned):
        raise ValueError("shape assignment failed")
    return dict(before=[r for _, r in rows], after=assigned, state_unchanged=True,
                rgb_sha256=array_hash(refreshed.rgb), proprio=refreshed.proprio.tolist(),
                additional_initialization_physics_steps=0)


def physics_state(native):
    return dict(agent_position=list(native.agent.position), agent_velocity=list(native.agent.velocity),
                block_position=list(native.block.position), block_velocity=list(native.block.velocity),
                block_angle=float(native.block.angle), block_omega=float(native.block.angular_velocity))


class ContactObserver:
    """Copy callback fields synchronously; never retain or mutate arbiters."""
    def __init__(self, native):
        self.native, self.space = native, native.space
        self.original_step, self.original_callback = self.space.step, native._handle_collision
        self.ids = {s: r for s, r in inventory(native)}
        self.events, self.substeps, self.errors = [], [], []
        self.tick, self.substep, self.inside = -1, 0, False
        self.space.on_collision(0, 0, post_solve=self._post_solve)
        self.space.step = self._step

    def begin(self, tick):
        if self.inside or (self.tick >= 0 and self.substep != 10) or tick != self.tick + 1:
            raise ValueError("nonsequential control clock")
        self.tick, self.substep = tick, 0

    def _post_solve(self, arbiter, space, data):
        try:
            self.original_callback(arbiter, space, data)
            if not self.inside:
                raise ValueError("callback outside observed physics")
            shapes = list(arbiter.shapes)
            rows = [self.ids[s] for s in shapes]
            normal, impulse = list(arbiter.normal), list(arbiter.total_impulse)
            points = [dict(a=list(p.point_a), b=list(p.point_b), distance=float(p.distance))
                      for p in arbiter.contact_point_set.points]
            self.events.append(dict(tick=self.tick, substep=self.substep,
                time_after=(self.tick * 10 + self.substep) * .01,
                shapes=[r["id"] for r in rows], bodies=[r["body"] for r in rows],
                shape_friction=[float(s.friction) for s in shapes],
                arbiter_friction=float(arbiter.friction), normal=normal, impulse=impulse,
                points=points, agent_block=set(r["body"] for r in rows) == {"agent", "block"}))
        except Exception as exc:
            # CFFI callbacks may swallow exceptions; fail closed after returning.
            self.errors.append(dict(type=type(exc).__name__, message=str(exc)))

    def _step(self, dt):
        if dt != .01 or self.tick < 0 or self.substep >= 10 or self.inside:
            raise ValueError("unexpected native physics clock")
        self.substep += 1
        before = physics_state(self.native)
        first = len(self.events)
        self.inside = True
        try:
            self.original_step(dt)
        finally:
            self.inside = False
        self.substeps.append(dict(tick=self.tick, substep=self.substep,
            time_after=(self.tick * 10 + self.substep) * .01,
            before=before, after=physics_state(self.native),
            event_start=first, event_end=len(self.events)))
        if self.errors:
            raise RuntimeError("contact callback failed: " + str(self.errors))

    def close(self):
        self.space.step = self.original_step
        self.space.on_collision(0, 0, post_solve=self.original_callback)
