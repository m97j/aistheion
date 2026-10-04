"""Contact-proximity-gated correction variant for the T81 engineering screen.

Privileged current-pose diagnostic only; no contact sensor or simulator query.
The original T79 contact selector and controller remain unchanged.
"""
import numpy as np
from aistheion.control.contact_feedback import (
    BOUNDARY, ContactFeedback, contacts, cross, rotation, velocity_command,
)


def bounded_correction(correction, impulse):
    """Cap correction norm at half the impulse increment, including zero impulse."""
    c, d = np.asarray(correction, float), np.asarray(impulse, float)
    if c.shape != (2,) or d.shape != (2,) or not np.isfinite([*c, *d]).all():
        raise ValueError("finite two-dimensional velocity components required")
    return c * min(1., .5 * float(np.linalg.norm(d)) / max(float(np.linalg.norm(c)), 1e-12))


def edge_distance(agent, contact_id):
    """Distance to the finite selected exposed segment in body-local coordinates."""
    if type(contact_id) is not int or not 0 <= contact_id < 24:
        raise ValueError("registered contact ID required")
    q = np.asarray(agent, float)
    if q.shape != (2,) or not np.isfinite(q).all():
        raise ValueError("finite body-local position required")
    edge = contact_id // 3
    a, b = BOUNDARY[edge], BOUNDARY[(edge + 1) % len(BOUNDARY)]
    v = b - a
    t = np.clip((q - a) @ v / (v @ v), 0., 1.)
    return float(np.linalg.norm(q - a - t * v))


class ContactCorrection(ContactFeedback):
    """Change only push correction near the selected surface; preserve acquisition."""

    def command(self, proprio, state, goal, tick, *, access):
        command, decision = super().command(proprio, state, goal, tick, access=access)
        if decision["mode"] != "push":
            return command, decision
        identity = decision["contact_id"]
        _, point, normal, tangent = contacts()[identity]
        agent = np.asarray(decision["local_agent"])
        distance = edge_distance(agent, identity)
        active = distance <= 15. + 1e-6
        r = rotation(state["block_angle_unwrapped"])
        lever = r @ (point - np.array([0., 45.]))
        perp = np.array([-lever[1], lever[0]])
        surface = np.asarray(state["block_velocity"]) + state["block_angular_velocity"] * perp
        fn, ft = decision["force_coefficients"]
        force = r @ (normal * fn + tangent * ft)
        impulse = .1 * (force + cross(lever, force) / 3000. * perp)
        correction = r @ ((point - 15. * normal - agent) / .15)
        applied = bounded_correction(correction, impulse) if active else correction.copy()
        original_velocity = decision["desired_agent_velocity"].copy()
        if active:
            velocity = surface + impulse + applied
            velocity *= min(1., 140. / max(float(np.linalg.norm(velocity)), 1e-12))
            command = velocity_command(proprio, velocity)
            decision["desired_agent_velocity"] = velocity.tolist()
        decision["correction_control"] = dict(
            edge_distance=distance, gate_active=bool(active),
            original_velocity=original_velocity, surface=surface.tolist(),
            impulse=impulse.tolist(), original=correction.tolist(), applied=applied.tolist(),
        )
        return command, decision
