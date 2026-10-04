"""T83 privileged diagnostic: bound tangential positioning, retain normal correction."""
import numpy as np
from aistheion.control.contact_feedback import (
    ContactFeedback, contacts, rotation, cross, velocity_command,
)


def limit_tangent(correction, impulse, normal):
    """Keep the signed normal component; cap the tangent at half the impulse norm.

    This is a pre-speed-cap component property, not a contact or stability guarantee.
    """
    c, d, n = (np.asarray(v, float) for v in (correction, impulse, normal))
    if any(v.shape != (2,) for v in (c, d, n)) or not np.isfinite([*c, *d, *n]).all():
        raise ValueError("finite planar vectors required")
    if abs(float(n @ n) - 1.) > 1e-12:
        raise ValueError("unit inward normal required")
    normal_part = float(c @ n) * n
    tangent_part = c - normal_part
    scale = min(1., .5 * float(np.linalg.norm(d)) / max(float(np.linalg.norm(tangent_part)), 1e-12))
    # Avoid numerical trajectory changes when there is no actual intervention.
    return c.copy() if scale == 1. else normal_part + tangent_part * scale


class TangentialCorrection(ContactFeedback):
    """Apply one fixed component-specific intervention to original T79 push commands."""

    def command(self, proprio, state, goal, tick, *, access):
        command, decision = super().command(proprio, state, goal, tick, access=access)
        if decision["mode"] != "push":
            return command, decision
        _, point, normal, tangent = contacts()[decision["contact_id"]]
        r = rotation(state["block_angle_unwrapped"])
        n = r @ normal
        lever = r @ (point - np.array([0., 45.]))
        perp = np.array([-lever[1], lever[0]])
        surface = np.asarray(state["block_velocity"]) + state["block_angular_velocity"] * perp
        fn, ft = decision["force_coefficients"]
        force = r @ (normal * fn + tangent * ft)
        impulse = .1 * (force + cross(lever, force) / 3000. * perp)
        correction = r @ ((point - 15. * normal - np.asarray(decision["local_agent"])) / .15)
        applied = limit_tangent(correction, impulse, n)
        original_velocity = decision["desired_agent_velocity"].copy()
        if not np.array_equal(applied, correction):
            velocity = surface + impulse + applied
            velocity *= min(1., 140. / max(float(np.linalg.norm(velocity)), 1e-12))
            command = velocity_command(proprio, velocity)
            decision["desired_agent_velocity"] = velocity.tolist()
        decision["tangential_control"] = dict(
            normal_world=n.tolist(), surface=surface.tolist(), impulse=impulse.tolist(),
            original=correction.tolist(), applied=applied.tolist(),
            original_velocity=original_velocity,
        )
        return command, decision
