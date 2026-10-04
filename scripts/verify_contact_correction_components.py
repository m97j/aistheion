"""Independent offline T81 intervention arithmetic and mechanism checks."""
import numpy as np
from aistheion.control.contact_feedback import ContactFeedback, BOUNDARY
from aistheion.diagnostics.contact_response_audit import (
    push_components, segment_distance, projected, net_wrench, stats,
)


def audit_components(records, arrays):
    rows = []
    for key, record in sorted(records.items()):
        if record["arm"] not in ("immediate", "delayed", "baseline"):
            continue
        base = ContactFeedback(record["friction"], access="evaluator_only")
        count = dict(pushes=0, gate_active=0, correction_reduced=0,
            pushes_no_contact=0, gate_active_no_contact=0, gate_transitions=0,
            negative_projected_actual_dot=0, speed_capped=0)
        residuals, old_norms, applied_norms, ratios = [], [], [], []
        previous_gate = False
        for tick, observed in enumerate(record["decisions"]):
            if record["arm"] == "delayed" and tick < 7:
                continue
            state = record["telemetry"][tick]
            original_command, original = base.command(
                arrays[key]["proprio"][tick], state, record["case"]["goal_state"], tick,
                access="evaluator_only")
            if original["mode"] != "push":
                assert observed == original
                np.testing.assert_array_equal(arrays[key]["commands"][tick], original_command)
                gate = False
            else:
                count["pushes"] += 1
                pieces = push_components(original, state)
                assert pieces["target_reconstruction_error"] < 1e-10
                c, d, surface = (np.array(pieces[k]) for k in ("correction", "impulse", "surface"))
                edge = original["contact_id"] // 3
                distance = segment_distance(np.array(original["local_agent"]),
                    BOUNDARY[edge], BOUNDARY[(edge + 1) % 8])
                gate = record["arm"] != "baseline" and distance <= 15. + 1e-6
                # Separate piecewise norm calculation, not the treatment helper.
                limit = .5 * np.linalg.norm(d)
                cn = np.linalg.norm(c)
                expected = c.copy()
                if gate:
                    if np.linalg.norm(d) == 0:
                        expected[:] = 0
                    elif cn > limit or cn < 1e-12:
                        expected = c * min(1., limit / max(cn, 1e-12))
                target = surface + d + expected
                scale = min(1., 140. / max(np.linalg.norm(target), 1e-12))
                count["speed_capped"] += int(scale < 1)
                np.testing.assert_allclose(observed["desired_agent_velocity"], target * scale, atol=1e-10, rtol=0)
                if record["arm"] != "baseline":
                    meta = observed["correction_control"]
                    assert meta["gate_active"] == gate
                    assert abs(meta["edge_distance"] - distance) < 1e-10
                    for name, value in (("surface", surface), ("impulse", d), ("original", c), ("applied", expected)):
                        np.testing.assert_allclose(meta[name], value, atol=1e-10, rtol=0)
                    restored = dict(observed)
                    restored.pop("correction_control")
                    restored["desired_agent_velocity"] = meta["original_velocity"]
                    assert restored == original
                else:
                    assert observed == original
                if not gate:
                    np.testing.assert_array_equal(arrays[key]["commands"][tick], original_command)
                if gate:
                    assert np.linalg.norm(expected) <= limit + 1e-10
                    assert d @ (d + expected) >= .5 * (d @ d) - 1e-9
                    if d @ d > 1e-20:
                        ratios.append(float(d @ (d + expected) / (d @ d)))
                count["gate_active"] += int(gate)
                count["correction_reduced"] += int(np.linalg.norm(expected) < cn - 1e-10)
                contact = any(e["tick"] == tick and e["agent_block"] for e in record["events"])
                count["pushes_no_contact"] += int(not contact)
                count["gate_active_no_contact"] += int(gate and not contact)
                actual = net_wrench(state, record["telemetry"][tick + 1])
                plan = projected(original)
                residuals.append(float(np.linalg.norm(plan - actual)))
                count["negative_projected_actual_dot"] += int(plan @ actual < 0)
                old_norms.append(cn); applied_norms.append(float(np.linalg.norm(expected)))
            count["gate_transitions"] += int(gate != previous_gate)
            previous_gate = gate
        rows.append(dict(key=key,friction=record["friction"],arm=record["arm"],
            case_id=record["case"]["case_id"],**count,
            minimum_gate_direction_ratio=min(ratios) if ratios else None,
            realization_residual=stats(residuals),original_correction_norm=stats(old_norms),
            applied_correction_norm=stats(applied_norms)))
    return dict(rows=rows,arithmetic_verified=True,
        interpretation="Within-control arithmetic only. Proximity is not guaranteed contact; neither proves stability or task success.")
