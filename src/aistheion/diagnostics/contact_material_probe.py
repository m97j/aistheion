"""Fixed contact fixtures and impulse checks; no task-performance claims."""
import numpy as np


def cases(c):
    result = []
    f = c["fixtures"]
    for friction in (0., 1.):
        for index, angle in enumerate(f["angles"]):
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            agent = np.array(f["block_origin"]) + rotation @ f["agent_local_offset"]
            for program in c["programs"]:
                command = np.zeros((8, 2), np.float32)
                command[:4] = np.clip(rotation @ program["body_command"], -.4, .4)
                result.append(dict(case_id=f"material78-f{int(friction)}-a{index}-{program['name']}",
                    friction=friction, angle=angle, orientation=index, program=program["name"],
                    seed=f["seed_base"] + index,
                    state=[*agent.tolist(), *f["block_origin"], angle, 0., 0.],
                    goal_state=[20., 20., 350., 200., angle, 0., 0.],
                    commands=command.tolist()))
    return result


def validate_contract(c):
    expected = dict(unit="T78", schema="aistheion.contact-material-probe.v1",
        status="FROZEN_FOR_ENGINEERING_CALIBRATION", horizon=8, resolution=96,
        action_scale=100, world_component_limit=.4,
        budget=dict(native_attempts=512, full_resets=65, complete_runs=2,
                    phase_seconds=180, gpu_hours=0, training_updates=0))
    for key, value in expected.items():
        if c.get(key) != value:
            raise ValueError("contact material contract changed: " + key)
    if c["fixtures"]["angles"] != [0., .7] or len(c["programs"]) != 4:
        raise ValueError("fixed fixtures required")
    return c


def impulse_metrics(event, checks):
    n, j = np.asarray(event["normal"], float), np.asarray(event["impulse"], float)
    mu = event["arbiter_friction"]
    if n.shape != (2,) or j.shape != (2,) or not np.isfinite([*n, *j, mu]).all() or mu < 0:
        raise ValueError("invalid impulse observation")
    normal, tangent = float(j @ n), float(j @ np.array([-n[1], n[0]]))
    tolerance = checks["absolute_impulse_tolerance"] + checks["relative_impulse_tolerance"] * abs(normal)
    return dict(normal=normal, tangent=tangent, normal_abs=abs(normal), tangent_abs=abs(tangent),
        unit_ok=bool(abs(np.linalg.norm(n) - 1) <= checks["normal_unit_tolerance"]),
        cone_ok=bool(abs(tangent) <= mu * abs(normal) + tolerance),
        zero_friction_ok=bool(mu != 0 or abs(tangent) <= tolerance),
        product_ok=bool(mu == float(np.prod(event["shape_friction"]))))


def reconstruct_pd(initial, commands):
    """NumPy 2 scalar promotion, independent of block/contact state."""
    if int(np.__version__.split(".")[0]) < 2:
        raise ValueError("native precision reconstruction requires NumPy 2")
    pos, vel = np.array(initial[:2], float), np.array(initial[2:], float)
    trajectory, targets, nominal = [[*pos, *vel]], [], []
    for cmd in np.asarray(commands, np.float32):
        target = np.array([float(pos[j]) + cmd[j] * 100 for j in range(2)])
        targets.append(target.tolist())
        nominal.append((pos + cmd * 100).tolist())
        for _ in range(10):
            for j in range(2):
                acc = (target[j] - float(pos[j])) * 100 + (-float(vel[j])) * 20
                vel[j] = float(float(vel[j]) + acc * .01)
            pos += vel * .01
        trajectory.append([*pos, *vel])
    return np.array(trajectory), np.array(targets), np.array(nominal)


def summarize(record, checks):
    events = record["events"]
    contact = [e for e in events if e["agent_block"]]
    measures = [impulse_metrics(e, checks) for e in events]
    selected = [impulse_metrics(e, checks) for e in contact]
    tangent = max((m["tangent_abs"] for m in selected), default=0.)
    expected = bool(contact) if record["case"]["program"] != "withdraw" else not contact
    excited = record["case"]["friction"] == 0 or not record["case"]["program"].startswith("oblique") or tangent > checks["minimum_oblique_tangential_impulse"]
    return dict(case_id=record["case"]["case_id"], friction=record["case"]["friction"],
        angle=record["case"]["angle"], program=record["case"]["program"],
        agent_block_events=len(contact), wall_events=sum("wall" in e["bodies"] for e in events),
        max_normal_impulse=max((m["normal_abs"] for m in selected), default=0.),
        max_tangential_impulse=tangent,
        sum_abs_tangential_impulse=sum(m["tangent_abs"] for m in selected),
        expected_contact_pattern=expected, oblique_excitation_ok=bool(excited),
        all_impulse_checks=all(all(m[k] for k in ("unit_ok", "cone_ok", "zero_friction_ok", "product_ok")) for m in measures),
        pd_max_error=record["pd_max_error"], callback_preserved=record["callback_preserved"],
        calibrated=bool(expected and excited and all(all(m[k] for k in ("unit_ok", "cone_ok", "zero_friction_ok", "product_ok")) for m in measures)
                        and record["pd_max_error"] <= checks["pd_tolerance"] and record["callback_preserved"]))
