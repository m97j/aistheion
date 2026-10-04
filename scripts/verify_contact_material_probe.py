"""Independently audit stored T78 impulses, timing and scalar PD; no physics."""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
from pymunk import Vec2d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from validate_task_admission import read, sha, save


def verify(reg_path, primary, repeat, ledger_path):
    reg = read(reg_path)
    c = read(ROOT / reg["config"])
    for path, digest in reg["pins"].items():
        assert sha(ROOT / path) == digest, path
    for path in sorted(primary.glob("*.json")):
        assert path.read_bytes() == (repeat / path.name).read_bytes(), path.name
    assert {p.name for p in primary.iterdir()} == {p.name for p in repeat.iterdir()}
    files, frames, events, max_error, max_target_delta = 0, 0, 0, 0., 0.
    impulse_gate, patterns, excitation, callback_ok = True, True, True, True
    reset_packets, summaries = {}, []
    for case in reg["cases"]:
        key = case["case_id"]
        first = read(primary / (key + "_primary.json"))
        second = read(primary / (key + "_replay.json"))
        assert first == second
        for role in ("primary", "replay"):
            name = key + "_" + role
            record = read(primary / (name + ".json"))
            with np.load(primary / (name + ".npz")) as a, np.load(repeat / (name + ".npz")) as b, np.load(primary / (key + "_primary.npz")) as baseline:
                assert set(a.files) == set(b.files) == set(baseline.files)
                for field in a.files:
                    assert np.array_equal(a[field], b[field]), (name, field, "process")
                    assert np.array_equal(a[field], baseline[field]), (name, field, "replay")
                assert a["commands"].shape == (8, 2)
                assert a["rgb"].shape == (9, 3, 96, 96)
                np.testing.assert_array_equal(a["commands"], np.array(case["commands"], np.float32))
                packet = {k: a[k][0].copy() for k in ("rgb", "proprio")}
                packet["goal"] = a["goal_rgb"].copy()
                pair = (case["orientation"], case["program"])
                if pair in reset_packets:
                    assert all(np.array_equal(packet[k], reset_packets[pair][k]) for k in packet)
                else:
                    reset_packets[pair] = packet
                pos, vel = Vec2d(*map(float, a["proprio"][0, :2])), Vec2d(*map(float, a["proprio"][0, 2:]))
                assert len(record["substeps"]) == 80
                for tick, command in enumerate(a["commands"]):
                    target = pos + command * 100
                    assert list(target) == record["reconstructed_native_PD_targets"][tick]
                    nominal = a["proprio"][tick, :2] + command * 100
                    np.testing.assert_array_equal(nominal, record["nominal_PD_targets"][tick])
                    max_target_delta = max(max_target_delta, float(np.max(abs(nominal - target))))
                    for sub in range(1, 11):
                        vel = Vec2d(*map(float, vel + (100 * (target - pos) + 20 * (Vec2d(0, 0) - vel)) * .01))
                        pos = pos + vel * .01
                        step = record["substeps"][tick * 10 + sub - 1]
                        assert step["tick"] == tick and step["substep"] == sub
                        assert step["time_after"] == (tick * 10 + sub) * .01
                        actual = step["after"]["agent_position"] + step["after"]["agent_velocity"]
                        error = float(np.max(abs(np.array([*pos, *vel]) - actual)))
                        max_error = max(max_error, error)
                        selected = record["events"][step["event_start"]:step["event_end"]]
                        assert all(e["tick"] == tick and e["substep"] == sub and e["time_after"] == step["time_after"] for e in selected)
                    max_error = max(max_error, float(np.max(abs(np.array([*pos, *vel]) - a["proprio"][tick + 1]))))
                    trace = record["trace"][tick]
                    assert trace["tick"] == tick
                    assert abs(trace["time_after"] - trace["time_before"] - .1) < 1e-12
                    points = sum(len(e["points"]) for e in record["events"] if e["tick"] == tick)
                    callback_ok &= points == trace["native_contact_points"] == trace["callback_points"]
                frames += 80
                files += 1
        materials = {r["id"]: r for r in first["material"]["after"]}
        assert first["material"]["additional_initialization_physics_steps"] == 0
        assert first["reset"]["additional_initialization_physics_steps"] == 0
        for row in first["material"]["before"]:
            assert row["friction"] == 0 and row["elasticity"] == 0
        for row in materials.values():
            assert row["friction"] == (0 if row["body"] == "wall" else case["friction"])
        maximum = 0.
        contacts = 0
        for event in first["events"]:
            n, j, mu = np.array(event["normal"]), np.array(event["impulse"]), event["arbiter_friction"]
            assert np.isfinite([*n, *j, mu]).all()
            assert event["bodies"] == [materials[s]["body"] for s in event["shapes"]]
            assert event["shape_friction"] == [materials[s]["friction"] for s in event["shapes"]]
            assert event["agent_block"] == (set(event["bodies"]) == {"agent", "block"})
            nmag = abs(float(n @ j))
            # Scalar determinant is independent of the producer's projection helper.
            tmag = abs(float(n[0] * j[1] - n[1] * j[0]))
            tolerance = c["numeric_checks"]["absolute_impulse_tolerance"] + c["numeric_checks"]["relative_impulse_tolerance"] * nmag
            impulse_gate &= abs(float(n @ n) ** .5 - 1.) <= c["numeric_checks"]["normal_unit_tolerance"]
            impulse_gate &= mu == event["shape_friction"][0] * event["shape_friction"][1]
            impulse_gate &= tmag <= mu * nmag + tolerance
            if mu == 0:
                impulse_gate &= tmag <= tolerance
            if event["agent_block"]:
                maximum = max(maximum, tmag)
                contacts += 1
            events += 1
        patterns &= contacts == 0 if case["program"] == "withdraw" else contacts > 0
        if case["friction"] == 1 and case["program"].startswith("oblique"):
            excitation &= maximum > c["numeric_checks"]["minimum_oblique_tangential_impulse"]
        summaries.append(dict(case_id=key, contacts=contacts, max_tangential_impulse=maximum))
    ledger = read(ledger_path)
    assert ledger["attempts"] == 512 and ledger["full_resets"] == 65
    assert len(ledger["runs"]) == 3
    assert ledger["runs"][0]["status"] == "failed"
    assert all(r["status"] == "complete" for r in ledger["runs"][1:])
    assert ledger["reset_attempts_rejected_before_native"] == 1
    assert ledger["seconds"] <= 180
    result = read(primary / "result.json")
    qualified = bool(impulse_gate and patterns and excitation and callback_ok and max_error <= c["numeric_checks"]["pd_tolerance"])
    assert qualified == result["contact_channel_qualified"]
    return dict(unit="T78", audit_pass=True, registered_files_verified=len(reg["pins"]),
        process_json_exact=True, full_reset_arrays_and_records_exact=True, paired_initial_packets_exact=True,
        array_files_compared=files, independent_agent_substeps=frames, primary_events_audited=events,
        max_independent_pd_error=max_error, max_nominal_native_target_delta=max_target_delta,
        impulse_checks=bool(impulse_gate), contact_patterns=bool(patterns), oblique_excitation=bool(excitation),
        original_callback_counts_preserved=bool(callback_ok), contact_channel_qualified=qualified,
        native_budget=ledger, cases=summaries, new_native_steps=0, scientific_admission=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("registration", "primary", "repeat", "ledger", "output"):
        ap.add_argument("--" + key, type=Path, required=True)
    a = ap.parse_args()
    result = verify(a.registration, a.primary, a.repeat, a.ledger)
    save(a.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("cases", "native_budget")}), flush=True)
