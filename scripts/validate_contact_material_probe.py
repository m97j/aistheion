"""Execute the preregistered T78 contact-material calibration on native CPU."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from validate_task_admission import read, sha, save
from validate_task_information import Budget
from aistheion.environments.dynamic_pusht import InitialMotion, make_dynamic_pusht
from aistheion.environments.contact_materials import apply_materials, ContactObserver
from aistheion.diagnostics.contact_material_probe import cases, validate_contract, reconstruct_pd, summarize


def run(reg, out, budget):
    c = validate_contract(read(ROOT / reg["config"]))
    env = make_dynamic_pusht(horizon=8, resolution=96, action_mode="reject")
    rows, initial, replay_checks = [], {}, []

    def rollout(case, role, recorded_commands=None):
        budget.check()
        if budget.data.get("full_resets", 0) >= c["budget"]["full_resets"]:
            raise RuntimeError("full-reset allowance exhausted")
        budget.data["full_resets"] = budget.data.get("full_resets", 0) + 1
        budget.flush()
        key = case["case_id"] + "_" + role
        actor, goal = env.reset(seed=case["seed"], episode_id=key,
            state=np.array(case["state"]), goal_state=np.array(case["goal_state"]),
            motion=InitialMotion((0., 0.), 0., 1.), access="evaluator_only")
        receipt = apply_materials(env, case["friction"])
        observer = ContactObserver(env.base.env)
        commands = np.array(case["commands"], np.float32) if recorded_commands is None else recorded_commands.copy()
        images, props, telemetry = [actor.rgb.copy()], [actor.proprio.copy()], [env.evaluator_state(access="evaluator_only")]
        trace = []
        try:
            for tick, command in enumerate(commands):
                if env.ended:
                    raise RuntimeError("unexpected early termination")
                observer.begin(tick)
                step = budget.step(env, command)
                if observer.substep != 10:
                    raise ValueError("incomplete native substeps")
                np.testing.assert_array_equal(command, step.trace["applied_command"])
                callback_points = sum(len(e["points"]) for e in observer.events if e["tick"] == tick)
                trace.append(dict(tick=tick, nominal_PD_target=step.trace["PD_target_canvas_xy"],
                    callback_points=callback_points, native_contact_points=int(env.base.env.n_contact_points),
                    terminated=bool(step.trace["terminated"]), truncated=bool(step.trace["truncated"]),
                    time_before=step.trace["time_before"], time_after=step.trace["time_after"]))
                actor = step.actor
                images.append(actor.rgb.copy())
                props.append(actor.proprio.copy())
                telemetry.append(env.evaluator_state(access="evaluator_only"))
            prediction, targets, nominal = reconstruct_pd(props[0], commands)
            np.testing.assert_array_equal(nominal, np.array([t["nominal_PD_target"] for t in trace]))
            record = dict(case=case, reset=env.reset_receipt, material=receipt, trace=trace,
                telemetry=telemetry, events=observer.events, substeps=observer.substeps,
                observer_errors=observer.errors,
                reconstructed_native_PD_targets=targets.tolist(), nominal_PD_targets=nominal.tolist(),
                pd_max_error=float(np.max(abs(prediction - np.array(props)))),
                nominal_native_target_max_difference=float(np.max(abs(targets - nominal))),
                callback_preserved=all(t["callback_points"] == t["native_contact_points"] for t in trace))
            values = dict(rgb=np.array(images), proprio=np.array(props), commands=commands, goal_rgb=goal.rgb.copy())
            save(out / (key + ".json"), record)
            np.savez_compressed(out / (key + ".npz"), **values)
            return record, values
        except Exception:
            save(out / (key + "_partial.json"), dict(case=case, material=receipt, events=observer.events,
                substeps=observer.substeps, errors=observer.errors, trace=trace, telemetry=telemetry))
            raise
        finally:
            observer.close()

    try:
        for case in reg["cases"]:
            recovered = reg.get("recovered_primary", {}).get(case["case_id"])
            if recovered and out.name == reg["primary_output"]:
                record = read(ROOT / recovered["record"])
                with np.load(ROOT / recovered["arrays"]) as cached:
                    arrays = {k: cached[k].copy() for k in cached.files}
                for field, suffix in (("record", ".json"), ("arrays", ".npz")):
                    destination = out / (case["case_id"] + "_primary" + suffix)
                    with destination.open("xb") as handle:
                        handle.write((ROOT / recovered[field]).read_bytes())
            else:
                record, arrays = rollout(case, "primary")
            repeated, replayed = rollout(case, "replay", arrays["commands"])
            exact_record = record == repeated
            exact_arrays = all(np.array_equal(arrays[k], replayed[k]) for k in arrays)
            replay_checks.append(dict(case_id=case["case_id"], record_exact=exact_record, arrays_exact=exact_arrays))
            reset_key = (case["orientation"], case["program"])
            packet = dict(rgb=arrays["rgb"][0], proprio=arrays["proprio"][0], goal=arrays["goal_rgb"])
            paired_reset = True
            if reset_key in initial:
                paired_reset = all(np.array_equal(packet[k], initial[reset_key][k]) for k in packet)
            else:
                initial[reset_key] = packet
            row = summarize(record, c["numeric_checks"])
            row.update(reset_packet_matched=paired_reset, replay_exact=exact_record and exact_arrays)
            rows.append(row)
            print(json.dumps(row), flush=True)
        result = dict(schema="aistheion.contact-material-probe-result.v1", unit="T78",
            registration_sha256=reg["_hash"], contract=env.contract, source=env.base.source_evidence,
            trials=rows, replays=replay_checks,
            contact_channel_qualified=all(r["calibrated"] and r["reset_packet_matched"] and r["replay_exact"] for r in rows),
            primary_trials=16, full_reset_replays=16, actions=256, resets=32,
            controlled_physics_steps=2560, native_reset_settling_steps=64,
            additional_initialization_physics_steps=0,
            scientific_admission=False, controller_evaluation=False, training_updates=0,
            automatic_material_selection=False, floor_friction_measured=False,
            proprio_contact_feedback=False)
        save(out / "result.json", result)
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--ledger", type=Path, required=True)
    args = ap.parse_args()
    reg = read(args.registration)
    if reg["unit"] != "T78" or reg["registered_unix"] >= time.time():
        raise ValueError("prior T78 registration required")
    for path, expected in reg["pins"].items():
        if sha(ROOT / path) != expected:
            raise ValueError("registered bytes changed: " + path)
    c = validate_contract(read(ROOT / reg["config"]))
    if cases(c) != reg["cases"]:
        raise ValueError("registered cases changed")
    reg["_hash"] = sha(args.registration)
    budget = Budget(args.ledger, reg["_hash"], c["budget"])
    args.output.mkdir(parents=True, exist_ok=False)
    budget.data["runs"].append(dict(output=args.output.name, status="started"))
    budget.flush()
    try:
        run(reg, args.output, budget)
        budget.check()
        budget.data["runs"][-1]["status"] = "complete"
    except Exception as exc:
        budget.data["runs"][-1]["status"] = "failed"
        save(args.output / "failure.json", dict(type=type(exc).__name__, message=str(exc)))
        raise
    finally:
        budget.flush()


if __name__ == "__main__":
    main()
