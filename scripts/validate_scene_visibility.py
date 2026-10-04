"""Register and replay a sensor-only blackout on a pinned native developer task.

This validates observation and physical-trace invariants. The cue-and-clock
control intentionally ignores current scene pixels, so unchanged task success
is expected and cannot establish a repaired task or learned dynamics utility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_po_clock import prepare
from aistheion.data import file_sha256
from aistheion.environments.po_audit import POAuditContract
from aistheion.environments.po_clock import CueClockPolicy
from aistheion.environments.po_policy import descriptor_plan, run_policy_episode
from aistheion.environments.po_pusht import make_native_adapter, render_target_cues
from aistheion.environments.po_visibility import (
    SceneBlackoutContract, apply_scene_blackout, visibility_diagnostic,
)
from aistheion.environments.pusht import array_hash


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def write_exclusive(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


class RecordedScenePolicy:
    """Forward only permitted sensors; record audit metadata outside the actor."""
    def __init__(self, policy, contract):
        self.policy, self.contract = policy, contract
        self.reset()

    def reset(self):
        self.policy.reset()
        self.observations = []

    def clear_memory(self):
        self.policy.clear_memory()

    def observe(self, rgb, proprio, previous_action, *, step_id):
        before = np.array(rgb, copy=True)
        after = apply_scene_blackout(rgb, observation_tick=step_id, contract=self.contract)
        if not np.array_equal(rgb, before) or np.shares_memory(after, rgb):
            raise ValueError("visibility transform mutated or aliased the original observation")
        panel_height = self.contract.cue_strip_height
        if not np.array_equal(before[:, :panel_height], after[:, :panel_height]):
            raise ValueError("visibility transform changed the cue strip")
        metadata = visibility_diagnostic(observation_tick=step_id, contract=self.contract)
        prop = np.array(proprio, copy=True)
        previous = np.array(previous_action, copy=True)
        rgb_hash, prop_hash, previous_hash = array_hash(after), array_hash(prop), array_hash(previous)
        record = {"tick": step_id, "input_sha256": array_hash(before),
            "actor_rgb_sha256": rgb_hash, "proprio_sha256": prop_hash,
            "previous_action_sha256": previous_hash,
            "cue_strip_sha256": array_hash(after[:, :panel_height]), "audit": metadata,
            "scene_zero": bool(np.all(after[:, panel_height:] == 0))}
        action = self.policy.observe(after, prop, previous, step_id=step_id)
        if (array_hash(after), array_hash(prop), array_hash(previous)) != (rgb_hash, prop_hash, previous_hash):
            raise ValueError("policy mutated its observed sensors")
        self.observations.append(record)
        return action


def trace_signature(result):
    """Exclude run identifiers; retain complete free-control transition evidence.

    The existing rollout API does not return scripted-prefix physical traces.
    Those are not included in this signature; consumed actor history and reset
    evidence are separately included in ``replay_signature`` below.
    """
    rows = []
    for row in result["records"]:
        source = row["native_transition"]
        trace = {key: value for key, value in source.items()
                 if key not in ("episode_id",)}
        # Distinct native episodes require distinct identities. Compare their
        # causal observation references in episode-relative coordinates while
        # retaining the referenced tick and ending/null semantics.
        for key in ("observation_id", "next_observation_id", "final_observation_id", "next_reset_observation_id"):
            if key not in trace or trace[key] is None:
                continue
            prefix = source["episode_id"] + ":"
            reference = trace[key]
            if not isinstance(reference, str) or not reference.startswith(prefix):
                raise ValueError("trace observation reference crosses the native episode")
            tick = reference[len(prefix):]
            if not tick.isdecimal() or str(int(tick)) != tick:
                raise ValueError("trace observation reference has an invalid tick")
            trace[key] = {"episode": "current", "tick": int(tick)}
        evaluation = {key: value for key, value in row["native_evaluator"].items()
                      if key not in ("episode_id",)}
        rows.append({"transition": trace, "native": evaluation, "task": row["task_evaluator"]})
    return canonical_sha(rows)


def replay_signature(episodes, comparisons):
    """Bind all consumed actor observations, reset evidence and free traces.

    A terminal next observation is recorded by the native trace but is not
    consumed by the actor after termination. No actor-consumption claim is made
    for that observation.
    """
    records = [{key: episode[key] for key in ("descriptor_sha256", "visibility_name",
        "visibility_contract", "actor_observations", "reset_evidence", "physical_signature", "final")}
        for episode in episodes]
    return canonical_sha({"episodes": records, "comparisons": comparisons})


def validate_replay_record(report):
    """Check loaded evidence against its stored signatures before comparison."""
    if report.get("status") != "passed":
        raise ValueError("comparison report did not pass")
    for episode in report["episodes"]:
        if trace_signature(episode) != episode["physical_signature"]:
            raise ValueError("comparison physical evidence does not match its signature")
    if replay_signature(report["episodes"], report["comparisons"]) != report["replay_signature"]:
        raise ValueError("comparison sensor/reset evidence does not match its signature")


def registered_inputs(args):
    clock, prototypes, _, families, audits = prepare(args.episode_manifest, args.family_manifest)
    visible = SceneBlackoutContract(windows=(), decision_tick=18, horizon=173)
    hidden = SceneBlackoutContract(windows=((22, 28), (96, 102)), decision_tick=18, horizon=173)
    source_files = set(clock["source_sha256"]) | {
        "scripts/validate_scene_visibility.py", "scripts/evaluate_po_clock.py",
        "src/aistheion/environments/po_visibility.py"}
    plan = {"kind": "native-scene-visibility-engineering-v1", "source_sha256": {
        name: file_sha256(ROOT / name) for name in sorted(source_files)},
        "native_source_sha256": clock["native_source_sha256"],
        "episode_manifest_sha256": clock["episode_manifest_sha256"],
        "family_manifest_sha256": clock["family_manifest_sha256"],
        "prototype_split": "train", "prototype_count": len(prototypes),
        "descriptors": [row["record_sha256"] for row in families["episodes"] if row["split"] == "dev"],
        "contracts": {"visible": visible.to_dict(), "blackout": hidden.to_dict()},
        "free_horizon": 155, "case_count": 8,
        "schedule_selection": "Fixed six-tick windows from existing train-only physical witness motion timing; two windows cover the existing two route timings. No new policy score used to choose the schedule.",
        "prior_outcomes_known": "Existing cue-clock train12/12 and dev4/4; not a new independent benchmark.",
        "criteria": ["same complete free-control physical/control signature under visible and blackout runs",
                     "same proprio/previous command and cue pixels at every actor observation",
                     "only fixed scene rectangle is zero during registered windows",
                     "unmasked observations remain byte-identical",
                     "both motion and observable scene recovery occur in recorded developer episodes"],
        "purpose": "qualify sensor transform and portable observation contract, not task difficulty",
        "trace_scope": "free-control native traces plus verified reset and all consumed actor history; excludes prefix hidden-physics traces and terminal actor consumption",
        "post_training_or_main_study": False}
    return plan, prototypes, families, audits, {"visible": visible, "blackout": hidden}


def run(args):
    plan, prototypes, families, audits, contracts = registered_inputs(args)
    if args.register_only:
        write_exclusive(args.registration, {"registered_unix": time.time(), "plan": plan})
        return {"status": "registered", "cases": plan["case_count"]}
    registration = json.loads(args.registration.read_text(encoding="utf-8"))
    if registration.get("plan") != plan or registration["registered_unix"] >= time.time():
        raise ValueError("a matching prior registration is required")
    report = {"status": "running", "registration": registration, "audits": audits,
        "registration_sha256": file_sha256(args.registration), "started_unix": time.time(),
        "execution": "local_native_cpu", "physics_engine_developed_here": False,
        "praxworld_connected": False, "task_repair_validated": False, "post_training_executed": False,
        "episodes": [], "comparisons": []}
    write_exclusive(args.output, report)
    adapter = None
    try:
        adapter = make_native_adapter(horizon=173)
        report["native_source"] = adapter.source_evidence
        report["native_contract"] = adapter.contract
        by_id = {row["family_id"]: row for row in families["families"]}
        descriptors = [row for row in families["episodes"] if row["split"] == "dev"]
        assets = {}
        for descriptor in descriptors:
            family = by_id[descriptor["family_id"]]
            if family["family_id"] not in assets:
                cues, evidence = render_target_cues(adapter, family["targets"], seed=family["family_seed"],
                                                   identity_prefix="visibility-cue-" + family["family_id"])
                if [row["full_resolution_rgb_sha256"] for row in evidence] != family["cue_assets_sha256"]:
                    raise ValueError("rendered cue assets differ from registered family")
                assets[family["family_id"]] = cues
            cues = assets[family["family_id"]]
            values = families["treatments"][descriptor["treatment"]]
            task_contract = POAuditContract(**{**values,
                "cue_windows": tuple(tuple(x) for x in values["cue_windows"]),
                "cue_roi": tuple(values["cue_roi"])})
            paired = {}
            for name, contract in contracts.items():
                policy = RecordedScenePolicy(CueClockPolicy(prototypes), contract)
                result = run_policy_episode(adapter, policy, family=family, descriptor=descriptor,
                    contract=task_contract, plan=descriptor_plan(families, descriptor), cues=cues,
                    free_horizon=155, intervention="full", episode_id=descriptor["episode_id"] + "-" + name)
                result.update(visibility_name=name, visibility_contract=contract.to_dict(),
                              actor_observations=policy.observations, physical_signature=trace_signature(result))
                paired[name] = result
                report["episodes"].append(result)
            left, right = paired["visible"], paired["blackout"]
            if left["physical_signature"] != right["physical_signature"]:
                raise ValueError("sensor-only blackout changed the physical/control trajectory")
            if len(left["actor_observations"]) != len(right["actor_observations"]):
                raise ValueError("paired observation lengths differ")
            masked = []
            recovered = []
            for a, b in zip(left["actor_observations"], right["actor_observations"]):
                tick = a["tick"]
                for key in ("tick", "input_sha256", "proprio_sha256", "previous_action_sha256", "cue_strip_sha256"):
                    if a[key] != b[key]:
                        raise ValueError("non-scene actor information changed")
                active = any(start <= tick < stop for start, stop in ((22, 28), (96, 102)))
                if active:
                    if not b["scene_zero"] or a["actor_rgb_sha256"] == b["actor_rgb_sha256"]:
                        raise ValueError("registered scene blackout did not hide scene pixels")
                    masked.append(tick)
                elif a["actor_rgb_sha256"] != b["actor_rgb_sha256"]:
                    raise ValueError("unmasked scene changed")
                elif tick in (28, 102):
                    recovered.append(tick)
            states = {row["native_evaluator"]["step_id"]: row["native_evaluator"]["state"]
                      for row in right["records"]}
            motion = []
            for tick in masked:
                if tick in states and tick - 1 in states:
                    motion.append(float(np.linalg.norm(np.asarray(states[tick][2:4]) - states[tick - 1][2:4])))
            if not masked or not recovered or not motion or max(motion) <= 0.1:
                raise ValueError("registered blackout lacked measured block motion or scene recovery")
            report["comparisons"].append({"descriptor_sha256": descriptor["record_sha256"],
                "physical_signature_equal": True, "physical_signature": left["physical_signature"],
                "masked_observation_ticks": masked, "recovered_ticks": recovered,
                "maximum_masked_tick_block_displacement": max(motion),
                "visible_success": left["final"]["success"], "blackout_success": right["final"]["success"]})
        report["replay_signature"] = replay_signature(report["episodes"], report["comparisons"])
        if args.compare_report:
            previous = json.loads(args.compare_report.read_text(encoding="utf-8"))
            validate_replay_record(previous)
            if previous["status"] != "passed" or previous["registration"] != registration:
                raise ValueError("comparison report is not a passed run of this registration")
            if previous["replay_signature"] != report["replay_signature"]:
                raise ValueError("fresh-process sensor/physical replay differs")
            report["fresh_process_replay_exact"] = True
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        if adapter is not None:
            adapter.close()
        report["finished_unix"] = time.time()
        report["elapsed_seconds"] = report["finished_unix"] - report["started_unix"]
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {key: report.get(key) for key in ("status", "elapsed_seconds", "fresh_process_replay_exact", "task_repair_validated")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("episode-manifest", "family-manifest", "registration"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-report", type=Path)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    if not args.register_only and (args.output is None or args.output.exists()):
        parser.error("execution requires a fresh --output")
    print(json.dumps(run(args)))


if __name__ == "__main__":
    main()
