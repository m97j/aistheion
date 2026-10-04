"""Offline, fail-closed retention of compatible engineering counterevidence.

A surviving finite screen is never scientific admission. A reference must be
one complete fixed policy or one donor sequence across both paired cases.
"""
import hashlib
import json
import math
from pathlib import Path
import numpy as np


class EvidenceError(ValueError):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_checked(root, relative, files):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or relative not in files:
        raise EvidenceError("unregistered or escaping evidence path")
    if hashlib.sha256(path.read_bytes()).hexdigest() != files[relative]:
        raise EvidenceError("evidence digest mismatch: " + relative)
    return path


def differences(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for k in sorted(set(a) | set(b)):
            name = prefix + "." + k if prefix else k
            result.extend([name] if k not in a or k not in b else differences(a[k], b[k], name))
        return result
    return [] if a == b else [prefix]


def retain_pair(target, references, required_units):
    """Evaluate already-validated source facts; the file loader establishes trust."""
    if len(required_units) != len(set(required_units)) or not required_units:
        raise EvidenceError("nonempty unique required reference units required")
    if type(target["raw_finite_screen"]) is not bool:
        raise EvidenceError("explicit boolean raw screen required")
    if not math.isfinite(target["margin"]) or target["margin"] < 0:
        raise EvidenceError("finite nonnegative margin required")
    seen = [r["unit"] for r in references]
    if len(seen) != len(set(seen)) or set(seen) - set(required_units):
        raise EvidenceError("duplicate or undeclared reference")
    evaluations, blockers = [], []
    complete = True
    by = {r["unit"]: r for r in references}
    for unit in sorted(required_units):
        ref = by.get(unit)
        if not ref or ref.get("verified") is not True:
            complete = False
            evaluations.append(dict(unit=unit, status="unverified", reason=(ref or {}).get("reason", "missing reference")))
            continue
        mismatch = differences(target["condition"], ref["condition"])
        if mismatch:
            complete = False
            evaluations.append(dict(unit=unit, status="incompatible", fields=mismatch))
            continue
        candidates = []
        for name, metrics in [("delayed", ref["delayed"]), *[(f"donor{d}", m) for d, m in enumerate(ref["common"])]]:
            if len(metrics) != 2 or len(target["immediate"]) != 2:
                raise EvidenceError("complete paired metrics required")
            if any(type(m["success"]) is not bool or not math.isfinite(m["cost"]) or m["cost"] < 0 for m in metrics + target["immediate"]):
                raise EvidenceError("finite nonnegative costs and boolean successes required")
            excess = [m["cost"] - own["cost"] for m, own in zip(metrics, target["immediate"])]
            comparable = all(m["success"] and e <= target["margin"] for m, e in zip(metrics, excess))
            candidates.append(dict(kind=name, comparable=comparable, excess=excess, metrics=metrics))
            if comparable:
                blockers.append(dict(unit=unit, kind=name))
        evaluations.append(dict(unit=unit, status="compatible_verified", candidates=candidates))
    survives = bool(target["raw_finite_screen"] and complete and not blockers)
    status = ("BLOCKED_RETAINED_REFERENCE" if blockers else
              "INCOMPLETE_EVIDENCE" if not complete else
              "RAW_SCREEN_FAILED" if not target["raw_finite_screen"] else
              "SURVIVES_FINITE_SCREEN_ONLY")
    return dict(friction=target["friction"], family_id=target["family_id"],
        raw_finite_screen=target["raw_finite_screen"], evidence_complete=complete,
        references=evaluations, blockers=blockers, status=status,
        retained_finite_screen=survives, scientific_admission=False)


def array_digest(array):
    x = np.ascontiguousarray(array)
    return digest(dict(dtype=x.dtype.str, shape=list(x.shape),
        bytes_sha256=hashlib.sha256(x.tobytes()).hexdigest()))


def load_source(root, entry):
    """Recheck archived metrics, provenance, repetitions and command identities."""
    root = Path(root); files = entry["files"]; base = entry["root"]
    for name in files:
        read_checked(root, name, files)
    def read(name):
        return json.loads(read_checked(root, name, files).read_text(encoding="utf-8"))
    reg = read(base + "/registration_v1.json")
    config = read(entry["config"]); report = read(base + "/run_v1/result.json")
    audit = read(base + "/verification_v1.json")
    if not (audit["audit_pass"] is True and audit["process_json_arrays_exact"] is True
            and audit["unit"] == reg["unit"] == report["unit"] == config["unit"] == entry["unit"]):
        raise EvidenceError("verified unit lineage required")
    if report["registration_sha256"] != files[base + "/registration_v1.json"]:
        raise EvidenceError("result is not bound to this registration")
    if reg["config"] != entry["config"] or reg["pins"][entry["config"]] != files[entry["config"]]:
        raise EvidenceError("config is not bound to registration")
    if not report["engineering_integrity"]:
        raise EvidenceError("engineering integrity not qualified")
    if (root/base/"run_v1/result.json").read_bytes() != (root/base/"run_v1_repeat/result.json").read_bytes():
        raise EvidenceError("repeated result differs")
    adapters = ["src/aistheion/environments/" + n for n in
        ("pusht.py", "dynamic_pusht.py", "contact_materials.py")]
    shared = dict(contract={k:config[k] for k in
        ("horizon","resolution","fork_tick","blackout","delayed_start","access","criteria","common_control")},
        action={k:config["controller"][k] for k in ("speed_limit","command_component_limit","target_mode","stopping")},
        geometry=config["geometry"], backend=report["source"],
        adapters={p:reg["pins"][p] for p in adapters})
    records = {}
    declared = {c["case_id"]:c for c in config["cases"]}
    for name in sorted(files):
        if "/run_v1/" not in name or not name.endswith(".npz"):
            continue
        record = read(name.removesuffix(".npz") + ".json")
        repeated = name.replace("/run_v1/", "/run_v1_repeat/")
        read_checked(root, repeated, files)
        read_checked(root, repeated.removesuffix(".npz") + ".json", files)
        if (root/name.removesuffix(".npz")).with_suffix(".json").read_bytes() != (root/repeated.removesuffix(".npz")).with_suffix(".json").read_bytes():
            raise EvidenceError("repeated trace differs")
        with np.load(root/name, allow_pickle=False) as a, np.load(root/repeated, allow_pickle=False) as b:
            if set(a.files) != set(b.files) or any(not np.array_equal(a[k],b[k]) for k in a.files):
                raise EvidenceError("repeated arrays differ")
            case = record["case"]
            if case != declared[case["case_id"]] or record["friction"] not in config["materials"]:
                raise EvidenceError("case or material outside contract")
            if a["commands"].shape != (24,2) or len(record["telemetry"]) != 25 or not record["full_horizon"]:
                raise EvidenceError("complete fixed horizon required")
            if not np.isfinite(a["commands"]).all() or np.max(abs(a["commands"])) > .40000001:
                raise EvidenceError("action bounds changed")
            for shape in record["material"]["after"]:
                if shape["friction"] != (0 if shape["body"] == "wall" else record["friction"]):
                    raise EvidenceError("physical material differs from label")
            state = record["telemetry"][-1]["state7"]; goal = case["goal_state"]
            distance = math.hypot(state[2]-goal[2],state[3]-goal[3])
            angle = abs(math.atan2(math.sin(state[4]-goal[4]),math.cos(state[4]-goal[4])))
            cost = math.hypot(distance,45*angle)
            score = record["metrics"]
            if max(abs(score["distance"]-distance),abs(score["angle"]-angle),abs(score["cost"]-cost)) > 1e-9:
                raise EvidenceError("endpoint metric mismatch")
            if score["success"] != (distance<=20 and angle<=math.pi/9):
                raise EvidenceError("endpoint success mismatch")
            if record["arm"]=="delayed" and np.any(a["commands"][:7]):
                raise EvidenceError("delayed hold prefix changed")
            records[record["key"]] = dict(case=case,friction=record["friction"],arm=record["arm"],
                metrics=score,reset=record["reset"],material=record["material"]["after"],
                goal_hash=array_digest(a["goal_rgb"]),
                hold_prefix={k:array_digest(a[k][:8 if k!="commands" else 7]) for k in ("rgb","proprio","commands")},
                fork_packet={k:array_digest(a[k][2]) for k in ("rgb","proprio")},
                commands_hash=array_digest(a["commands"]))
    expected = {f"m{int(mu)}_{case['case_id']}_{arm}"
        for mu in config["materials"] for case in config["cases"]
        for arm in ("immediate","delayed","hold","donor0","donor1")}
    if set(records) != expected or len(expected)!=80:
        raise EvidenceError("complete registered 80-trace reference set required")
    pairs=[]
    for pair in sorted(report["pairs"],key=lambda p:(p["friction"],p["family_id"])):
        cases=sorted([c for c in config["cases"] if c["family_id"]==pair["family_id"]],key=lambda c:c["case_id"])
        if len(cases)!=2:
            raise EvidenceError("complete pair required")
        keys=[f"m{int(pair['friction'])}_{c['case_id']}" for c in cases]
        own=[records[k+"_immediate"] for k in keys]
        delayed=[records[k+"_delayed"] for k in keys]
        if own[0]["fork_packet"] != own[1]["fork_packet"] or own[0]["goal_hash"]!=own[1]["goal_hash"]:
            raise EvidenceError("paired current packet mismatch")
        # Bind each donor to the source immediate sequence across both receiving cases.
        for d in range(2):
            for k in keys:
                if records[k+f"_donor{d}"]["commands_hash"] != own[d]["commands_hash"]:
                    raise EvidenceError("donor is not one common command sequence")
        conditions=dict(shared=shared, cases=cases,friction=pair["friction"],
            evidence=[{k:z[k] for k in ("case","reset","material","goal_hash","hold_prefix")} for z in delayed])
        metrics=[z["metrics"] for z in own]
        dmetrics=[z["metrics"] for z in delayed]
        common=[[records[k+f"_donor{d}"]["metrics"] for k in keys] for d in range(2)]
        margin=config["criteria"]["material_regret"]
        wait=all(z["success"] and z["cost"]-m["cost"]<=margin for z,m in zip(dmetrics,metrics))
        common_ok=any(all(z["success"] and z["cost"]-m["cost"]<=margin for z,m in zip(donor,metrics)) for donor in common)
        competence=all(m["success"] and records[k+"_hold"]["metrics"]["cost"]>0
            and m["cost"]<=.8*records[k+"_hold"]["metrics"]["cost"] for k,m in zip(keys,metrics))
        raw=bool(competence and pair["matched"] and not wait and not common_ok)
        if raw!=pair["finite_screen"] or wait!=pair["delayed_privileged_comparable"] or common_ok!=pair["bounded_common_comparable"]:
            raise EvidenceError("raw pair flags do not match archived metrics")
        pairs.append(dict(unit=entry["unit"],verified=True,friction=pair["friction"],
            family_id=pair["family_id"],condition=conditions,condition_sha256=digest(conditions),
            immediate=metrics,delayed=dmetrics,common=common,margin=margin,
            raw_finite_screen=raw,immediate_competent=competence))
    if len(pairs)!=8:
        raise EvidenceError("all eight material-pairs required")
    return dict(unit=entry["unit"],verified=True,pairs=pairs,files_verified=len(files),
        archival_audit_sha256=files[base+"/verification_v1.json"],
        source_lock_complete=report["source"]["complete_environment_lock"])


def evaluate_registry(root, registry):
    if registry.get("schema")!="aistheion.retained-references.v1":
        raise EvidenceError("unsupported registry schema")
    expected=registry["required_units"]
    units=[s["unit"] for s in registry["sources"]]
    if len(units)!=len(set(units)) or set(units)-set(expected) or len(expected)!=len(set(expected)):
        raise EvidenceError("duplicate or undeclared source")
    loaded={}
    for entry in registry["sources"]:
        try:
            loaded[entry["unit"]]=load_source(root,entry)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            loaded[entry["unit"]]=dict(unit=entry["unit"],verified=False,reason=str(exc))
    target=loaded.get(registry["target"])
    if not target or not target["verified"]:
        return dict(status="UNVERIFIED_TARGET",pairs=[],sources=list(loaded.values()),
            scientific_admission=False,raw_passes=None,retained_passes=0,
            new_native_actions=0,new_space_steps=0)
    results=[]
    for p in target["pairs"]:
        refs=[]
        for unit in expected:
            source=loaded.get(unit)
            if not source or not source["verified"]:
                refs.append(dict(unit=unit,verified=False,reason=(source or {}).get("reason","missing source")))
                continue
            matches=[q for q in source["pairs"] if (q["friction"],q["family_id"])==(p["friction"],p["family_id"])]
            refs.append(matches[0] if len(matches)==1 else dict(unit=unit,verified=False,reason="missing pair"))
        results.append(retain_pair(p,refs,expected))
    return dict(status="COMPLETE" if all(p["evidence_complete"] for p in results) else "INCOMPLETE_EVIDENCE",
        target=registry["target"],pairs=results,sources=list(loaded.values()),
        raw_passes=sum(p["raw_finite_screen"] for p in results),
        retained_passes=sum(p["retained_finite_screen"] for p in results),
        scientific_admission=False,new_native_actions=0,new_space_steps=0)
