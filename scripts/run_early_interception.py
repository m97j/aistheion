"""Prospectively registered, staged CPU execution for early interception."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
from importlib import metadata
import inspect
import json
import platform
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from aistheion.diagnostics.early_interception_design import compile_design
from aistheion.environments.early_interception import EarlyInterception,NativeBudget,write_new,require
from aistheion.environments.pusht import audit_installed_source
from aistheion.diagnostics.early_interception_audit import digest,validate_trace,check_pairs,load_record,retain_references

CONFIG=ROOT/"configs/evaluation/early_interception_v1.json"
PLAN=ROOT/"configs/evaluation/early_interception_t86_plan_v1.json"
SOURCES=[
 "src/aistheion/environments/early_interception.py",
 "src/aistheion/diagnostics/early_interception_audit.py",
 "src/aistheion/diagnostics/early_interception_design.py",
 "src/aistheion/environments/pusht.py",
 "src/aistheion/environments/dynamic_pusht.py",
 "src/aistheion/environments/contact_materials.py",
 "scripts/run_early_interception.py","tests/test_early_interception.py",
 "configs/evaluation/early_interception_v1.json",
 "configs/evaluation/early_interception_t86_plan_v1.json",
 "work/native_cpu_20260911/run.py",
]
def read(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def relative(p): return Path(p).relative_to(ROOT).as_posix()


def runtime():
    import pymunk,pygame,pymunk.pygame_util
    audit=audit_installed_source()
    surface=pygame.Surface((512,512))
    points=[[0,0],[100,200],[511,511]]
    projected=[list(pymunk.pygame_util.to_pygame(tuple(p),surface)) for p in points]
    require(projected==points,"goal projection differs from registered x-right/y-down canvas")
    packages={d.metadata["Name"]:d.version for d in metadata.distributions() if d.metadata["Name"]}
    binaries={}
    for module in (pymunk,pygame,np):
        base=Path(inspect.getfile(module)).parent
        for p in sorted(base.glob("*.pyd")):
            binaries[str(p)]=digest(p)
    return dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,
        packages=dict(sorted(packages.items())),native_binaries=binaries,
        source_audit=audit,projection_points=points,projection_observed=projected,
        complete_environment_lock=False)


def register(unit, parent, label, registrant):
    require(not unit.exists(),"refuse to overwrite T86 unit")
    contract,plan=read(CONFIG),read(PLAN)
    compiled=compile_design(contract,plan)
    cases=[c for c in compiled["cases"] if c["split"]=="development"]
    require(parent.is_relative_to(ROOT/"work/research"),"local predecessor required")
    ancestry=parent/"lineage_plan_v1.json"
    pins=(read(ancestry)["pins"] if ancestry.exists()
          else read(parent/"registration_v1.json")["parent_pins"])
    for name,sha in read(parent/"artifact_manifest_v1.json").items():
        if name not in ("README.md","NOTES.md"): pins[name]=sha
    pins[relative(parent/"artifact_manifest_v1.json")]=digest(parent/"artifact_manifest_v1.json")
    for name,sha in pins.items(): require(digest(ROOT/name)==sha,"parent changed: "+name)
    rt=runtime()
    require(rt["source_audit"]["verified_source_sha256"]==contract["backend"]["source_sha256"],"backend drift")
    reg=dict(unit=label,registrant=registrant,status="REGISTERED_BEFORE_NATIVE",
        created_utc=datetime.now(timezone.utc).isoformat(),
        execution_plan_template_unit=plan["unit"],predecessor=relative(parent),
        contract_sha256=digest(CONFIG),plan_sha256=digest(PLAN),cases=cases,
        source_pins={p:digest(ROOT/p) for p in SOURCES},parent_pins=pins,runtime=rt,
        conformance=dict(
            exact_matrix=["fresh reset/actual material and geometry","no-contact shared prefix",
                "paired fork pose/RGB/proprio","goal/access/mask and camera projection",
                "substep event latch (unit tests; physical hold later)","ended guard",
                "separate-process exact repetition","control clock/reset-step accounting"],
            native_schedule="Four cases to tick3 in primary process; repeat four only if primary passes. No reset for pure injected boundary tests. At most8resets used out of32allowed.",
            fail_policy="Any primary failure stops subsequent native phases. Preserve all four preregistered primary cases already collected, no favorable subset or extra attempt.",
            checks_before_native="Scoped unit tests must pass; this registration follows those tests."),
        stage_plan=plan,scientific_admission=False,old_trace_loader_compatible=False)
    unit.mkdir()
    write_new(unit/"registration_v1.json",reg)
    write_new(unit/"runtime_v1.json",rt)
    for name in ("README.md","NOTES.md"):
        (unit/(name+".before")).write_bytes((ROOT/name).read_bytes())
    print(json.dumps(dict(status="REGISTERED",unit=relative(unit),parent_pins=len(pins),native_resets=0)))


def verify_registration(unit):
    reg=read(unit/"registration_v1.json")
    for name,sha in reg["source_pins"].items(): require(digest(ROOT/name)==sha,"implementation changed: "+name)
    require(runtime()==reg["runtime"],"runtime differs from preregistration")
    return reg,digest(unit/"registration_v1.json")


def arrays_equal(left,right):
    return left.keys()==right.keys() and all(np.array_equal(left[k],right[k]) for k in left)


def run_phase(unit,phase):
    reg,identity=verify_registration(unit)
    cases=reg["cases"]
    budget=NativeBudget(reg["stage_plan"],unit/"budget_v1.json")
    outdir=unit/phase
    require(not outdir.exists(),"phase already attempted; no overwrite/retry")
    outdir.mkdir()
    entries=[]
    def rollout(case,commands,label,stage,ticks=20):
        index=len(entries)
        stem=outdir/f"{index:04d}_{label}"
        require(not stem.with_suffix(".json").exists(),"attempt already exists")
        episode=EarlyInterception(case,budget,stage,f"opaque-{phase}-{index}")
        try:
            episode.reset()
            while not episode.ended and episode.tick<ticks:
                episode.step(commands[episode.tick])
            record,arrays=episode.trace(),episode.arrays()
            record.update(identity_sha256=identity,stage=stage)
            count_before=dict(budget.state)
            episode.close()
            try:
                episode.step([0.,0.])
            except ValueError:
                pass
            else:
                raise ValueError("ended guard missing")
            require(budget.state==count_before,"ended guard consumed resources")
            record["post_close_action_rejected"]=True
            write_new(stem.with_suffix(".json"),record)
            np.savez_compressed(stem.with_suffix(".npz"),**arrays)
            entry=dict(case_id=case["case_id"],json=relative(stem.with_suffix(".json")),
                npz=relative(stem.with_suffix(".npz")),json_sha256=digest(stem.with_suffix(".json")),
                npz_sha256=digest(stem.with_suffix(".npz")))
            entries.append(entry)
            validate_trace(record,arrays,identity,case)
            return record,arrays,entry
        except Exception:
            write_new(stem.with_suffix(".error.json"),dict(case=case,traceback=traceback.format_exc(),
                                                          budget=budget.state))
            raise
        finally:
            episode.close()

    def previous(name):
        p=unit/name/"result.json"
        require(p.exists(),"required prior phase missing: "+name)
        result=read(p); require(result["status"]=="PASS","prior phase not PASS: "+name)
        return result

    result=dict(phase=phase,identity_sha256=identity,status="ERROR",entries=entries,
                scientific_admission=False)
    try:
        if phase.startswith("conformance"):
            if phase.endswith("repeat"): previous("conformance-primary")
            traces=[]
            for i,c in enumerate(cases):
                record,arrays,entry=rollout(c,np.zeros((20,2),np.float32),f"case{i}",
                                          "native_conformance",ticks=3)
                traces.append((record,arrays))
            checks=check_pairs(traces)
            result.update(checks=checks,status="PASS" if checks["passed"] else "CONFORMANCE_REJECTED")
        elif phase.startswith("hold"):
            previous("conformance-repeat")
            if phase.endswith("repeat"): previous("hold-primary")
            held=[]
            for i,c in enumerate(cases):
                record,arrays,entry=rollout(c,np.zeros((20,2),np.float32),f"case{i}","hold_and_delayed_prefix")
                held.append(dict(case_id=c["case_id"],metrics=record["metrics"]))
            passed=all(h["metrics"]["first_exit"] is not None
                       and h["metrics"]["first_exit"]["time"]<1. for h in held)
            result.update(held=held,status="PASS" if passed else "HOLD_WINDOW_REJECTED")
        elif phase=="search":
            previous("hold-repeat")
            segments=reg["stage_plan"]["search"]["segments"]
            def expand(vector):
                commands=np.zeros((20,2),np.float32)
                for segment,pair in zip(segments,np.asarray(vector,dtype=np.float32).reshape(5,2)):
                    commands[segment[0]:segment[1]]=pair
                return commands
            def cem(group,seed,stage,name):
                rng=np.random.Generator(np.random.PCG64(seed))
                population=np.vstack([np.zeros((1,10)),rng.uniform(-.4,.4,(31,10))]).astype(np.float32)
                best=None; history=[]
                for generation in range(3):
                    scored=[]
                    for j,vector in enumerate(population):
                        records=[]
                        for c in group:
                            record,_,entry=rollout(c,expand(vector),f"{name}_g{generation}_c{j}",stage)
                            records.append((record,entry))
                        rank=min(tuple(r["metrics"]["rank"]) for r,_ in records)
                        candidate=dict(vector=vector.tolist(),rank=list(rank),entries=[e for _,e in records],
                                       generation=generation,candidate=j)
                        history.append(candidate);scored.append((rank,j,vector.copy(),candidate))
                        if best is None or rank>tuple(best["rank"]):best=candidate
                    if generation<2:
                        elite=sorted(scored,key=lambda row:row[0],reverse=True)[:8]
                        vectors=np.stack([row[2] for row in elite]).astype(np.float64)
                        samples=rng.normal(vectors.mean(0),np.maximum(vectors.std(0,ddof=0),.04),(31,10))
                        population=np.vstack([best["vector"],np.clip(samples,-.4,.4)]).astype(np.float32)
                return dict(best=best,history=history)
            privileged={}
            for i,c in enumerate(cases):
                privileged[c["case_id"]]=cem([c],851000+i//2,"privileged_per_case_search",f"priv{i}")
            common={}
            for i in range(2):
                pair=cases[2*i:2*i+2]
                common[pair[0]["family_id"]]=cem(pair,852000+i,"joint_common_search",f"common{i}")
            result.update(status="PASS",privileged=privileged,common=common,
                          note="Search execution finished; PASS here does not assert competence.")
        elif phase.startswith("replay"):
            search=previous("search")
            if phase.endswith("repeat"):previous("replay-primary")
            specs=[]
            for c in cases:
                specs.append((c,search["privileged"][c["case_id"]]["best"]["vector"],"privileged"))
            for i in range(2):
                pair=cases[2*i:2*i+2]
                for c in pair: specs.append((c,search["common"][c["family_id"]]["best"]["vector"],"common"))
                for donor in pair:
                    for c in pair:specs.append((c,search["privileged"][donor["case_id"]]["best"]["vector"],"donor"))
            for i,(c,vector,label) in enumerate(specs):
                commands=np.zeros((20,2),np.float32)
                for interval,pair in zip(reg["stage_plan"]["search"]["segments"],np.asarray(vector).reshape(5,2)):
                    commands[interval[0]:interval[1]]=pair
                rollout(c,commands,f"{label}{i}","winner_and_donor_replay")
            result["status"]="PASS"
        else:
            raise ValueError("unknown execution phase")

        if phase.endswith("repeat") and result["status"]=="PASS":
            primary=previous(phase.replace("repeat","primary"))
            require(len(primary["entries"])==len(entries),"repeat count")
            for a,b in zip(primary["entries"],entries):
                case=next(c for c in cases if c["case_id"]==a["case_id"])
                x,xa=load_record(ROOT,a,identity,case); y,ya=load_record(ROOT,b,identity,case)
                require(x==y and arrays_equal(xa,ya),"separate-process repeat differs")
            result["repeat_exact"]=True
    except Exception:
        result.update(status="ERROR",traceback=traceback.format_exc())
    finally:
        result["budget"]=budget.state
        write_new(outdir/"result.json",result)
    print(json.dumps({k:result[k] for k in ("phase","status","budget","scientific_admission")}))
    if "checks" in result:print(json.dumps(result["checks"]))
    if result["status"]=="ERROR":raise SystemExit(1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["register","conformance-primary","conformance-repeat",
        "hold-primary","hold-repeat","search","replay-primary","replay-repeat"])
    p.add_argument("--unit",type=Path,required=True)
    p.add_argument("--parent",type=Path)
    p.add_argument("--label")
    p.add_argument("--registrant")
    args=p.parse_args();unit=args.unit.resolve()
    require(unit.is_relative_to(ROOT/"work/research"),"local research unit required")
    if args.phase=="register":
        if args.parent is None or not args.label or not args.registrant:
            p.error("register requires --parent, --label and --registrant")
        register(unit,args.parent.resolve(),args.label,args.registrant)
        return
    lock=unit/"execution.lock"
    with lock.open("x",encoding="utf-8") as f:f.write(args.phase)
    try:run_phase(unit,args.phase)
    finally:lock.unlink()


if __name__=="__main__":main()
