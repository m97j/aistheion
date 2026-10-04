"""Apply a pinned retained-reference registry offline; never execute physics."""
import argparse
import json
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from aistheion.diagnostics.reference_retention import evaluate_registry


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","output"):ap.add_argument("--"+name,type=Path,required=True)
    args=ap.parse_args()
    plan=json.loads(args.plan.read_text(encoding="utf-8"))
    assert plan["unit"]=="T84"
    for name,h in plan["pins"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    registry=ROOT/plan["registry"]
    assert hashlib.sha256(registry.read_bytes()).hexdigest()==plan["registry_sha256"]
    result=evaluate_registry(ROOT,json.loads(registry.read_text(encoding="utf-8")))
    assert not any(n=="pymunk" or n.startswith("stable_worldmodel.envs") for n in sys.modules)
    result.update(unit="T84",plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        registry_sha256=plan["registry_sha256"],pins_verified=len(plan["pins"]),
        gpu_hours=0,training_updates=0)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps({k:result[k] for k in ("status","raw_passes","retained_passes")}))


if __name__=="__main__":main()
