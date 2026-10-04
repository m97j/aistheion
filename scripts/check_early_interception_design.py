"""Check the prospective contract without importing native simulation packages."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aistheion.diagnostics.early_interception_design import compile_design


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=Path("configs/evaluation/early_interception_v1.json"))
    parser.add_argument("--plan", type=Path, default=Path("configs/evaluation/early_interception_t86_plan_v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compile_design(json.loads(args.contract.read_text(encoding="utf-8")),
                            json.loads(args.plan.read_text(encoding="utf-8")))
    if any(name == "pymunk" or name.startswith("stable_worldmodel") for name in sys.modules):
        raise RuntimeError("native backend imported during static design check")
    result["native_backend_imported"] = False
    result["input_sha256"] = {
        args.contract.as_posix(): hashlib.sha256(args.contract.read_bytes()).hexdigest(),
        args.plan.as_posix(): hashlib.sha256(args.plan.read_bytes()).hexdigest()}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("cases", "input_sha256")}))


if __name__ == "__main__":
    main()
