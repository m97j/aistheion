"""Prepare/audit local data. Never downloads public data or invents provenance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aistheion.data import audit_manifest, convert_libero_hdf5, inspect_libero_hdf5
from aistheion.fixtures import generate_fixture_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixture", help="generate engineering-only CueReach episodes")
    fixture.add_argument("--output-dir", type=Path, required=True)
    fixture.add_argument("--episodes", type=int, default=24)
    fixture.add_argument("--horizon", type=int, default=32)
    fixture.add_argument("--seed", type=int, default=0)
    fixture.add_argument("--image-size", type=int, default=32)
    fixture.add_argument("--cue-steps", type=int, default=3)
    audit = commands.add_parser("audit")
    audit.add_argument("manifest", type=Path)
    inspect = commands.add_parser("inspect-libero")
    inspect.add_argument("source", type=Path)
    convert = commands.add_parser("convert-libero")
    convert.add_argument("source", type=Path)
    convert.add_argument("--output-dir", type=Path, required=True)
    convert.add_argument("--split-map", type=Path, required=True, help="JSON demo_name -> {group_id,split}; split before windowing")
    convert.add_argument("--source-url", required=True)
    convert.add_argument("--source-revision", required=True)
    convert.add_argument("--license", required=True, help="Explicit source license status, including unresolved conflicts")
    convert.add_argument("--license-notes", default="User supplied; code and dataset licenses require separate source review.")
    convert.add_argument("--dt", type=float, required=True, help="Explicit control period; generated timestamps are marked synthetic")
    convert.add_argument("--rgb-key", default="agentview_rgb")
    convert.add_argument("--proprio-keys", nargs="+", default=["robot0_joint_pos", "robot0_gripper_qpos"])
    args = parser.parse_args()
    if args.command == "fixture":
        manifest = generate_fixture_dataset(args.output_dir, args.episodes, args.horizon, args.seed, args.image_size, args.cue_steps)
        print(json.dumps({"manifest": str(manifest), "audit": audit_manifest(manifest)}, indent=2))
    elif args.command == "audit":
        report = audit_manifest(args.manifest)
        print(json.dumps(report, indent=2))
        if not report["valid"]:
            raise SystemExit(1)
    elif args.command == "inspect-libero":
        print(json.dumps(inspect_libero_hdf5(args.source), indent=2))
    else:
        with args.split_map.open(encoding="utf-8") as handle:
            split_map = json.load(handle)
        manifest = convert_libero_hdf5(args.source, args.output_dir, split_map=split_map, source_url=args.source_url, source_revision=args.source_revision, license=args.license, license_notes=args.license_notes, dt=args.dt, rgb_key=args.rgb_key, proprio_keys=tuple(args.proprio_keys))
        print(json.dumps({"manifest": str(manifest), "audit": audit_manifest(manifest)}, indent=2))


if __name__ == "__main__":
    main()
