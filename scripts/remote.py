"""Bounded source transport and metadata collection; no runtime allocation/training."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.remote.bundle import create_bundle, extract_bundle, verify_extracted
from aistheion.remote.metadata import stage_metadata, collect_staged
from aistheion.remote.colab import upload_plan, execute_upload_plan, collect_colab, session_status, session_log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bundle = commands.add_parser("bundle", help="Create a new local source archive; no remote action")
    bundle.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    bundle.add_argument("--output-dir", required=True)
    bundle.add_argument("--job-json", help="Reviewed job_id/entrypoint/overrides JSON; never credentials")
    extract = commands.add_parser("extract", help="Verify and extract on the target host; does not launch")
    extract.add_argument("--archive", required=True)
    extract.add_argument("--destination", required=True)
    extract.add_argument("--sha256", required=True)
    verify = commands.add_parser("verify-source")
    verify.add_argument("--source", required=True)
    plan = commands.add_parser("upload-plan", help="Write commands/bootstrap locally; does not upload")
    plan.add_argument("--bundle-dir", required=True)
    plan.add_argument("--output-dir", required=True)
    plan.add_argument("--session", required=True)
    plan.add_argument("--remote-root", default="/content/aistheion")
    plan.add_argument("--executable", default="colab")
    upload = commands.add_parser("upload", help="Explicitly upload to an existing session; never starts training")
    upload.add_argument("--plan", required=True)
    upload.add_argument("--session", required=True)
    upload.add_argument("--execute", action="store_true", required=True)
    stage = commands.add_parser("stage-metadata", help="Stage only checked metadata on the current host")
    stage.add_argument("--run-root", required=True)
    stage.add_argument("--output-dir", required=True)
    local = commands.add_parser("collect-local", help="Copy an already staged metadata-only directory")
    local.add_argument("--source", required=True)
    local.add_argument("--output-dir", required=True)
    collect = commands.add_parser("collect", help="Explicit existing-session metadata-only download")
    collect.add_argument("--session", required=True)
    collect.add_argument("--remote-run", required=True)
    collect.add_argument("--output-dir", required=True)
    collect.add_argument("--executable", default="colab")
    collect.add_argument("--execute", action="store_true", required=True)
    for name in ("status", "log"):
        command = commands.add_parser(name, help="Read an explicitly named existing session")
        command.add_argument("--session", required=True)
        command.add_argument("--executable", default="colab")
        if name == "log":
            command.add_argument("--lines", type=int, default=20)
    args = parser.parse_args()
    if args.command == "bundle":
        job = json.loads(Path(args.job_json).read_text(encoding="utf-8")) if args.job_json else None
        result = create_bundle(args.repo, args.output_dir, job=job)
    elif args.command == "extract":
        result = extract_bundle(args.archive, args.destination, args.sha256)
    elif args.command == "verify-source":
        result = verify_extracted(args.source)
    elif args.command == "upload-plan":
        result = upload_plan(args.bundle_dir, args.output_dir, session=args.session,
                              remote_root=args.remote_root, executable=args.executable)
    elif args.command == "upload":
        execute_upload_plan(args.plan, session=args.session)
        result = {"state": "transport-commands-finished", "training_started": False}
    elif args.command == "stage-metadata":
        result = stage_metadata(args.run_root, args.output_dir)
    elif args.command == "collect-local":
        result = collect_staged(args.source, args.output_dir)
    elif args.command == "collect":
        result = collect_colab(session=args.session, remote_run=args.remote_run, output_dir=args.output_dir, executable=args.executable)
    elif args.command == "status":
        session_status(session=args.session, executable=args.executable)
        return
    else:
        session_log(session=args.session, lines=args.lines, executable=args.executable)
        return
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
