"""Google Colab CLI 0.6 file transport into explicitly named existing sessions.

No command here allocates, stops, deletes, installs dependencies or starts training.
The CLI executable must be available inside the caller's Linux/WSL environment.
"""
import json
from pathlib import Path
import re
import subprocess
import uuid

from . import bundle, metadata


def _session(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name):
        raise ValueError("an explicit existing session name is required")
    return name


def _remote_root(path):
    if not isinstance(path, str) or not path.startswith("/content/"):
        raise ValueError("remote paths must be explicitly scoped below /content")
    bundle.safe_relative(path.removeprefix("/"))
    return path.rstrip("/")


def _bootstrap(*modules):
    # Source is embedded from this local reviewed implementation, never imported
    # from an unverified uploaded archive. No package installation is necessary.
    lines = ["import sys, types", "_pkg=types.ModuleType('_sm_transport')", "_pkg.__path__=[]",
             "sys.modules['_sm_transport']=_pkg"]
    for module in modules:
        source = Path(module.__file__).read_text(encoding="utf-8")
        leaf = module.__name__.split(".")[-1]
        lines += [f"_mod=types.ModuleType('_sm_transport.{leaf}')", "_mod.__package__='_sm_transport'",
                  f"sys.modules['_sm_transport.{leaf}']=_mod",
                  f"exec(compile({source!r}, {leaf+'.py'!r}, 'exec'), _mod.__dict__)"]
    return "\n".join(lines) + "\n"


def upload_plan(bundle_dir, output_dir, *, session, remote_root="/content/aistheion", executable="colab"):
    """Create reviewable command arrays and bootstrap files. Makes no remote call."""
    session, remote_root = _session(session), _remote_root(remote_root)
    source = bundle.no_symlink_chain(bundle_dir)
    receipt = json.loads(bundle._read_regular(source / "bundle_receipt.json"))
    archive = source / "source.tar"
    bundle.verify_bundle(archive, receipt["archive_sha256"])
    out = bundle.no_symlink_chain(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    nonce = uuid.uuid4().hex
    incoming = f"{remote_root}/incoming/{nonce}"
    job_label = receipt.get("job_id") or "source"
    destination = f"{remote_root}/jobs/{job_label}-{receipt['archive_sha256'][:16]}"
    reserve = out / "reserve_upload.py"
    reserve.write_text(_bootstrap(bundle) + "from pathlib import Path\n"
                       f"p=Path({incoming!r})\n_mod.no_symlink_chain(p)\np.mkdir(parents=True,exist_ok=False)\n"
                       "print('upload-directory-created; training-not-started')\n", encoding="utf-8")
    extract = out / "verify_extract.py"
    extract.write_text(_bootstrap(bundle) + f"_receipt=_mod.extract_bundle({incoming+'/source.tar'!r}, "
                       f"{destination!r}, {receipt['archive_sha256']!r})\n"
                       f"with _mod.Path({incoming+'/extraction_receipt.json'!r}).open('xb') as _out:\n"
                       "    _out.write(_mod.json_bytes(_receipt))\nprint(_receipt)\n", encoding="utf-8")
    ack_path = out / "extraction_receipt.json"
    commands = [[executable, "ls", "-s", session, "/content"],
                [executable, "exec", "-s", session, "--timeout", "60", "-f", str(reserve)],
                [executable, "upload", "-s", session, str(archive), f"{incoming}/source.tar"],
                [executable, "exec", "-s", session, "--timeout", "60", "-f", str(extract)],
                [executable, "download", "-s", session, f"{incoming}/extraction_receipt.json", str(ack_path)]]
    plan = {"schema_version": 1, "kind": "upload-source-only", "session": session,
            "archive_sha256": receipt["archive_sha256"], "remote_source": destination,
            "extraction_receipt": str(ack_path),
            "commands": commands, "training_started": False,
            "file_sha256": {str(path): bundle.sha256_bytes(path.read_bytes()) for path in [archive, reserve, extract]}}
    with (out / "upload_plan.json").open("x", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2)
    return plan


def execute_upload_plan(plan_path, *, session, runner=subprocess.run):
    """Execute a locally generated plan only after an explicit caller invocation."""
    session = _session(session)
    plan = json.loads(bundle._read_regular(Path(plan_path)))
    if plan.get("kind") != "upload-source-only" or plan.get("session") != session:
        raise ValueError("plan/session mismatch")
    commands = plan.get("commands", [])
    if len(commands) != 5 or [cmd[1] for cmd in commands] != ["ls", "exec", "upload", "exec", "download"]:
        raise ValueError("unexpected transport command sequence")
    ack_path = bundle.no_symlink_chain(plan["extraction_receipt"])
    if ack_path.exists() or commands[-1][-1] != str(ack_path):
        raise FileExistsError("receipt destination already exists or differs from plan")
    for path, expected in plan["file_sha256"].items():
        if bundle.sha256_bytes(bundle._read_regular(Path(path), bundle.MAX_BUNDLE_BYTES)) != expected:
            raise ValueError("plan input changed after review")
    for command in commands:
        if command[2:4] != ["-s", session] or not all(isinstance(arg, str) for arg in command):
            raise ValueError("every command must target the explicit session")
    # The plan itself is an executable local artifact and must remain trusted.
    # No shell parses command arguments; source upload never includes a job launch.
    results = []
    for command in commands:
        results.append(runner(command, check=True, shell=False, timeout=120))
    ack = json.loads(bundle._read_regular(ack_path, 64 * 1024))
    if ack.get("archive_sha256") != plan["archive_sha256"] or ack.get("state") != "source-verified-not-launched":
        raise ValueError("remote extraction acknowledgement does not match the source bundle")
    return results


def session_status(*, session, executable="colab", runner=subprocess.run):
    return runner([executable, "status", "-s", _session(session)], check=True, shell=False, timeout=60)


def session_log(*, session, lines=20, executable="colab", runner=subprocess.run):
    if type(lines) is not int or not 1 <= lines <= 1000:
        raise ValueError("log count must be between 1 and 1000")
    return runner([executable, "log", "-s", _session(session), "-n", str(lines)], check=True, shell=False, timeout=60)


def collect_colab(*, session, remote_run, output_dir, executable="colab", runner=subprocess.run):
    """Stage checked metadata remotely, then download only each validated index entry."""
    session, remote_run = _session(session), _remote_root(remote_run)
    target = bundle.no_symlink_chain(output_dir)
    target.mkdir(parents=True, exist_ok=False)
    incoming = target / ".incoming"
    incoming.mkdir()
    remote_export = f"/content/aistheion-metadata-{uuid.uuid4().hex}"
    script = target / "stage_metadata.py"
    script.write_text(_bootstrap(bundle, metadata) + f"print(_mod.stage_metadata({remote_run!r}, {remote_export!r}))\n",
                      encoding="utf-8")
    runner([executable, "ls", "-s", session, "/content"], check=True, shell=False, timeout=60)
    runner([executable, "exec", "-s", session, "--timeout", "60", "-f", str(script)], check=True, shell=False, timeout=120)
    index = incoming / metadata.COLLECTION_MANIFEST
    runner([executable, "download", "-s", session, f"{remote_export}/{metadata.COLLECTION_MANIFEST}", str(index)],
           check=True, shell=False, timeout=120)
    manifest = metadata.read_collection_manifest(index)
    for name in manifest["files"]:
        output = incoming / name
        output.parent.mkdir(parents=True, exist_ok=True)
        bundle.no_symlink_chain(output)
        if output.exists():
            raise FileExistsError(output)
        runner([executable, "download", "-s", session, f"{remote_export}/{name}", str(output)],
               check=True, shell=False, timeout=120)
    metadata.verify_collection(incoming)
    incoming.rename(target / "metadata")
    receipt = {"schema_version": 1, "session": session, "remote_run": remote_run,
               "file_count": len(manifest["files"]), "metadata_bytes": sum(x["bytes"] for x in manifest["files"].values()),
               "state": "metadata-collected", "weights_downloaded": False}
    with (target / "collection_receipt.json").open("xb") as handle:
        handle.write(bundle.json_bytes(receipt))
    return receipt
