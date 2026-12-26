# Remote source transport and metadata collection

The local checkout is the editing workspace. A remote job receives a fixed source
and configuration snapshot. Operational model weights and training state use the
GPU-host spool and configured private Hugging Face repository. Disposable
engineering fixtures/profiles can use remote-only tensor storage under a recorded
retention scope. Only approved small metadata files return to the workstation.

`scripts/remote.py` uses the Python standard library. Its Colab transport targets
the official released **google-colab-cli 0.6.0**, invoked inside Linux/WSL. It never
allocates a runtime, installs packages, starts training, stops a runtime, deletes a
remote directory, or downloads checkpoints. Runtime allocation and model execution
are separate operations requiring their own authorized scope.

## Local source bundle

Run from the repository root. Every output directory must be new:

```shell
python scripts/remote.py bundle --repo . --output-dir work/transport/source-v1
python scripts/remote.py upload-plan --bundle-dir work/transport/source-v1 --output-dir work/transport/plan-v1 --session existing-session
```

The first command writes a deterministic `source.tar`, file hash manifest and bundle
receipt. The second writes a reviewable plan and two standalone Python bootstrap
scripts. Neither command contacts Colab.

The source allowlist is intentionally small:

- `src/**/*.py`;
- Python, shell and PowerShell files beneath `scripts/`;
- JSON/YAML configuration beneath `configs/`;
- text/lock files beneath `requirements/`, when present;
- root `pyproject.toml` and `LICENSE`, when present.

The working directory `work`, folders whose names begin with an underscore, Git
metadata, hidden files, virtual environments, caches, credentials, dataset
binaries, weights, optimizer state and archives are excluded. Symlink/junction inputs in selected source paths are rejected. Public
source must be UTF-8 text and pass a credential-literal check. That check is defense
in depth; review the explicit manifest before uploading. It does not prove that
arbitrary code contains no sensitive information.

An optional `--job-json` records exactly these fields in the snapshot:

```json
{
  "job_id": "development-001",
  "entrypoint": "scripts/train.py",
  "overrides": ["train.steps=20", "output_root=/content/sensorimotor-results/development-001"]
}
```

This freezes a proposed command; it does not execute it. Tokens must not appear in
the job arguments or source configuration. Supply credentials directly to the remote
environment through the separately configured secret mechanism. Obtain datasets on
the remote host from approved, revision/hash-pinned sources; raw data is not bundled.

## Existing-session upload

Inspect the saved plan, then use the explicit transport action from the Linux/WSL
environment containing the pinned CLI:

```shell
python scripts/remote.py upload --plan work/transport/plan-v1/upload_plan.json --session existing-session --execute
```

The wrapper uses five operations: list `/content` in the named session, reserve a
new upload directory, upload one source archive, verify/extract it, and download its
small extraction acknowledgement. A missing session stops before upload. Every
command explicitly passes `-s`; no implicit session selection or allocation occurs.
The acknowledgement is required because kernel error output must not be mistaken
for successful extraction merely because a CLI process returned zero.

The generated extractor checks the complete archive SHA256, then every manifest
file's size/hash before writing. It rejects traversal, absolute/ambiguous paths,
duplicates, case collisions, links, special entries, unexpected file types and
oversized payloads. It never calls `tar.extractall`. A complete job is published to
a new directory; previous directories are never replaced. Files become read-only.
Unix modes are an operational guard, not isolation from a privileged root process.

Use a fresh job snapshot after code/config changes. Before a separately authorized
launch, run `verify-source --source <extracted-directory>` and execute Python with
bytecode writing disabled (`python -B ...` or `PYTHONDONTWRITEBYTECODE=1`). Job outputs,
datasets, caches and checkpoint spool must live **outside** the read-only source
directory. Verification rejects changed, missing and extra source files. No automatic
dependency installation or training launcher is hidden in the transport bootstrap.

Source tar bytes are reproducible for identical selected inputs; the upload directory
nonce and local plan paths are operational details, outside that archive identity.
SHA256 provides integrity against a known trusted digest, not publisher authentication.

## Metadata-only return

```shell
python scripts/remote.py status --session existing-session
python scripts/remote.py log --session existing-session --lines 20
python scripts/remote.py collect --session existing-session --remote-run /content/sensorimotor-results/development-001 --output-dir work/remote_results/development-001-v1 --execute
```

`status` and `log` read an explicit existing session. `log` displays session history;
it is distinct from the checked run-file collector and does not automatically save
or sanitize arbitrary console history. Avoid printing credentials in remote code.

The collector first runs a standalone metadata validator on the remote host. It
stages only known metrics/profile/runtime-probe/environment/data/code-hash/status
JSON, metric JSONL, bounded text logs and checkpoint/HF commit receipts into a fresh
export directory. It then downloads a small `collection_manifest.json`, validates
its paths/counts/byte limits, and downloads only the individual permitted files.
There is no return archive and no recursive download. Local files are hash-verified
before the collection is marked complete.

`model.safetensors`, `.pt/.pth`, trainer/optimizer state, raw dataset files, ZIP/TAR
archives, arbitrary JSON filenames, full `resolved_config.json`, symlinks, binary
content, recognized secrets and tensor-state dumps are rejected or excluded.
Optimizer names/hyperparameters may appear in technical metadata; optimizer state
may not. Default limits are 8 MiB per metadata file, 32 MiB total and 256 files.
Oversized/unsafe files fail before remote staging, leaving the original run intact.
Interrupted local collection remains under `.incoming` and has no completion receipt.
There is no automatic remote retention or deletion.

The portable building blocks `extract_bundle`, `stage_metadata`, `verify_collection`
and `collect_staged` can support a later SSH provider. An SSH connection, runtime
provisioner and paid training scheduler are not implemented by this module.

## Checkpoints, recovery and validation boundary

Remote training uses the existing [checkpoint adapter](checkpointing.md): safetensors
weights plus separately serialized trainer state, coherent HF commit and immutable
receipt. Hugging Face-to-GPU recovery uses the pinned commit directly. These transport
tools never bring those tensor payloads back to the workstation. A GPU host still
needs temporary checkpoint staging storage.

Local tests cover deterministic bundling, original-file preservation, corruption,
unsafe archive paths/entries, credential exclusion, read-only extraction, explicit
session commands, acknowledgement failure and metadata-only mocked collection.
Separately, the 2026-09-10 authorized execution completed actual Windows/WSL source
transfer to an existing Colab session, verified extraction, CUDA checks and
metadata-only collection. A private HF roundtrip restored an immutable checkpoint
on the GPU host and reproduced the final tensors in a fresh process. No Git push
or workstation checkpoint download was needed. The [GPU validation record](gpu_validation.md)
defines the tested matrix and limitations. Source transport success does not
establish research quality, performance on another provider or a frozen campaign
budget.

The pinned official CLI implementation accepts **single-file** `upload LOCAL REMOTE`
and `download REMOTE LOCAL`; its Contents API strips leading/trailing slashes before
forming the API path, and rejects directory downloads. The repository wrapper uses explicit
`/content/...` VM paths and supplies its own bundle/staging logic. [CLI 0.6 file commands](https://github.com/googlecolab/google-colab-cli/blob/v0.6.0/src/colab_cli/commands/files.py),
[Contents API implementation](https://github.com/googlecolab/google-colab-cli/blob/v0.6.0/src/colab_cli/contents.py).

`exec -s NAME -f FILE --timeout SECONDS` reads the script locally and sends it to the
existing kernel; the CLI sets `/content` as its execution directory. The wrapper's
bootstrap uses absolute paths and a bounded timeout. [CLI 0.6 execution implementation](https://github.com/googlecolab/google-colab-cli/blob/v0.6.0/src/colab_cli/commands/execution.py).
