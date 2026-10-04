# Checkpoints and experiment tracking

The training path separates model distribution from exact training continuation.
Model weights use `model.safetensors`. A resumable snapshot additionally retains
optimizer, gradient scaler, sampler cursor/permutation, scheduler, RNG and tracking
state in `trainer_state.pt`, restricted to tensors and primitive values and loaded
with `torch.load(..., weights_only=True)`. Safetensors alone does not restore an
optimizer or the next unread training batch.

## Snapshot contract

`training.checkpoints.save_snapshot` creates a new `step_00000042` directory under
the configured local spool. It writes into a unique partial directory, flushes
payloads, hashes them, writes the manifest and then renames the complete directory.
An exclusive step lock and exclusive file creation reject overwriting prior output.
Failed partial writes remain available for inspection; no automatic deletion occurs.
Directory publication is atomic on the same filesystem. Power-loss durability still
depends on the storage/filesystem; this is not a distributed transaction service.

| File | Purpose |
| --- | --- |
| `model.safetensors` | Dense model state tensors, detached and copied to CPU |
| `config.json` | Reviewed technical configuration and data/code hashes |
| `trainer_state.pt` | Trusted training continuation state; absent from inference export |
| `manifest.json` | Schema, kind, step, exact payload filenames, SHA256 and byte counts |
| `hub_receipt_<commit>.json` | Local acknowledgement of completed remote commit |

`load_snapshot(snapshot, model, trusted=True, expected_config=contract)` verifies
file sizes, hashes, schema and configuration before loading weights, then returns
the training state for the trainer to restore. The saved contract must equal
`config.json`. Trust means an owned or independently verified source: a checksum
detects corruption but cannot authenticate a malicious publisher. Exact continuation
also requires the same model/data/code/runtime contract and the trainer's tested
deterministic execution path.

`export_inference` creates the same envelope without `trainer_state.pt`.
`load_weights` does not deserialize training state. Tied parameters are saved as
equal independent tensor values; the receiving architecture must recreate tying.
The present serializer is single-process, synchronous and unsharded. CPU copies,
optimizer state, hashing and upload time must be included in the actual GPU-host
memory/storage/throughput profile before selecting a large configuration.

## Opt-in Hugging Face durability

Hub sync is disabled by default and never starts on import. A training job must
explicitly configure its repository, branch, run path and environment-variable
credential name. Credentials are read only at the point of upload, never written
into a checkpoint or receipt. This example shows configuration fields, not a live
upload instruction:

```yaml
enabled: false
repo_id: null
revision: main
path_prefix: runs/experiment-id
token_env: HF_TOKEN
private_required: true
create_repo: false
```

`sync_snapshot(snapshot, config, refs=("latest", "final"))` validates an existing
snapshot and sends an exact file allowlist with optional `latest`/`best`/`final`
JSON references in one synchronous `HfApi.create_commit`. The caller, rather than
the adapter, decides which development metric qualifies a checkpoint as `best`.
The commit uses the observed branch head as `parent_commit` to detect concurrent
writes. Existing run/step paths are rejected. A returned immutable commit hash is
persisted in the local receipt only after success.

The first commit also creates `run_contract.json` with the configuration hash.
Subsequent uploads read this marker at the pinned parent commit and require the
same training contract before updating any references. A nonempty namespace with
no marker, or a different model/data/seed/evaluation contract, is rejected. Use a
unique `path_prefix` for each independent run; reusing a prefix for a fresh run
with an identical contract is still an operator error, not a new run identity.

All intermediate checkpoint files require local storage on the training host.
Hugging Face is the durable remote destination; the host spool is a staging and
failure-recovery area. No completed snapshot is automatically removed, including
after successful sync. Failed uploads raise and preserve the spool. An interrupted
response may mean the remote commit succeeded without a local receipt; inspect the
remote commit before retrying because overwrite prevention intentionally refuses
to replace the same run/step. Automatic retention and sharded checkpointing remain
future work.

Operational GPU experiments use the remote host spool and explicitly configured
private HF storage; tensor payloads are not returned to the workstation by the
metadata collector. Disposable correctness fixtures and short capacity profiles
may keep their checkpoints only in the remote spool, with that limited retention
scope recorded in the run. They are not reusable research checkpoints. Preserve
the metadata before an explicitly authorized runtime teardown. This exception
does not authorize deleting previous results, and no public model weights have
been released by this workflow.

Only reviewed configuration fields belong in the public payload: architecture,
numeric training settings, immutable source/code/data hashes and normalization
statistics. Raw data, broad manifests, host paths, local notes, environment dumps
and secrets are excluded. The adapters reject recognized secret/path fields and
credential-like values; this is defense in depth, not a substitute for an explicit
configuration allowlist. Extra files beside a checkpoint are never uploaded.

`download_snapshot` requires the complete immutable commit hash, downloads only
the checkpoint file allowlist and verifies the manifest. It does not resolve a
moving branch or a `latest` reference automatically, and downloading does not
itself authorize trusted full resume. Hub cache symlinks are materialized into an
owned staging folder before verification. Keep the commit receipt with the run.

## W&B scalar tracking

`training.tracking.Tracker` supports `disabled`, explicit `offline`, and explicit
`online` modes. Disabled mode never initializes the SDK. It accepts finite scalar
metrics and reviewed configuration, with source, git, console, system-statistics
and machine-metadata capture disabled. The full resolved Hydra configuration stays
in the local run directory, outside the uploaded payload.

The generated run ID is exposed by `state_dict()` for checkpoint persistence.
Resume requires the matching persisted ID; online resume uses `resume="must"` so
a missing run cannot silently become a new run. Offline mode writes local records;
it does not guarantee reconstruction of a previous server-side history and does
not perform a later sync on its own. The caller retains the prior logging step and
continues training from the verified checkpoint step.

## Validation boundary

Local tests exercise actual safetensors serialization, tied-weight loading,
optimizer/RNG exact continuation, metadata/overwrite/corruption guards, simulated
Hub commit failure, coherent reference commits, pinned downloads and W&B adapter
contracts. Mocked Hub and W&B tests cover adapter contracts independently of
network access. They do not establish upload bandwidth, quota or distributed
recovery.

The integrated Hydra entry point has also executed short public-data CPU training
and exact snapshot continuation, plus a real W&B offline run. Offline SDK execution
does not establish successful W&B online resume.

On 2026-09-10, an authorized single-GPU drill also completed real private HF sync
at steps 4 and 8. Step 4 was downloaded into a fresh remote cache using its full
immutable commit hash and verified by SHA256. A fresh process resumed to step 8:
all 42 final model-state tensors were bitwise equal, with identical continuation
loss, learning rate and AMP scale. Only metadata and commit receipts were collected
to the workstation. This validates the tested synchronous recovery path; it does
not establish multi-node recovery, long-run reliability or W&B online resume.
See the [GPU validation record](gpu_validation.md) for runtime and scope.

API references: [Safetensors PyTorch API](https://huggingface.co/docs/safetensors/api/torch),
[Hub commit API](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.create_commit),
[immutable Hub downloads](https://huggingface.co/docs/huggingface_hub/guides/download),
[W&B initialization](https://docs.wandb.ai/models/ref/python/functions/init) and
[W&B resume semantics](https://docs.wandb.ai/models/runs/resuming).
