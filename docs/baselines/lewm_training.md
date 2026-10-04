# Recoverable LeWM training adapter

`scripts/train_lewm.py` trains the pinned author LeWM model and objective with
explicit data order, learning-rate schedule and complete single-process recovery.
It is an **instrumented PyTorch adapter**, not the unmodified Lightning trainer,
a full published-baseline reproduction, or a control-success result. The original
source checkout stays unchanged. See the [source/data fidelity record](lewm.md).

## Preserved scientific components

- The verified HDF5 source revision is
  `35d4eee6bf559d6c6930c4a55c1f1fba41030039` of
  [LeWM](https://github.com/lucas-maes/le-wm/tree/35d4eee6bf559d6c6930c4a55c1f1fba41030039).
  All twelve recipe assets must pass their SHA256 checks before model import.
- The scratch ViT-tiny/224/14 constructor uses the inspected
  stable-pretraining0.1.6 factory arguments. The author JEPA, predictor, action
  encoder, BatchNorm projectors, SIGReg and exact `lejepa_forward` are imported
  from that pinned source. No pretrained weights are loaded.
- Each example contains four RGB observations separated by five raw steps.
  All twenty actions are normalized before reshaping into four action blocks of
  width10. The final observation remains an online target; author BatchNorm and
  its training-time coupling across flattened batch/time are retained.
- Action statistics are the source's full-column FP32 mean and unbiased standard
  deviation after removing rows containing NaN. The source replaces normalized
  boundary NaNs in the forward function. No train-only normalization claim is made.
- The0.9/0.1 split uses the source's seeded permutation and round-robin fractional
  rounding. Train and validation clips are disjoint indices, but overlapping
  windows from the same episode can occur in both. The resulting validation
  losses are **dependent development diagnostics**, not held-out generalization.

The sampler matches a zero-worker PyTorch DataLoader with the original shared
split/loader generator, shuffle and `drop_last=True`, including the loader's
base-seed draw and RandomSampler's final empty-tail RNG consumption. It stores
epoch, permutation, cursor and generator state. Tests compare multiple complete
epochs against that DataLoader. The original six-worker prefetch pipeline and its
worker RNG trajectory are not reproduced.

## Schedule and operational differences

The inspected stable-pretraining0.1.6 wheel's `Module.training_step` uses manual
optimization and calls `scheduler.step()` after every optimizer update.
Consequently, the source's `interval="epoch"` metadata does not describe the
actual scheduler call frequency in that dependency version. The adapter follows
the actual call path. The schedule is

```text
lr(s) = base_lr * s / warmup_steps                         if s < warmup_steps
        base_lr * (1 + cos(pi*(s-warmup)/(total-warmup)))/2 otherwise
```

The initial optimizer update uses learning rate0; the scheduler then advances.
BatchNorm buffers and Adam moments can change on that first update even when
parameters do not. This is recorded rather than silently replacing the source
warmup with a nonzero initial rate.

By default, `total = 100 * floor(train_clip_count / batch_size)` and
`warmup = max(1, floor(0.01 * total))`. A48-update diagnostic stop does **not**
compress100 source epochs into48 updates. The optional `--schedule-steps` creates
an explicitly labelled schedule adaptation. A small gradient/parameter change
during the original long warmup is not itself proof of optimizer failure.

Source optimizer values are AdamW learning rate`5e-5`, weight decay`1e-3`, and norm
clipping at1.0. The adapter fixes `foreach=False`, deterministic kernels and TF32
off; these are numerical implementation choices beyond the original runtime's
implicit defaults. It explicitly seeds model construction, Python, NumPy and
Torch. The original Manager's late default seed does not establish the same
initialization trajectory. FP32 and BF16 mixed precision are supported; FP16 and
distributed state are not registered for this external baseline adapter.

The original Lightning Manager, object-pickle callback and full validation loop
are replaced. This is an operational alternative, not evidence that the original
callback necessarily fails: that callback serializes JEPA, not the dataset's
normalizer closure. Original-trainer execution and round-trip checks must have
their own evidence.

The inspected dependency wheel SHA256 is
`05d91fa28a445ee916054122bc468ed6918356a88f37f1c2976f66d050b2ca95`.
Its scheduler source SHA256 is
`e0be3763e196f34702714066a05fca739d11bf3f1d1938761356aa98676c15ea`,
optimizer factory source SHA256 is
`f93c7cec8daa18ee6add6b99dfc13cde3241227ee15b039fde61ce28ce5cb00c`,
and Module source SHA256 is
`73c2cdc653aeeef2976b91c9e4aeb0f5f2ffc17fdfa477e4ee5b496bb8627a41`.
These identify the inspected code; they do not substitute for a complete
historical environment lock.

## Bounded execution and fresh-process recovery

Use an already acquired source/data pair on the execution host. Dependencies
match the author-model probe: a compatible Torch/Torchvision pair, Transformers,
Einops, NumPy, h5py, hdf5plugin and safetensors. The script performs no download,
installation, runtime allocation or authentication.

The adapter currently requires the repository layout: its constructor bridge
loads `scripts/validate_lewm_model_gpu.py` relative to `src/`. Use an editable
checkout or the complete verified source bundle. A wheel containing only the
Python package does not include that bridge and is not a supported deployment.

```bash
python scripts/train_lewm.py \
  --source-dir /remote/acquired/source \
  --hdf5 /remote/acquired/data/pusht_expert_train.h5 \
  --acquisition-report /remote/metadata/acquisition.json \
  --output-dir /remote/runs/lewm-full-001 \
  --total-updates 48 --batch-size 128 --precision bf16-mixed \
  --checkpoint-every 24 --eval-every 24 --eval-batches 2 \
  --max-seconds 1800 --cpu-threads 8 --save-initial
```

For a recovery drill, run the same scientific arguments in a second new output
directory with `--stop-after 24`. Launch a **new process** with the same arguments,
a third new output directory, and
`--resume /remote/runs/lewm-first-001/checkpoints/step_00000024`.
Compare updates25–48, final model/regularizer tensors, optimizer, schedule, sampler
and all RNG state with the uninterrupted run. Timings and output locations are
not required to match. Do not change batch, schedule horizon, dependency versions,
source identity or evaluation contract during this test.

`--max-seconds` is checked between training updates and includes intervening
evaluation/checkpoint work after the update loop begins. It is not a process kill
timer and excludes initial source/model/data preparation and initial evaluation.
Use the repository's bounded remote job runner for an external wall-time limit.
There is no automatic batch shrinking or CUDA-to-CPU fallback. CPU execution
requires both `--device cpu` and `--allow-cpu`.

Each new output directory contains:

- `metadata.json`: source/data/runtime/normalization/training contracts, changes
  from upstream, validation, checkpoint receipts and final status.
- `metrics.jsonl`: every completed update, exact source clip indices, learning
  rate, loss, gradient norm, data/compute time and CUDA peak memory when applicable.
- `checkpoints/step_XXXXXXXX/`: immutable `model.safetensors`, `config.json`,
  `trainer_state.pt` and SHA256 manifest. Model tensors include both JEPA and
  SIGReg buffers. Trainer state contains optimizer, scheduler, sampler and
  Python/NumPy/Torch/CUDA RNG. BF16/FP32 have no GradScaler state.

The fixed bounded validation prefix runs in eval mode with isolated RNG. It
cannot consume training projection/dropout RNG or alter BatchNorm statistics.
SIGReg remains batch-dependent, so reported batch-averaged validation losses are
not a hypothetical single full-dataset SIGReg statistic. The script does not
select a scientific best model from these dependent diagnostic losses.

## Hub durability and evaluation loading

Hub uploads are disabled by default. To use an already authorized private
destination, add `--hub-enabled --hub-repo ORG/REPO --hub-prefix runs/UNIQUE`.
The existing checkpoint helper reads `HF_TOKEN` from the execution-host
environment, verifies that the repo is private, and synchronously uploads the
exact immutable snapshot with a commit receipt. It does not create a repo or
store credentials in metadata. Each completed diagnostic target can update
`latest` and `final`; no unsupported `best` claim is generated.

Checkpoint serialization and Hub transport preserve Python, NumPy, Torch and
CUDA RNG states on both success and failure. Random backoff or library imports
during an upload cannot alter the next training update. A transport failure
retains the complete local snapshot and the matching continuation RNG.

Keep the spool on the GPU host and retrieve metadata only. A failed sync leaves
the completed spool for recovery; it does not authorize deleting the runtime
before a required durable checkpoint is secured. Remote recovery must use the
existing immutable-commit download helper. Neither a mutable branch nor a
public untrusted trainer pickle is an accepted recovery identity.

The evaluator can load only safetensors without deserializing trainer state:

```python
from aistheion.baselines.lewm_training import load_snapshot_for_evaluation

model, normalization, contract = load_snapshot_for_evaluation(
    snapshot, source_dir, device="cuda"
)
action_mean = normalization["action"]["mean"]
action_std = normalization["action"]["std_unbiased"]
```

This returns the author JEPA in eval mode, including its original `get_cost`.
Before constructing the model or returning normalization, the loader verifies
the snapshot manifest, the recorded constructor source SHA256, and the exact
recorded Torch, Torchvision, Transformers and Einops package versions. Missing
or changed implementation identities fail explicitly; there is no override.
The manifest is checked again while loading weights, and the loaded configuration
must equal the one that passed the earlier checks.

Device, GPU model, Python version, thread count and deterministic/TF32 settings
are evaluation-run metadata rather than forced training-device matches. The
explicit `device` argument remains supported. This permits an intentional device
choice with the pinned implementation; it does not claim bitwise equality across
devices or numerical settings. Full training resume retains its stricter complete
training-contract comparison.

The actor owns permitted observation/goal preparation and must normalize raw
relative actions **before** stacking five actions. `preprocess_author_pixels`
accepts uint8`[T,C,H,W]` and exposes the registered RGB224 path. Loading weights
does not establish simulator action compatibility, planner fidelity, success or
partial-observation validity.

## Evidence boundary

Local tests exercise48 stochastic updates with BatchNorm, dropout and a random
projection regularizer, then compare fresh-process24→48 recovery bitwise across
model, optimizer, scheduler, sampler and RNG state. They also test source-style
sampler order, the initial zero learning rate, evaluation isolation, corruption
rejection, preservation of existing snapshots and RNG isolation when transport
consumes random values or fails. The focused suite passed 17 tests. These fixtures
establish the adapter's mechanisms independently of the CUDA execution below.

### Actual CUDA training and recovery

On 2026-09-10, the acquired author RGB224 data and scratch model completed a
BF16 mixed-precision, batch128 recovery drill on one Colab G4 GPU. An uninterrupted
48-update run was compared with a separate 24-update run followed by a new process
resuming that checkpoint through update 48. All **306 model and regularizer state
tensors were bitwise equal**, including buffers. The complete decoded trainer
state also matched bitwise: optimizer, scheduler, sampler and Python/NumPy/Torch/
CUDA RNG. The overlapping update trajectory matched; measured timing was not
required to be equal.

The executed complete source bundle, version 2, had SHA256
`68c6fd15a5fd8cfdee510421848952a9275a007d9e70a0c63f7455c91c8342ff`.
Its adapter checkpoints bind the source files, constructor, data identity,
normalization, split, runtime and learning settings in their strict contract.
This result validates the instrumented adapter's real author-model recovery; it
does not certify the separate original Lightning trainer's recovery.

For the uninterrupted run, the first 8 updates were excluded as **timing warmup**.
The remaining 40 updates measured:

| Measurement | Actual value |
|---|---:|
| Mean data preparation | 0.3925301256s/update |
| Mean compute, including device transfer | 0.1578155686s/update |
| Mean end-to-end training update | 0.5503456942s/update |
| Recorded peak allocated memory | 13,452,623,872 bytes, approximately 12.529GiB |
| Recorded peak reserved memory | 14,428,405,760 bytes, 13.4375GiB |

The timing means cover input preparation and the forward/backward/optimizer
update. Separately invoked evaluation, checkpoint serialization, source/data
setup and remote transfer are outside these per-update means; they must be added
when estimating a complete run. These are bounded pipeline measurements, not a
guarantee of sustained multi-day throughput or every cache/storage condition.

Timing warmup is distinct from **learning-rate warmup**. The original 100-epoch
horizon remained **1,393,300 optimizer updates**, with 13,933 warmup updates. The
48 completed updates are only its early warmup prefix. They establish execution,
memory, throughput and exact continuation, not convergence, a trained strong
baseline, generalization or learned control success. They do not freeze the
scientific training length or shared experiment budget.

### Actual Hub roundtrip

On 2026-09-10, the selected 24-update and 48-update adapter snapshots were uploaded
to the authorized private Hub destination. The 24-update snapshot was downloaded
by its immutable commit identity into a fresh cache on the GPU host, then resumed
in a new process through update 48. This used the preserved version2 source
bundle required by the checkpoint's strict training contract.

The Hub-recovered run matched the uninterrupted reference in all **306 model and
regularizer tensors**, including dtype, shape and values, and in the complete
decoded optimizer, scheduler, sampler and RNG state. Its overlapping update
trajectory also matched. The serialized `trainer_state.pt` file bytes differed;
the equality result concerns the loaded state, not byte identity of the Python
serialization container. Each transferred snapshot retained its own manifest
integrity checks. Weights and trainer payloads stayed on the GPU host and private
Hub; only metadata was retrieved to the local workstation. This establishes
durability and fresh-process recovery for those selected snapshots, independently
of the earlier repository-native Hub drill; it does not measure large-model
upload bandwidth or change the scientific completion boundary.

After the version2 CUDA drill, the evaluation loader gained the manifest,
constructor and implementation-version checks described above. Focused local
tests cover matching implementations, each dependency mismatch, missing runtime
identity and normalization tampering before model construction. This additional
loader guard does not change the historical training result or its source hash.
The updated loader then passed a separate CUDA check through the same 30-step
physical CEM execution. Its action/observation/environment trace matched the
previous loader's run. That check used source bundle
`84c317eaf40d8a03d06814f10a5d32c5a5faacc39cb33d8d46ab3279ac2e82b8`;
the earlier version2 recovery retains its own identity. The final integrated
local suite passed 515 tests with 3 conditional skips.
