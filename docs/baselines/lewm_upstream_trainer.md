# Bounded LeWM Lightning trainer execution

This path exercises the original pinned training entry point and installed
stable-pretraining/worldmodel packages. It complements the direct author-model
probe and the instrumented recovery adapter. These are distinct execution paths;
success in one does not certify the others.

`scripts/validate_lewm_upstream.py` verifies twelve source assets at
`35d4eee6bf559d6c6930c4a55c1f1fba41030039`, copies only those assets into a new
remote scratch directory, and invokes the original Hydra-wrapped `train.run`
function with the composed source configuration. It also checks selected
installed trainer, manager, scheduler, split and loader sources against the
published `stable-pretraining==0.1.6` and `stable-worldmodel==0.0.6` wheel hashes.
No original source file is edited. [Pinned training entry point](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/train.py)

## Observed CUDA execution on 2026-09-10

The original Lightning entry point completed the following independent runs on
one NVIDIA RTX PRO 6000 Blackwell Server Edition. Each used batch128,
`bf16-mixed`, the complete author dataset and the instrumented zero-worker
loader described below.

| Execution | Restored global step | Final global step | Outcome |
|---|---:|---:|---|
| Uninterrupted prefix | 0 | 48 | Finite updates and checkpoint export completed |
| First segment | 0 | 24 | Finite updates and checkpoint export completed |
| Fresh-process native Lightning resume | 24 | 48 | Optimizer/scheduler/loop checkpoint loaded; subsequent updates and export completed |

All three runs retained the actual 1,393,300-update scheduler horizon and
13,933-update warmup. Scheduler state resumed at step24 and ended at step48;
the corresponding learning rates were approximately `8.61265e-8` and
`1.72253e-7`. These are warmup-prefix execution results. They do not establish
convergence, useful control, or exact data-order/RNG recovery for the native
Lightning path.

The original object callback's own-model roundtrip was successful in every run.
The previously suspected closure-related model-pickle failure was **not
observed**. The uninterrupted48 object used in the original evaluator had SHA256
`997d1f4a0c97897ef8bb42df1d8451bca7267e749d8ef352f3b46091f939144b`.
Each roundtrip compares an export with its own generating model; it does not
assert equality between interrupted and uninterrupted training trajectories.
The trainer launcher SHA256 for these receipts was
`a74337517ec0e37292bfc8be9d5d95f3a458897a9ffd0d68ded57c36cd44094a`.

The original evaluator also completed both selected cases with this checkpoint:
source episodes1694/14327, starting at raw steps63/64. It retained CEM300
candidates,30 iterations,30 elites, horizon5, receding horizon5, action block5,
goal offset25 and budget50. Neither case met the source success rule: **0/2**.
This confirms the complete original model-to-planner-to-simulator execution
path on two cases, not the original50-episode score or a learned-control result.
The evaluator launcher SHA256 was
`1768ceb624cee400ef48c857da38424aa71aa0c1d8ca9a7473dd80260f1e0cb6`.

A separate48-update run using the original six-worker loader also completed
finite updates, checkpoint export and a successful own-object roundtrip. Its
full scheduler horizon was unchanged. This establishes loader execution on the
observed CUDA host; it does not establish compatibility with every worker start
method or platform. The zero-worker receipts above predate the expanded timing
telemetry, so they do not provide a matched worker-count speedup comparison.

Excluding the first eight updates for timing stabilization, the remaining40
updates had the following mean times. This exclusion concerns profiling only;
the learning-rate warmup still lasts13,933 updates.

| Measured component | Mean seconds per update |
|---|---:|
| Interbatch wait, transfer and trainer overhead | 0.006538 |
| Model computation and gradient instrumentation | 0.128565 |
| Batch-end scalar extraction and metadata output | 0.003218 |
| Complete training interval | 0.138321 |

Peak allocated/reserved CUDA memory was13,402,263,552/14,478,737,408 bytes,
approximately12.482/13.484GiB. Measured startup before training was5.386s,
including4.426s of sanity validation; startup excluding that recorded validation
was0.960s. The final validation took0.854s. Explicit native checkpoint save,
model CPU copy/safetensors export and export hashing took0.463s,0.050s and0.234s,
respectively.

The reported14.281s total spans probe-callback construction through explicit
checkpoint export and its receipt preparation. It excludes earlier process
imports, package/data auditing and later own-object reload verification; it is
not process wall time. Differences from the separate instrumented training
adapter are not a causal worker-count result: those paths, data-order handling
and timing boundaries differ. Long-run throughput and a matched worker-count
comparison remain unverified.

Six-worker evidence identities:

```text
Source bundle SHA256: 601e09cbac727ce7cf70ebf94d08ca9aa7f7728cca6e8372930e30e69c077ce9
Trainer script SHA256: fdcb9e3dac8efca9758cd296968efd4c988e6697acfe727ae2ff294b6bf05aee
Result JSON SHA256: a0c4dd606c418c905d421611c536e766e7646248f8a1224c10c43b7e3d6e55a5
```

## Schedule fidelity

The upstream optimizer configuration says `interval: epoch`, but the selected
stable-pretraining implementation uses manual optimization and calls its
scheduler's `step()` after each optimizer step. The scheduler defaults derive
their horizon from Lightning's `estimated_stepping_batches`. Consequently,
setting `trainer.max_steps=48` changes the learning-rate schedule; it does not
merely stop a faithful prefix early. [Published package source](https://pypi.org/project/stable-pretraining/0.1.6/)

The bounded launcher retains `max_epochs=100`, `max_steps=-1`, the complete
dataset and the original split. An added callback sets `trainer.should_stop`
after the requested absolute optimizer step. It reports the actual scheduler
horizon, warmup length, scheduler state and learning rate before each update.

The audited author dataset has 1,981,721 valid twenty-row clips.
The source fractional split produces 1,783,549 training and 198,172 validation
clips. At batch128 with training `drop_last=True`, the observed horizon is
13,933 updates per epoch, 1,393,300 total updates and 13,933 warmup updates.
The first optimizer update uses zero learning rate. A short prefix therefore
tests execution and scheduling, not convergence or useful control. These
counts were checked against the actual runtime and are not an approved
100-epoch compute allocation.

## Recorded operational changes

- A runtime Trainer subclass adds scalar telemetry, finite-gradient checks,
  an explicit stop boundary, one validation batch and remote checkpoint export.
- Seed3072 is applied before model construction and passed to Manager. The
  original source seeds its split/loader generator but omits Manager's seed.
- One CUDA device and `bf16-mixed` are explicit. The source's `bf16` alias is
  normalized; no AMP arithmetic is rewritten.
- The default instrumented loader uses zero workers and disables persistent
  workers/prefetch. Batch128 remains the default; any other explicit batch is
  recorded and changes the batch-dependent objective.
- Logging is disabled and all tensor outputs use the new remote scratch path.
- The original object-pickle callback is retained, and its own output is
  roundtrip-checked separately from the safetensors export.

The source normalizer uses a local closure. That may matter for spawn/forkserver
data-loader serialization, but the original epoch callback saves only
`pl_module.model`, which does not contain the dataset normalizer. A callback
failure must be observed before attributing it to that closure. The launcher
preserves the callback; the completed GPU runs above passed its own-model
roundtrip. The separate six-worker run also succeeded on the observed host;
other worker start methods and platforms remain unverified.
[Original callback and normalizer](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/utils.py)

## Commands and artifacts

Run only on an already allocated CUDA host with acquired data and the verified
dependency environment. The launcher does not install packages or acquire data.

```bash
python scripts/validate_lewm_upstream.py \
  --source-dir /remote/acquired/source \
  --hdf5 /remote/acquired/data/pusht_expert_train.h5 \
  --acquisition-report /remote/metadata/acquisition.json \
  --scratch /remote/tensors/upstream-prefix-001 \
  --metadata /remote/metadata/upstream-prefix-001.json \
  --stop-after 24 --batch-size 128 --num-workers 0 --max-seconds 1200

python scripts/validate_lewm_upstream.py \
  --source-dir /remote/acquired/source \
  --hdf5 /remote/acquired/data/pusht_expert_train.h5 \
  --acquisition-report /remote/metadata/acquisition.json \
  --scratch /remote/tensors/upstream-resume-001 \
  --metadata /remote/metadata/upstream-resume-001.json \
  --resume /remote/tensors/upstream-prefix-001/lightning_resume.ckpt \
  --stop-after 48 --batch-size 128 --num-workers 0 --max-seconds 1200
```

Use an outer process-group timeout in addition to the cooperative callback
bound, which cannot interrupt a blocked data read. Each run requires new scratch
and metadata destinations. A resume path must be a trusted checkpoint created
by the preceding execution.

`model.safetensors` contains model parameters and buffers. The remote-only
`lightning_resume.ckpt` contains the native trainer, optimizer, scheduler and
loop state. The original model-object callback may write an additional remote
object file. Metadata records hashes, scalar losses, parameter counts, memory,
scheduler state and callback outcomes. Tensor files must not be included in PC
metadata collection; durable retention uses the designated private model store.

The native DataModule returns an empty `state_dict`, and the source random
sampler does not export its consumed permutation/cursor through this path.
Resuming the original trainer can verify checkpoint loading and subsequent
finite updates, but **does not establish identical minibatch order, RNG replay
or bitwise equality**. The separate instrumented recovery adapter must test
those stronger claims explicitly. Original full-column normalization and
overlapping clip splits also remain upstream fidelity properties, not clean
held-out research results.

## Dependency boundary

Preserve the already validated Torch/CUDA/Torchvision stack. The observed
training environment used the two pinned upstream wheels, Lightning and
PyTorch-Lightning2.5.6, TorchMetrics1.8.2, PyArrow20.0.0 and Datasets3.6.0,
with Python3.13.15, Torch2.11.0+cu128, Torchvision0.26.0+cu128,
Transformers5.16.1, NumPy2.1.3, h5py3.16.0 and hdf5plugin7.1.0.
Imports, source composition, real-data training and native checkpoint loading
succeeded on this path. This is an observed compatibility environment, not a
historical author lock or validation of every installed optional package.
PyArrow20 provides CPython3.13 Linux wheels.
[PyArrow20 metadata](https://pypi.org/pypi/pyarrow/20.0.0/json),
[Lightning2.5.6 metadata](https://pypi.org/pypi/lightning/2.5.6/json)

PushT planning uses Pygame, Pymunk7's `Space.on_collision`, Shapely, OpenCV and
ImageIO/FFmpeg for the source video path. Installing all environment extras is
unnecessary for this one environment and can pull unrelated simulators. The
source evaluator reuses the acquired author training dataset and its privileged
state/goal resets; it does not require another evaluation dataset download.
The completed original evaluator used Gymnasium1.3.0, Pygame2.6.1,
Pymunk7.3.0, Shapely2.1.2, ImageIO2.37.4 and scikit-learn1.9.0.
The original CEM settings are horizon5, receding horizon5, action block5,
300 candidates, 30 iterations and 30 elites. Any bounded episode-count reduction
must be labeled an execution check rather than the original 50-episode score.
[Pinned evaluator](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/eval.py)

## Original evaluator launcher

`scripts/validate_lewm_upstream_eval.py` invokes the original pinned `eval.run`
entry point and `World.evaluate_from_dataset` with exactly two episodes. It
retains the complete CEM, temporal, goal-offset and evaluation-budget settings
above. Runtime wrappers only capture selected episode/start-step IDs and the
returned metrics. The source videos and text output remain in remote scratch.
The script performs no service calls or checkpoint uploads.

The input must be an own model-object checkpoint listed in a completed original
trainer JSON report, including its successful object roundtrip, file size and
SHA256. The launcher checks the pinned source/data lineage and expected model
identity before copying and loading that exact artifact. A trusted local
generation receipt is required; an arbitrary downloaded pickle plus an unknown
receipt does not satisfy this trust boundary. The installed world, policy,
solver, simulator and wrapper sources are also hash-checked against SWM0.0.6.

```bash
python scripts/validate_lewm_upstream_eval.py \
  --source-dir /remote/acquired/source \
  --hdf5 /remote/acquired/data/pusht_expert_train.h5 \
  --acquisition-report /remote/metadata/acquisition.json \
  --model-object /remote/tensors/upstream-resume-001/upstream_fit/lewm_epoch_1_object.ckpt \
  --trainer-report /remote/metadata/upstream-resume-001.json \
  --scratch /remote/tensors/upstream-eval-001 \
  --metadata /remote/metadata/upstream-eval-001.json
```

Use the actual object filename recorded by the trainer; the example epoch suffix
is not a guaranteed resume filename. Apply an outer process-group timeout. The
script fixes the episode count at two and rejects reduced CEM candidates or
iterations, so a cheaper planner cannot silently receive the original label.
Any returned success rate is a two-case engineering observation with short-prefix
weights, not a published score, convergence result or useful-control claim.

The actual PushT termination rule is position-vector distance below20 over the
first four state components and wrapped angle difference below pi/9. The source
contains a coverage threshold attribute, but its `step` calls the former rule.
This privileged dataset-reset evaluation remains separate from the PO actor
contract.

## Timing telemetry

The timed launcher partitions each observed training interval into interbatch
wait/transfer/trainer overhead, model computation with gradient instrumentation,
and batch-end scalar extraction/JSON/console output. Their sum is the complete
training interval. The first recorded update is separated from steady-state
means. Interbatch time includes loader wait and transfer, but is not a pure
disk-I/O measurement.

Startup, sanity/validation and explicit native checkpoint/safetensors/hash
durations are recorded separately. Startup is available both including and
excluding recorded validation time. The original object callback is preserved
but its serialization is not separately timed. These measurements can identify
execution bottlenecks without changing the learning algorithm; they do not
replace an isolated profiler or a fair paired worker-count comparison.
