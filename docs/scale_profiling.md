# CUDA scale feasibility probes

`scripts/profile_scale_gpu.py` profiles explicitly selected model candidates on
an inspected RGB96 episode manifest. It starts each candidate in a fresh,
sequential CUDA subprocess, so the previous model's allocator state is not reused.
There is no CPU fallback and no remote runtime allocation, Hub sync, or W&B call.

```bash
python scripts/profile_scale_gpu.py \
  --manifest /explicit/preaudited/rgb96/manifest.json \
  --scratch /explicit/new/remote-tensor-spool \
  --output /explicit/new/metadata-directory \
  --scales small,medium,confirmation
```

The manifest is read only. Preflight checks its canonical/file hashes, one
episode's hash, RGB96/dimensions, and available train/developer windows. The
existing training dataset then performs its full data audit. This script does
not download or transform data. It fixes `normalize=false` for the current
geometrically normalized PushT contract; another data transformation requires an
explicitly reviewed configuration change.

| Candidate | Architecture source | Unique total parameters |
| --- | --- | ---: |
| small | `configs/model/predictive_small.yaml` | 12,196,420 |
| medium | `configs/mechanism_medium.json` plus latent head | 95,453,124 |
| confirmation | `configs/mechanism_confirmation_candidate.json` plus latent head | 432,420,932 |
| large_capacity (explicit opt-in) | `configs/mechanism_large_capacity_candidate.json` plus latent head | 956,410,596 |

All candidates use online targets, a 192-dimensional latent, and a hidden
projector dimension of 768. Counts include every retained module and inactive
head; the model's maximum unique parameter count remains one billion. Counting
uses meta tensors before a worker starts, without allocating the full weights.

These are **different architecture candidates**. The small model uses attention
pooling and an attention temporal backbone; the older medium/confirmation
presets retain their default flatten pooling and hybrid temporal structure.
Depth and width also differ. The results measure capacity and throughput
feasibility, not a matched scaling law or an isolated architecture effect. A
later selected recipe needs matched configurations for those comparisons.

Defaults are BF16 autocast, microbatch four, context 16, accumulation one,
12 optimizer updates, and three warmup updates excluded from steady timings.
`--microbatch`, `--context`, `--accumulation`, `--steps`, `--warmup`, `--precision`,
and `--scales` explicitly control a new attempt. Gradient accumulation does not
make SIGReg's batch-marginal statistic equivalent to a larger microbatch.

Evaluation and checkpoint intervals both equal the final step. Consequently,
each successful worker writes exactly one final checkpoint. Per-step metrics,
data/transfer/compute times, sampled host RSS, CUDA allocated/reserved peaks,
initialization time, and combined final evaluation/checkpoint/tracking overhead
come from `run_experiment`. The wrapper also reports whole-process time, which
includes imports and dataset auditing. Final checkpoint serialization and its
size remain visible rather than being silently excluded from the attempt.

The scratch directory contains the private resolved configs, tensor checkpoints,
fixture-independent run spools, and exact resume state. The separate, non-nested
output directory contains only validated status/profile/metric JSON and compact
stdout/stderr logs. The original profile and its hash are preserved unchanged;
wrapper settings, preset/script/source hashes, and data hashes live in status
metadata. Collect the output directory, not the tensor spool.

Each requested attempt is recorded. OOM, process termination, timeout, and other
failures keep their settings and failure status, and the next requested scale
runs independently. The script never shrinks a model, batch, or context after a
failure. A rerun needs new output/spool directories and explicit revised
settings. Checkpoints or partial spools are not automatically deleted.

The three default presets exclude `large_capacity`; select it explicitly with
`--scales large_capacity`. See [actual measurements](gpu_capacity.md) for the
tested batch/context combinations.

Twelve updates provide preliminary implementation and resource measurements.
They do not establish convergence, useful representations, benchmark control,
a final model scale, or the shared scientific campaign budget. Complete the
GPU correctness/recovery checks and control evaluation separately, then use
these measurements as one input to an explicit experiment freeze.
