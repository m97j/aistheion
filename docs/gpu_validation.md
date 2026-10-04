# GPU engineering validation

The 2026-09-10 checks exercised the actual single-GPU training, latent prediction,
source transport and checkpoint recovery paths. They establish bounded engineering
behavior on the recorded runtime. They do not report learned control success,
official model reproduction or a research conclusion.

## Runtime and evidence scope

| Component | Observed setting |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| Device memory | 101,974,081,536 bytes, approximately 94.97 GiB |
| CUDA capability | 12.0; BF16 supported |
| PyTorch | 2.11.0+cu128 |
| CUDA build | 12.8 |
| Remote Python | 3.13.15 |
| Execution | One Linux GPU process per training run; fresh subprocess for continuation checks |
| Client | Windows with isolated WSL2, Google Colab CLI 0.6.0 |

Versioned source bundles, extraction acknowledgements, scalar result JSON and
collection manifests retain the execution identities in the run records. This
public summary excludes credentials, account identifiers and private receipt
locations. A later source change does not inherit bitwise-resume evidence from
the tested snapshot.

## Completed checks

| Check | Executed scope | Result |
|---|---|---|
| Core trainer | Attention, GRU and hybrid temporal backbones × FP32, BF16 and FP16; 12 finite optimizer updates each | All 9 passed |
| Core continuation | Step 6 to step 12 in a fresh process | Final state tensors bitwise equal; loss, learning rate and AMP recovery timeline equal in all 9 |
| Core information flow | Future observations/current candidate action excluded from actor state; streaming vs prefix evaluation | Independent FP32 diagnostic passed for every configuration |
| Pixel/BC accumulation | Effective batch 8 vs microbatch 4 accumulated twice | Maximum parameter difference 4.29e-7; within configured tolerance |
| Latent objective | Online, stop-gradient and EMA targets × FP32/BF16; hybrid backbone; 4 finite updates, microbatch 4, accumulation 2 | All 6 passed |
| Latent continuation | Step 2 to step 4 in a fresh process | Final state tensors bitwise equal; loss and learning rate equal in all 6 |
| Latent gradients | Intended target gradients, nonzero current-action influence, exactly zero disabled current-action gradient, finite FP32 SIGReg | Passed in all 6; EMA counter equals 4 for EMA runs |
| Latent information flow | Future observations, current candidate action and other examples' target frames excluded from actor | FP32 diagnostic passed for every trained variant |
| Latent CEM interface | Finite goal-latent plans, eval-mode requirement, private RNG, deterministic replay, one executed action before the next observation | Passed on trained tiny fixtures in FP32; no environment rollout performed |
| Private HF recovery | Steps 4/8 uploaded; step 4 fetched by immutable commit into a fresh remote cache; fresh-process continuation to step 8 | SHA256 verified; all 42 final state tensors bitwise equal; continuation loss, learning rate and AMP scale equal |
| Source and return transport | Explicit-session source upload, verified extraction and metadata-only return through Windows/WSL | Completed without a Git push or collecting tensor payloads to the workstation |

These matrices are validation jobs, not the scientific ablation campaign. The
latent fixture checks use much smaller models than the main research candidates.
Core information-flow checks use separately initialized FP32 models; they do not
assert that lower-precision inference matches FP32 bits.
The pixel/BC accumulation result cannot be transferred to SIGReg: its nonlinear
statistics are computed within each microbatch. The latent planner was checked
for numerical and interface correctness; predicted costs are not rewards or
measured control success.

## FP16 overflow recovery

The hybrid/FP16 fixture naturally overflowed once at the default scale 65536.
GradScaler skipped that optimizer update and reduced the scale to 32768. The
trainer restored the sampler, RNG and model buffers, replayed the same effective
batch and completed all 12 finite updates. Fresh-process continuation reproduced
the same recovery timeline. The other eight core variants recorded no retry.

PyTorch specifies gradient unscaling before clipping, skipped optimizer steps for
nonfinite gradients, and scale updates at effective-batch boundaries. Replaying
the same batch is this repository's additional policy. A retry advances neither
the scheduler nor EMA nor successful step count; elapsed time still includes its
cost. Nonfinite forward losses and exhausted retries fail. This does not promise
FP16 compatibility for every configuration. See [PyTorch 2.11 AMP examples](https://docs.pytorch.org/docs/2.11/notes/amp_examples.html#working-with-unscaled-gradients)
and [gradient scaling limits](https://docs.pytorch.org/docs/2.11/amp.html#gradient-scaling).

## Repeating the checks

Run these only inside an already selected CUDA runtime. Output directories must
be new. Core validation writes its fixture and checkpoints beneath its output;
keep that directory on the remote host and collect only approved metadata.

```shell
python -B scripts/validate_gpu.py suite --output /content/sensorimotor-spool/core-001
python -B scripts/validate_latent_gpu.py --scratch /content/sensorimotor-spool/latent-001 --output /content/sensorimotor-results/latent-001
```

The Hub drill performs actual writes and requires an explicitly configured,
existing private destination and remote credential. Its run prefix must be unique:

```shell
python -B scripts/validate_hub_gpu.py --repo-id OWNER/PRIVATE_REPO --path-prefix runs/recovery-001 --scratch /content/sensorimotor-spool/hub-001 --output /content/sensorimotor-results/hub-001
```

No example allocates a GPU. Use [source transport](remote_execution.md) for fixed
code identity and allowlisted metadata collection. The checkpoint adapter uses
coherent [Hub commits](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.create_commit)
and requires a full immutable revision for [downloads](https://huggingface.co/docs/huggingface_hub/guides/download).
The official [Colab CLI 0.6 command reference](https://github.com/googlecolab/google-colab-cli/blob/v0.6.0/README.md)
defines the underlying session/file operations; the repository wrapper always
names an existing session explicitly.

## Remaining boundaries

Official closed-loop success evaluation, the partially observed treatment/control
campaign and a full published-baseline reproduction are not established by these
checks. Neither are text/tokenizer training, reward/preference optimization,
distributed training/recovery, optimized recurrent kernels or W&B online resume.
Separate [scale profiles](scale_profiling.md) measure preliminary capacity and
throughput; short runs and differing architecture presets do not establish a
scaling law or freeze scientific training steps, final scale or campaign cost.

Operational research checkpoints use remote staging plus private HF durability.
Disposable fixture/profile snapshots have an explicitly limited remote-only
retention scope; their collected metadata remains the engineering record. No
public weights were published. After collecting the validation metadata on
2026-09-10, the official CLI confirmed termination of the validation runtime and
reported no active server sessions. That historical receipt is not a claim about
future session state. See the separate [capacity measurements](gpu_capacity.md)
and [bounded author-model execution](baselines/lewm.md) for their evidence limits.
