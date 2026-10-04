# Measured single-GPU capacity

These 2026-09-10 probes used one NVIDIA RTX PRO 6000 Blackwell Server Edition
with 94.97 GiB device memory, PyTorch 2.11.0+cu128 and BF16 autocast. Each row ran
in a fresh process on the inspected LeRobot PushT206 RGB96 developer dataset.
All rows completed 12 finite optimizer updates. Three warmup updates were excluded
from the nine measured steps. No concurrent training or data acquisition ran
during these timing probes.

| Unique parameters | Microbatch | Context transitions | Peak allocated GiB | Peak reserved GiB | Transitions/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12,196,420 | 4 | 16 | 0.873 | 0.984 | 1,563.9 |
| 95,453,124 | 4 | 16 | 2.390 | 2.777 | 679.7 |
| 432,420,932 | 4 | 16 | 9.287 | 9.957 | 392.2 |
| 432,420,932 | 32 | 32 | 55.683 | 58.434 | 1,126.3 |
| 956,410,596 | 8 | 32 | 35.138 | 38.172 | 419.1 |

Counts include inactive retained heads and every unique system parameter. These
are capacity candidates, not one architecture matched across all sizes. The
small preset uses attention pooling/temporal attention; larger presets use
flatten pooling/hybrid memory. The default profiler excludes W&B/Hub network
overhead and writes one disposable remote final checkpoint. Steady training time
includes data loading and device transfer. Initialization, data auditing, final
evaluation/checkpoint serialization and process launch have separate measurements.

The 956M run initialized the repository model from scratch and used AdamW;
it loaded no pretrained weights and used no LoRA or parameter-efficient adapter.
Its inputs were RGB96 with patch size 8, batch 8 and 32 transitions (33 observations
per sequence). BF16 autocast retained FP32 model parameters. The reported peaks
were **37,729,542,144 bytes allocated (35.138374 GiB)** and
**40,986,738,688 bytes reserved (38.171875 GiB)** across the actual training and
final developer-evaluation run. They include live PyTorch allocations during
forward/backward and optimizer updates, not just loaded weights; reserved memory
also includes allocator caching. Individual memory categories were not measured
separately, and these are allocator peaks rather than total device-process usage.

A local meta-device recount of the recorded configuration, using model and
training sources whose hashes match that profile, gives **956,410,596 unique
parameters, all with `requires_grad=True`**. The latent-only objective leaves
**40,945,540** retained policy/pixel/proprioception-head parameters outside its
loss, yielding **915,465,056** parameters on the static objective path. Those
inactive heads have no gradient or lazily created AdamW moments in this stage.
This is configuration/source accounting, not a retained GPU proof that every
active parameter had a nonzero gradient at every update. The large flatten-pool
projection alone contains 285,476,224 parameters; this capacity candidate is not
a finalized 956M multimodal foundation-model architecture. See the
[scratch pipeline scope](scratch_pipeline_scope.md) for the distinction between
an execution wrapper, scratch training and the remaining scientific stages.

The 432M batch32/context32 run spent about 0.130 s on data and 0.772 s on compute
per step, with total step time 0.909 s. Its final evaluation/checkpoint overhead
was 18.5 s. The 956M batch8/context32 run took 0.611 s per step, with 41.8 s final
overhead. Frequent large checkpoints can therefore dominate a very short run.
Checkpoint frequency and measured upload/recovery cost belong in the campaign
budget; the small checkpoint roundtrip does not measure multi-gigabyte bandwidth.

All probes use online latent targets and microbatch-local SIGReg. Changing
microbatch changes that statistic, even with a matched effective batch from
accumulation. Throughput probes do not authorize different microbatches in an
uncontrolled scientific comparison. RGB224, more views, longer contexts, EMA
target copies, different decoders or distributed execution need their own probes.

## Resource decision

Single-GPU feasibility is demonstrated for the configurations above, including
956.4M unique parameters. Multi-GPU is **not required for these tested paths**.
The 956M capacity probe is not a selection of the final scientific model, and
the current observations do not prove that all future multimodal workloads fit.

Start the next mechanism pilots on one GPU. Select a larger configuration only
after the published baseline, controlled PO evaluation and learning-curve gates
justify it. Consider DDP for measured throughput needs, or FSDP2/ZeRO for a
measured memory limit after appropriate activation/checkpointing work. Actual
two-or-more-GPU correctness, synchronization, throughput and checkpoint recovery
remain separate unperformed validations. A framework import is not evidence of
distributed training experience.

The scientific freeze remains open. Nine steady steps cannot fix convergence
time, useful training exposure, confirmatory seed count or a four-month budget.
Record the selected data distribution, PO contract, matched objective/microbatch,
developer learning curves, evaluation/recovery overhead, current resource rate
and shared remaining budget before freezing those quantities.

Run with [the capacity profiler](scale_profiling.md). Source bundle identifiers
for these probes are `93177312e752df0b664dffad35e445624d37c726ad0d09dc54f8fba872b5c3d9`
and `b5ac50e27b0f738174518f580281f0f2b37d7f80e34a1906b531f007338ea063`.
The data manifest hash is `6067aaf8a95c7223c331700ce3cc2b62a069c25c2f4bf2ccff14ce6d70d11f7f`.
These identify executed snapshots; later documentation changes do not alter them.
