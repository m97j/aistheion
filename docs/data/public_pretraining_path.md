# Public data and the independent execution path

Status: reviewed on 2026-09-11 against protocol `sensorimotor-v1`, draft-2026-09-11.5, and re-checked the same day against draft-2026-09-11.8 (the public-data decisions below are unchanged; drafts .6 to .8 added the reset-origin contract, the executed pilot record and the [environment admission policy](../integration/environment_boundary.md)). This is an execution-path decision, not a frozen mixture or a completed learning result.

**PraxWorld is not required to begin useful scratch pretraining or the first v1 control study.** The current repository has a public-data importer and a separately verified native PushT execution path. The [protocol](../protocols/v1/experimental_protocol.md#10-repository-interfaces-and-next-execution-units) explicitly permits independent evaluation. A sibling integration becomes required only for a study that specifically selects its task distribution or capabilities. Its proposed ownership and interfaces are not evidence of a completed integration.

Public trajectories support offline learning. They do not, by themselves, provide interactive evaluation, a validated partial-observation task, or arbitrary new action consequences. The existing [native PushT interface](../evaluation/pusht.md) and [developer PO manipulation path](../evaluation/po_manipulation.md) supply an independent route to those checks. The latter still needs learned controls and broader physical/task support before the confirmatory campaign can be frozen.

## What is available and what it supports

| Corpus | Recorded identity and available evidence | Appropriate role |
|---|---|---|
| LeRobot PushT | Revision `7628202a2180972f291ba1bc6723834921e72c19`; source metadata: 206 episodes, 25,650 RGB96 observations at 10 Hz; three data payloads are hash-pinned by the importer | First repository-model learning pilot, supervised action control and ingestion diagnostics; too narrow for a general foundation-model claim |
| LeWM PushT | Revision `655cd446b9929369d7d406001da85c15d1457850`; previous bounded acquisition audit: 18,685 episodes, 2,336,736 RGB224 rows; 13,136,247,974-byte archive and 46,300,921,856-byte decoded HDF5 | Substantive scratch predictive-anchor learning and subsequent matched adaptation; requires fresh execution-host availability and an appropriate study split |
| Native PO developer collection | Sixteen episodes, 12 train/4 dev/0 test, grouped into four physical families | Data/history/action-interface qualification and learned-policy debugging; the scripted routes cannot establish a need for world modeling |
| BridgeData V2 | Public real-robot corpus with language; not downloaded, imported or selected into a frozen mixture | One subsequent domain/language expansion candidate after the contracts below |

The PushT counts and conversion boundaries above come from the [local provenance record](../data.md) and [LeWM fidelity record](../baselines/lewm.md), rather than inferred dataset-viewer row counts. Current upstream [LeRobot PushT](https://huggingface.co/datasets/lerobot/pusht) and [LeWM PushT](https://huggingface.co/datasets/quentinll/lewm-pusht) cards continue to identify the public datasets and declare MIT. Preserve the exact downloaded cards and attribution evidence with each artifact; a package's code license does not replace a data license.

At review time, all pinned LeRobot source files and geometry-provenance files were present locally. The 24-episode RGB32 diagnostic conversion was also present. The previously executed full 206-episode RGB96 conversion and large LeWM HDF5 acquisition were recorded on a former GPU host; those historical results do not establish that their decoded arrays remain available on a new runtime.

## First executable public-data pilot

Use the complete pinned LeRobot PushT source for the repository model's first learning curve. This avoids making construction of a new simulator a prerequisite and provides more usable transitions than the existing RGB32 diagnostic subset. The following existing importer creates a new output and verifies its pinned payloads before conversion:

```shell
python scripts/import_lerobot_pusht.py --source work/data/lerobot_pusht_source --output work/data/pusht206_rgb96_learning_v1 --report work/data/pusht206_rgb96_learning_v1_intake.json --episodes 206 --image-size 96 --decoder ffmpeg-libdav1d
python scripts/prepare_data.py audit work/data/pusht206_rgb96_learning_v1/manifest.json
```

Use the explicit FFmpeg decoder when the installed OpenCV backend cannot decode the AV1 source. Preserve source bytes; do not transcode to make a decoder failure disappear. The importer drops each last action without an actual next observation, producing 25,444 transitions. It retains the official source split in provenance and creates a separate internal, whole-episode split before windows. Collection/session identities are unavailable, so this does not establish session-level independence or an official benchmark test.

The repository already exposes `model=predictive_small`, `objective=latent_sigreg`, and `stage=latent_pretrain`. These choose the scratch research model and predictive objective; they do not load the author's weights or instantiate the complete published LeWM architecture. A learning run must explicitly bind the RGB96 manifest, `data.normalize=false`, device, precision, history, batch, schedule, exposure, checkpoint destination and evaluation cadence. The default 40-step CPU configuration is not the recommended scientific training schedule.

Register the initial learning unit with these decisions before observing its outcomes:

1. Keep the internal test episodes out of developer selection. Record the exact train/dev episode lists, source hashes, preprocessing and action contract. PushT here uses absolute target XY with an invertible geometry mapping, not an empirical full-corpus normalizer.
2. Measure a short steady training interval on the selected runtime, then bind the bounded learning schedule, warmup and observation-window exposure. Require substantial optimization beyond warmup. Log actual examples, transitions, repeated exposure, wall time and all failed runs.
3. Compare prediction with persistence and an explicitly trained action-agnostic control. Measure non-collapse, multi-horizon errors and valid action sensitivity. Lower latent loss alone is not acceptance.
4. Evaluate a bounded, matched behavior-cloning adaptation and the selected policy interface. Preserve the train-fitted transforms and separate original PushT scores from custom first-choice PO scores.
5. Use this curve to select the next training amount, not to claim that 206 episodes are sufficient for a near-1B general model. Expand to the larger author corpus and/or newly collected native trajectories when diagnostics show a data or coverage limit.

The source-faithful LeWM training path remains a separate useful anchor pilot. Its current `scripts/train_lewm.py` preserves full-column statistics and the author's overlapping clip split; those outputs are dependent developer diagnostics. An episode/family-separated loader with train-only statistics is necessary before treating its retrained model as the matched scientific control. A shortened learning schedule is a named adaptation, and a full original training campaign remains conditional on the intended claim.

## Why one robotics expansion candidate, rather than a frozen mixture

BridgeData V2 offers a concrete route from planar manipulation to real-robot visual/action trajectories and task language. The project reports 60,096 trajectories across 24 environments, collected on a WidowX arm at 5 Hz, and publishes the data under CC BY 4.0. These are upstream collection-level figures; an acquired derivative must have its own actual counts. The original project provides raw data and links a processed RLDS path. [Dataset description and data license](https://rail-berkeley.github.io/bridgedata/), [official loading options](https://github.com/rail-berkeley/bridge_data_v2#data)

This is a candidate, not a claim that the current model can ingest it unchanged. Select and pin one exact artifact and conversion source before downloading. The mutable upstream code reviewed here reveals material semantics:

- The raw converter preserves observation/next-observation timestamps, applies a date-dependent one-step camera-latency correction, and permits empty language labels. Preserve collection provenance and audit language coverage rather than treating every trajectory as aligned language supervision. Its synthetic end-of-trajectory reward labels are not measured success. [Official converter](https://raw.githubusercontent.com/rail-berkeley/bridge_data_v2/main/data_processing/bridgedata_raw_to_numpy.py)
- The default loader replaces six motion-action dimensions with next-minus-current proprioception and binarizes gripper actions using later observed values. These may be policy-training labels, but they cannot silently stand in for commanded actions when studying action-conditioned causal prediction. Retain raw actions separately, validate the controller/frame/units/latency contract, and name any relabeling treatment. A reached-state label must not enter the actor's permitted past-action history as if it had been available before execution. [Official action processing](https://raw.githubusercontent.com/rail-berkeley/bridge_data_v2/main/jaxrl_m/data/bridge_dataset.py)
- Real-robot offline data does not provide an executable simulator of those exact recordings. Offline adaptation can proceed independently; a real-robot control claim needs its own robot evaluation. Testing transfer in an accepted simulation suite is a separately named result. [Official evaluation interface](https://github.com/rail-berkeley/bridge_data_v2#evaluation)

## Mixture and main-campaign admission gates

More public data is not automatically compatible data. Freeze a mixture only after the following are explicit and tested:

| Gate | Required decision/evidence |
|---|---|
| Artifact and rights | Immutable source revision and payload hashes; actual card/license and attribution; derivative-to-original mapping; no unreviewed redistribution |
| Family split | Preserve official splits; group source episodes, views, re-encodings and shared collection/scene families before normalization and sampling; audit duplicates across datasets |
| Sensor/action semantics | Observed and commanded quantities, units/frame/controller, timestamp/latency, observation-to-action alignment, end-of-episode handling and unavailable fields |
| Model interface | Explicit modality masks and domain/embodiment identity; domain-appropriate action heads or a justified common representation; no unlabelled mixing of absolute XY and robot delta/pose commands |
| Objectives and language | Valid losses per modality; train-only tokenizer/normalizer decisions; missing-label handling; actor/target separation and alignment evaluation |
| Sampling and fairness | Bounded source weights and loss weights; actual source/exposure ledger; prevent small-source repetition from being counted as new evidence |
| Evaluation | Developer acceptance and untouched final contract; learning competence, strong action baseline and useful control rather than reconstruction quality alone |
| Resources | Actual input throughput, memory, training and evaluation costs; one shared reservation across the research portfolio |

The primary four-arm comparison additionally requires the same common corpus and action-label availability across arms. Giving only predictive arms extra unlabelled data changes the estimand and must be a separate data-availability study. A public pretraining-to-PO adaptation transition is possible, but its source exposure and optimizer-reset boundaries must be registered consistently across the compared arms.

Proceed with the independent public-data pilot and native learned-control work while these gates are resolved. PraxWorld can later provide additional accepted tasks, interventions and collection throughput. The absence of that sibling implementation is not the blocker for the current first learning run; the outstanding blockers for confirmatory claims are the actual data/task, baseline and measured campaign contracts.
