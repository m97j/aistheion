# LeWorldModel baseline fidelity

Status on 2026-09-10: pinned source/data acquisition and bounded audits passed. The original Lightning trainer executed 48 BF16 batch128 updates, its model-object callback roundtripped, and the original dataset/CEM evaluator completed two episodes. A separately instrumented adapter reproduced an uninterrupted 48-update trajectory after a fresh-process 24-update recovery, including all model and trainer state. These are bounded execution results; substantial scratch training and useful control by that locally trained reference remain open. Separately, the [official released checkpoint](lewm_checkpoint.md) passed strict loading and achieved 48/50 successes under the predeclared source evaluator. That external reference does not establish scratch learning competence, matched scientific results or the paper's training-seed statistics. See [original trainer/evaluator execution](lewm_upstream_trainer.md), [recoverable adapter](lewm_training.md) and [physical environment contract](../evaluation/pusht.md). This baseline is separate from this repository's [objective-aligned latent model](../predictive_objective.md).

## Selected source path

Reproduction has separate purposes. The [official checkpoint path](lewm_checkpoint.md) establishes loading and evaluator fidelity for an external performance reference. Source-training checks and a meaningful scratch learning-curve pilot establish that the implemented learning path works; the selected equal-history attention control and hybrid arms must still be trained under matched research conditions. A complete original author-training run is conditional, not replaced universally by inference. See the [five gates](../protocols/v1/experimental_protocol.md#distinct-reproduction-gates). Historical warmup runs below remain engineering evidence.

Use the last inspected HDF5 training revision for source-training fidelity and the selected source evaluator:

| Component | Proposed pin | Evidence boundary |
|---|---|---|
| LeWM HDF5 recipe | `35d4eee6bf559d6c6930c4a55c1f1fba41030039` | Uses `swm.data.HDF5Dataset`; includes the earlier device fix |
| `stable-worldmodel` | `0.0.6` | Matching HDF5/clip APIs and bounded native PushT/CEM execution passed; not a complete environment lock |
| `stable-pretraining` | `0.1.6` | Original trainer/module/split execution passed on the recorded runtime; full dependency lock pending |
| Author PushT data | `quentinll/lewm-pusht` at `655cd446b9929369d7d406001da85c15d1457850` | Compressed identity verified and bounded decoded-data audit passed on2026-09-10 |

[Pinned HDF5 source](https://github.com/lucas-maes/le-wm/tree/35d4eee6bf559d6c6930c4a55c1f1fba41030039), [worldmodel release](https://pypi.org/project/stable-worldmodel/0.0.6/), [pretraining release](https://pypi.org/project/stable-pretraining/0.1.6/), [data revision](https://huggingface.co/datasets/quentinll/lewm-pusht/tree/655cd446b9929369d7d406001da85c15d1457850)

The later LeWM commit `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac` uses a Lance dataset configuration although its README still describes HDF5. Selecting the older intact HDF5 recipe avoids an unvalidated storage conversion. The initial `83f97d72ad067855bc89a1b74b4aff11d4dfdf0c` also uses HDF5 but predates fixes, so it is not the preferred first candidate. `module.py` and `jepa.py` have identical SHA256 values between the selected HDF5 and latest inspected Lance revisions; trainer, loader and checkpoint details differ. [HDF5 train source](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/train.py), [Lance data source](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/data/pusht.yaml)

The audit tool embeds hashes for the relevant Python, license and PushT train/eval/launcher/CEM files. It checks those files, not an entire Git tree or installed environment. Any operational patch remains a separately hashed adaptation; keep the original source and a diff.

Wheel evidence from the source audit:

```text
stable_worldmodel-0.0.6-py3-none-any.whl
SHA256 90601307b3430436d617a5134579089414a1f98eab1dfb6aeabf36ea7f46ff4d

stable_pretraining-0.1.6-py3-none-any.whl
SHA256 05d91fa28a445ee916054122bc468ed6918356a88f37f1c2976f66d050b2ca95
```

These two pins are not a complete lock. In particular, pretraining 0.1.6 declares `pyarrow==20.0.0`, `pillow>=11.3.0`, `scikit-learn>=1.7.0`, Transformers and Lightning; the environment extras also bring simulator dependencies. The fact that packages declare Python compatibility does not prove compatibility with a particular Python/PyTorch/CUDA host. Resolve in an isolated environment, capture installed versions/wheel hashes, check imports/config composition and a real sample before any training. Do not replace the existing Torch stack blindly with a dependency resolver's choice. [Published package metadata](https://pypi.org/pypi/stable-pretraining/0.1.6/json)

## Actual archive evidence

The explicit remote acquisition on 2026-09-10 downloaded **13,136,247,974 compressed bytes** and matched the pinned HF LFS SHA256 `7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318`. Complete Zstandard decoding produced **46,300,921,856 bytes** of **raw HDF5**, approximately43.12GiB; the payload is not tar. The decoded-file SHA256 was computed while writing and retained in acquisition metadata. It is a new provenance record, not comparison against a published decoded-file hash. The compressed and decoded files together require approximately55.36GiB before extra copies/caches. [Pinned artifact](https://huggingface.co/datasets/quentinll/lewm-pusht/blob/655cd446b9929369d7d406001da85c15d1457850/pusht_expert_train.h5.zst)

The observed HDF5 has **18,685 episodes** and **2,336,736 stored RGB frames**, with `pixels` shape `[2336736,224,224,3]` and uint8 dtype. Action/proprioception/state widths are2/4/7. The first post-decode sample audit failed because the pixel codec was unavailable. Registering `hdf5plugin` resolved the **Blosc filter32001**; the recovered audit read eight sampled rows from pixels and each numeric column successfully. The original failed acquisition report was preserved. This is complete compressed-byte verification and decompression with bounded decoded-data inspection, **not a scan or semantic validation of every frame**.

For other artifacts, do not infer tar/HDF5 from a README command or filename. The offline auditor decodes only a prefix unless a full hash is explicitly requested, and never extracts files. The separate acquisition tool checks the expected compressed identity, bounds decoded bytes and handles either raw HDF5 or one safely selected tar member. It rejects traversal, links and multiple HDF5 members. A prefix-only audit does not prove complete decoding or safe extraction. [Zstandard frame format](https://github.com/facebook/zstd/blob/dev/doc/zstd_compression_format.md)

The official code license and data card both declare MIT at the inspected revisions. Preserve the actual license/card with acquisition metadata and artifact hashes; do not attach upstream data labels to unrelated collections.

## Data and temporal fidelity

The 0.0.6 HDF5 loader expects root datasets `ep_len`, `ep_offset`, `pixels`, `action`, `proprio` and `state`. `pixels` is a row-major uint8 array with channels last; the loader converts each sampled image sequence to channels first. The audit reads episode metadata, bounded samples and storage shapes. It does not read every pixel or prove semantic correctness.

For history3 plus one prediction and frame skip5, the loader takes a **20-raw-row span**. Observations are selected at offsets `[0,5,10,15]`; **all20 actions** are retained and reshaped into `[4,5*action_dim]`. Averaging actions or taking only every fifth action changes the model's action condition. Valid clip starts stay within an episode. The HDF5 auditor calculates this exact clip count and reports sampling, rather than silently converting to this repository's one-action-per-step convention.

The loader applies numeric transforms inside its raw slice, before reshaping actions. The probe therefore fits the source column's FP32 mean/unbiased standard deviation, normalizes raw `[20,2]` action values, then reshapes them to `[4,10]`. The acquired author's action values are retained; no coordinate conversion from the separate LeRobot dataset is introduced.

The original trainer fits numeric normalization before its random split. The selected pretraining package randomly splits **clip indices**, so overlapping windows from a source episode can occur in both train and validation. That is an upstream recipe property: its validation loss is not an episode-held-out generalization result. Separate these purposes:

| Execution | Required label |
|---|---|
| Original recipe with original clip split/statistics | Upstream fidelity reproduction; validation has the described dependence |
| Split source episodes/families first, fit train-only statistics, preserve action blocks | Leakage-controlled adaptation; changed data/selection protocol |
| Current LeRobot24/RGB32 diagnostics | Different dataset and architecture; not a LeWM reproduction |

For the research adaptation, supply a manifest with `episode_splits: {train: [...], dev: [...], test: [...]}`. IDs refer to source episode indices. The tool rejects repeats, cross-split overlap, missing episodes and invalid IDs. Even a structurally disjoint manifest does not prove scene/policy/collection-family independence or an untouched final test; those provenance checks remain required. Boundary NaNs are reported, not silently replaced during auditing; the original trainer separately replaces action NaNs with zeros.

## Architecture, learning and evaluation record

The selected HDF5 recipe specifies scratch ViT-tiny, image224/patch14, latent width192, a six-layer action-conditioned predictor with16 attention heads and head dimension64, and BatchNorm projectors with hidden width2048. It uses next-embedding MSE plus SIGReg, AdamW learning rate `5e-5`/weight decay `1e-3`, and a warmup/cosine scheduler. The config labels its interval as epoch, but stable-pretraining0.1.6 manually advances it on each optimizer update. The observed 1,783,549 training clips at batch128/drop-last produce 13,933 updates per epoch, a 13,933-update warmup and a 1,393,300-update 100-epoch horizon. The bounded runs preserved that horizon and stopped after48 updates; they did not compress100 epochs into48 steps. These are source settings, not permission to run100 epochs. [Pinned configuration](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/config/train/lewm.yaml)

The current repository's causal belief, LayerNorm projector, continuous one-step action interface and model heads are architectural adaptations. A passing SIGReg value/gradient comparison only demonstrates that statistic's numerical fidelity. It does not certify LeWM's complete backbone, optimizer trajectory, planner, data or score.

The upstream PushT evaluator uses goal-state initialization and latent-goal MPC with CEM. Record exact initialization/goal sampling, planner horizon, action block, receding horizon, candidate/elite/iteration counts, success rule and checkpoint identity. Do not present this privileged-reset evaluation setup as a PO actor contract. The source config's `max_episode_steps` placeholder is assigned by `eval.py`; validate the composed runtime value. [Pinned evaluation](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/eval.py), [PushT settings](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/config/eval/pusht.yaml)

The original trainer unconditionally attaches a Python-object callback, irrespective of `dump_object`. Actual CUDA runs serialized and reloaded their own JEPA model objects successfully. The earlier concern that the normalizer closure necessarily prevents this callback from working was not observed: it saves the model, not the data normalizer. Native Lightning checkpoint continuation also ran, but its empty DataModule state does not establish exact data-order/RNG continuation. Exact trajectory recovery belongs to the separately recorded adapter, whose loader, RNG isolation and state export are operational adaptations. Keep weights/trainer state on the remote spool/designated Hub store and retrieve metadata only. [Pinned normalizer/callback](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/utils.py)

## Offline preparation commands

Run from this repository, providing existing files and source checkout. The tool performs no network access, package installation, extraction or training:

```bash
python scripts/lewm_fidelity.py \
  --archive /remote/data/pusht_expert_train.h5.zst \
  --hdf5 /remote/data/pusht_expert_train.h5 \
  --source-dir /remote/upstream/le-wm-hdf5 \
  --recipe hdf5 --cache-dir /remote/data \
  --report /remote/metadata/lewm-audit-001.json
```

Omit files not yet present. `--full-hash` explicitly reads the entire provided archive/HDF5; default inspection is bounded. Existing reports are never overwritten. Exit2 signals invalid schema/source/split/reference evidence; exit0 means the requested audit completed, not that scientific reproduction is ready.

The report includes separate argument arrays for config inspection, a two-update smoke, the original training entry point and evaluation. They are **not executed**. Replace unique-run/checkpoint placeholders, bind a concrete resource limit and verify dependency/source/data gates before dispatch. The two-update command still performs upstream data normalization/setup and is not a guarantee of short wall-clock time.

An optional check imports only a `module.py` matching the pinned official SHA256 and compares the current SIGReg value and gradient on CPU FP32 with shared projection RNG:

```bash
python scripts/lewm_fidelity.py --source-dir /remote/upstream/le-wm-hdf5 \
  --reference-check --report /remote/metadata/lewm-reference-001.json
```

The audit reports scientific completion as false throughout. With the bounded original trainer, checkpoint and original MPC path now executed, the next scientific units are a registered learning-curve pilot, trained-checkpoint control evaluation, a leakage-controlled adaptation and a valid PO task. Execution success does not establish reproduction of the paper score. The [v1 protocol](../protocols/v1/experimental_protocol.md) remains the scientific contract.

Local verification on 2026-09-10: archive-header, source-integrity, episode-boundary, split-overlap, bounded-read and report-preservation tests passed. A SHA-verified official `module.py` was also loaded in a temporary directory for an actual CPU FP32 SIGReg comparison: value absolute error0 and maximum gradient absolute error0 on the registered small input. That operator result does not verify CUDA, dependencies for the full upstream trainer, or the author dataset.

## Bounded author-model CUDA probe

`scripts/validate_lewm_model_gpu.py` directly imports the verified author model classes and extracts the original `lejepa_forward` from the pinned trainer. It constructs the scratch Transformers ViT using the verified stable-pretraining0.1.6 factory arguments, and uses the original action encoder, causal predictor, BatchNorm projectors and SIGReg. It requires Torch, a compatible Torchvision, Transformers, Einops, NumPy, h5py and the pixel filter provided by hdf5plugin. It does not install the full stable-pretraining/worldmodel/Lightning stack or download pretrained weights.

```bash
python scripts/validate_lewm_model_gpu.py \
  --source-dir /remote/acquired/source \
  --hdf5 /remote/acquired/data/pusht_expert_train.h5 \
  --acquisition-report /remote/metadata/original-acquisition.json \
  --metadata /remote/metadata/author-model-probe-001.json \
  --updates 3 --batch-size 4 --precision bf16-mixed
```

The command runs only when explicitly invoked. It requires CUDA and a new metadata path, caps updates at6, and never writes or uploads tensor files. A separate, explicitly requested batch128 probe can check original-batch feasibility after the small probe passes; there is no automatic batch reduction. Small-batch SIGReg and gradient accumulation do not reproduce the original batch128 statistic.

Each report states the operational differences: direct PyTorch execution, no scheduler or original data-order trajectory, a short sample of source windows, instrumented timings, and runtime library defaults rather than a complete historical environment lock. Original online target gradients and BatchNorm are retained. BatchNorm over flattened batch/time couples context and target frames during training; causal attention does not remove that coupling. These runs can establish author-model/data execution and finite gradients, not a completed baseline reproduction or useful control.

Offline probe/data/safety tests passed. The optional exact Torchvision preprocessing integration test remains unverified on the Windows host because its installed Torch/Torchvision binaries do not import together. The matched remote Torch/Torchvision environment successfully executed the author-model probe.

On one RTX PRO 6000 Blackwell Server Edition, the scratch model contained **18,034,478 unique parameters**. Independent batch4 and batch128 runs each completed three finite BF16 optimizer updates using the acquired RGB224 HDF5 data. At the last update, every parameter tensor in the encoder, predictor, action encoder and both projectors had finite, nonzero gradients. The action encoder's initial zero gradient followed the source's zero-initialized conditioning path; subsequent updates activated it. Loss declined within each short run, which is an execution check rather than evidence of convergence or generalization.

The runtime used PyTorch2.11.0+cu128, Torchvision0.26.0+cu128, Transformers5.16.1 and hdf5plugin7.1.0. The probe source SHA256 was `dc6a9ef8e78889911829917cf5501ab2c8c9059cc4cc405af0bad2c70205cf28`. No pretrained weights were loaded. These observations establish the pinned model/objective's bounded forward/backward execution; they do not establish the original trainer's schedule, data-order trajectory, checkpoint recovery or MPC success. The separate repository-native recovery checks do not fill those upstream reproduction gaps.
