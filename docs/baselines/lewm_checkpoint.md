# Official LeWM checkpoint evaluation

This path evaluates the released LeWM model as an external performance reference.
It does not replace scratch learning-competence pilots, matched-condition training
controls or training-recipe reproduction when those are needed by the research
claim. The separate own-trainer object-checkpoint receipt gate is unchanged.

## Identity and loading contract

The [official model repository](https://huggingface.co/quentinll/lewm-pusht)
contains the PushT reference, distinct from the same-named dataset repository.
Public metadata and the small configuration were inspected on 2026-09-10:

| Artifact | Immutable identity |
|---|---|
| Model revision | `22b330c28c27ead4bfd1888615af1340e3fe9052` |
| `weights.pt` | 72,290,721 bytes; SHA256 `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607` |
| `config.json` | 1,313 bytes; SHA256 `2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09` |

The runner validates exact configuration keys, types and values, including nested
Hydra fields. Those fields are data only: no downloaded target is instantiated.
The model constructor is the separately SHA-pinned HDF5 LeWM source described in
the [fidelity record](lewm.md). After hash verification, PyTorch loads the official
file with `weights_only=True`. Complete keys, shapes, dtypes and finite tensors
must match before strict loading. No optimizer is created and all parameters are
frozen. A synthetic latent-goal cost check exercises the inference interface; it
does not measure task performance. Optional safetensors conversion must roundtrip
exactly, and inference must leave all model parameters and buffers unchanged.
This conversion verifies state equality, not a separate reconstructed-model output
comparison or numerical parity against the historical upstream dependency stack.
The current inference probe checks the pinned constructor on the current runtime.

## Explicit remote commands

Use an already allocated POSIX CUDA host with the pinned source and dependencies.
The official checkpoint's ViT names differ from Transformers 5.16.1: that version
uses `encoder.layers.*.attention.q_proj/k_proj/v_proj`, while the checkpoint uses
`encoder.encoder.layer.*.attention.attention.query/key/value`. The strict loader
correctly rejected the first attempt before inference. No key rewriting or partial
loading was used to bypass the mismatch.

A separate Transformers 4.57.6 compatibility overlay successfully loaded the
checkpoint on the current host. Prepare these three packages in a **new remote
directory**, preserving the base Torch and Transformers installation:

```bash
python -m pip install --only-binary=:all: --no-deps \
  --target /remote/env/lewm-transformers4 \
  transformers==4.57.6 tokenizers==0.22.2 huggingface-hub==0.36.0
```

This is a tested compatibility selection, not the authors' historical dependency
lock. The versions meet each other's declared requirements; `--no-deps` does not
verify every inherited dependency. Inspect imports and dependency metadata in a
fresh process, and retain the environment receipt. In particular, the selected
Hub package requires `hf-xet>=1.1.3,<2.0` on supported architectures. Restrict the
overlay to the evaluation command's environment; do not replace the base packages
or reuse a process that already imported Transformers 5.16.1.

The inspected PyPI wheel SHA256 values are:

| Wheel | SHA256 |
|---|---|
| `transformers-4.57.6-py3-none-any.whl` | `4c9e9de11333ddfe5114bc872c9f370509198acf0b87a832a0ab9458e2bd0550` |
| `tokenizers-0.22.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` | `369cc9fc8cc10cb24143873a0d95438bb8ee257bb80c71989e3ee290e8d72c67` |
| `huggingface_hub-0.36.0-py3-none-any.whl` | `7bcc9ad17d5b3f07b57c78e79d527102d08313caa278a641993acddcb894548d` |

Record the actual installed wheel hashes separately; this table alone does not
verify installation. [Transformers metadata](https://pypi.org/pypi/transformers/4.57.6/json),
[Tokenizers metadata](https://pypi.org/pypi/tokenizers/0.22.2/json),
[Hub metadata](https://pypi.org/pypi/huggingface-hub/0.36.0/json).

```bash
env PYTHONPATH="/remote/env/lewm-transformers4${PYTHONPATH:+:$PYTHONPATH}" \
  timeout --signal=TERM --kill-after=30s 360s \
  python scripts/evaluate_lewm_checkpoint.py \
  --source-dir /remote/acquired/source \
  --scratch /remote/tensors/official-lewm-load-001 \
  --metadata /remote/metadata/official-lewm-load-001.json \
  --mode load-only --max-seconds 300 --safetensors-roundtrip
```

The explicit command downloads only the two pinned official model files using
`token=False`. It does not use a private Hub token or acquire the author dataset.
Tensor files and download caches remain in the new remote scratch directory.
The runner rejects Windows/CPU execution and workstation-mounted scratch paths.
The operator must execute it on the intended remote host; a CUDA check is not
remote-host attestation. Retrieve only the separate JSON receipt locally.

For a bounded original evaluation with already acquired author HDF5 data:

```bash
env PYTHONPATH="/remote/env/lewm-transformers4${PYTHONPATH:+:$PYTHONPATH}" \
  timeout --signal=TERM --kill-after=30s 1260s \
  python scripts/evaluate_lewm_checkpoint.py \
  --source-dir /remote/acquired/source \
  --scratch /remote/tensors/official-lewm-eval-001 \
  --metadata /remote/metadata/official-lewm-eval-001.json \
  --mode eval --num-eval 2 --max-seconds 1200 \
  --hdf5 /remote/acquired/data/pusht_expert_train.h5 \
  --acquisition-report /remote/metadata/original-acquisition.json
```

Only episode counts 2 and 50 are supported. Two cases establish bounded execution;
50 preserves the original configured count but does not automatically reproduce a
published score. A registered tolerance, appropriate uncertainty and compatible
source conditions are still required. A POSIX alarm bounds cooperative execution;
use the outer process-group timeout to stop blocked native calls as well.

## Evaluation fidelity and evidence boundary

The pinned original evaluator and installed simulator, policy and CEM source
hashes are checked. The runner substitutes only its verified in-memory model for
`AutoCostModel` deserialization. Original preprocessing, full-column StandardScaler,
dataset-state resets, goal selection, seed, action blocks, CEM300/30/30, temporal
horizon and evaluation budget are retained. Selected episode/start IDs and the
fully composed configuration enter the receipt. Videos and source text results
stay in remote scratch. The existing own-generated pickle loader is neither
relaxed nor reused to deserialize this public checkpoint.

This evaluator uses privileged dataset initial state and goal information. It is
separate from the proposed partial-observation actor contract and cannot identify
the effects of scratch architecture, exposure or training recipe changes.

The source success rate is a percentage: it aggregates whether each selected
trajectory reaches the source termination rule at any time within the 50-action
budget. It is not standard PushT coverage. Source success requires the norm of
the first four state-coordinate differences to be below20 and wrapped angular
difference below pi/9. Case sampling selects starting rows, so multiple starts
can belong to one source episode; record unique source episodes separately.

The paper's Appendix G Table 5 reports LeWM 96.0 +/- 2.83 across three training
seeds on one common set of 50 trajectories. One released checkpoint with a new runtime
cannot reproduce that training-seed statistic, and the public model metadata does
not bind its selected training seed or the exact paper case list. No numeric
paper-score acceptance tolerance is inferred here. Treat the first 50-case result
as a developer external reference and investigate discrepancies without changing
the predeclared cases after observing performance. [Paper v3](https://arxiv.org/html/2603.19312v3#A7)

## Observed execution on 2026-09-10

The first CUDA attempt with Transformers 5.16.1 rejected a complete 303-tensor
checkpoint because its ViT key names differed from the constructed model. Shared
keys had no observed shape or dtype differences. This preserved failed run is a
compatibility diagnostic, not a corrupt-checkpoint finding.

The second loading run with the isolated Transformers 4.57.6 stack passed strict
matching of all 303 state tensors, the finite CUDA latent-goal cost interface
probe, exact safetensors state roundtrip and verification that frozen model state
remained unchanged. It performed no optimizer updates. The approximately 10-second
process duration is a bounded loading/inference observation, not sustained
training or planning throughput.

The predeclared original 50-case evaluation then completed: **48/50 successes
(96.0%)**, with 50 distinct source episodes. The source sampling matched the
metadata precheck exactly. Failed episode/start pairs were `5123/126` and
`8486/37`; both remain in the denominator. The original evaluator took
152.296 seconds and the complete runner took 176.268 seconds on the recorded
RTX PRO 6000 Blackwell Server Edition. Peak allocated GPU memory was
472,732,160 bytes. These are inference/evaluation measurements, not training
capacity or sustained throughput. Frozen model state was unchanged afterward.

The [reviewed result](../results/lewm_reference_20260910.json) retains all cases,
immutable source/checkpoint identities and result hash. Report SHA256 is
`f2761830a26b4f01bdc6dd382b169c88cbe7c5229a921cb1e451e3cfdf73d439`.
The numerical agreement with the paper's reported mean does not reproduce its
three-training-seed statistic. No training-seed uncertainty, held-out PO score,
scratch causal comparison or original historical environment is established.

A separate fresh process under the same overlay recorded imported module paths,
full encoder configuration, SDPA attention and TF32/matmul defaults. All active
requirements of the three selected overlay distributions were satisfied.
That probe is separate evidence, not metadata retroactively captured inside the
evaluation process. Inherited unused-package conflicts remain documented; this
is not a complete clean historical dependency lock.
