# Anchored H4 dynamics linkage

T51, 2026-09-14. **Readout and CPU execution qualification passed. The added
endpoint objective failed the registered diagnostic utility criterion in both
seeds.** This unit trained the actual recursive transition and latent predictor,
not another direct probe. It does not complete the main v1, PO or control gates.

## Fixed coordinates and data contract

Start from the owned scratch T36 step-1,000 checkpoint. Freeze perception,
projector, modality fusion, temporal belief, all other heads, standardization
buffers and the recovered T41 image-centroid readout. Train only transition and
latent predictor: **446,208 parameters** of the existing 13,121,209-parameter
model. The 115,714-parameter readout remains frozen.

Belief features, projected image latents and predicted image latents are
distinct coordinate spaces despite sharing width192. The readout receives
projected or predicted image latents; it is never applied directly to belief.

A window contains seven real observations and six executed absolute-target
actions: three prefix observations, then four future observations. Select only
the decision at index2. Its H4 transition mask is `[false,false,true,true,true,true]`,
which reduces to `[false,false,true]` across the three possible rollout starts.
Use zero previous action at the first observation. No context16 padding or
future observations enter the selected decision's belief.

Reuse T45/T47 source anchors and T49 paired native data. Source roles are
100fit/22calibration/22audit episodes within the original144 training episodes.
Native roles are48fit/12calibration/12audit initial-state groups, each with49
candidate futures. All candidate descendants stay in one group. There are
3,005 valid source fit anchors and2,351 valid native fit endpoints; one native
endpoint fails the inherited RGB-label qualification and is excluded.
Original development/test episodes are not opened.

## Readout qualification before training

Use only fit/calibration payloads. The readout's original episode partitions
match the source partitions exactly. Retain the T41 absolute actual-image RMS
bound of15 canvas units and additionally require native calibration displacement
readout to beat zero displacement. This is a measurement gate, not control success.

| Calibration quantity | Source | Native |
|---|---:|---:|
| Actual endpoint image readout RMS | 7.679 | 7.248 |
| Actual-image displacement readout RMS | 5.776 | 4.966 |
| Zero-displacement RMS | 10.976 | 13.079 |

All conditions pass. No audit episode payload is opened in this qualification.
Four source fit anchors and four native fit groups verify the complete
seven-frame model path against cached beliefs: maximum prediction gap7.16e-7,
target-coordinate gap9.54e-7, and future-RGB/proprio perturbation effect0.
Each window supplies exactly one auxiliary target.

## Matched training comparison

Both arms use fresh AdamW, LR3e-5, weight decay.01, gradient clipping1, batch64
with32source+32native fit rows, group-uniform then row-uniform sampling.
Run exactly200 updates per arm for seeds5114/5115, with identical sampling
between arms. There is no checkpoint selection or inherited optimizer/sampler
continuation from T43. Four endpoints total800 updates and51,200 sampled windows.

The active base loss is H4 image-latent MSE plus H4 proprioception MSE.
Frozen-only SIGReg, reconstruction and embedding-position terms are omitted
from cached computation; their derivatives on the trainable modules are zero.
The full original objective verifies this derivative equivalence before updates.

The treatment adds:

`L_endpoint = mean(((readout(predicted_latent[t+4]) - image_centroid[t+4])/256)^2)`

The control uses weight0. The treatment weight is **0.8800123929977417**, fixed
by `clip(.25*median(norm(base_gradient)/norm(endpoint_gradient)),.01,100)`
on the first four permitted mixed fit batches. These calibration batches do not
update parameters. No audit-based weight or step sweep was performed.

The production transition executes recursively four times; the production
latent predictor and frozen proprioception head read the resulting state.
Cached observations remove repeated frozen vision computation. They do not
replace the transition with a direct H4 regression head.

## Correctness and recovery

- Maximum full-versus-cached gradient gaps: base9.31e-9, auxiliary3.73e-9.
- CPU BF16 versus FP32 total-gradient cosine0.999851; relative loss gap0.001326.
- Both arms serialize update1 state in RAM and exactly replay update2, including
  optimizer, sampler generators, RNG, step and trainable state.
- All frozen model parameters/buffers and readout identities remain fixed.
- A fresh process repeats all four complete fits:208 prediction arrays, result
  values, final model hashes and training traces match exactly.
- **21 scoped tests pass.** Independent verification checks265 pinned inputs,
  172 score blocks,60 legacy selections/errors and four bootstrap comparisons.

The first pair attempt stopped before any optimizer update because the original
objective computes an inactive policy diagnostic even at weight0 and rejects an
empty policy mask. A registered implementation amendment supplies only index2
to that weight-zero diagnostic during reference verification. Active objectives,
data, qualification gates and training recipes are unchanged. The failed attempt
and original source are preserved privately. A nonfatal PyTorch scalar-conversion
warning occurred in precision reporting; no training failure followed.

## Fixed-endpoint results

Native audit contains12 initial-state groups and588 candidate endpoints.
Errors use canvas units and equal group weights. The primary displacement is
`readout(predicted_endpoint) - readout(observed_anchor)`, scored against RGB
centroid displacement. Zero future actions mean normalized absolute target0
(canvas center), not a physical no-op.

| Native audit / legacy quantity | Parent | Base, seed5114 | Endpoint, seed5114 | Base, seed5115 | Endpoint, seed5115 |
|---|---:|---:|---:|---:|---:|
| Displacement RMS | 17.018 | 12.342 | 13.082 | 12.142 | 12.891 |
| Absolute endpoint RMS | 17.822 | 12.695 | 11.159 | 12.829 | 11.109 |
| Candidate-centered error RMS | 9.504 | 9.353 | 9.333 | 9.346 | 9.325 |
| Frozen-target latent MSE | .06932 | .05377 | .05385 | .05312 | .05320 |
| Legacy finite-bank mean regret | 6.324 | 0 | 2.040 | 0 | 2.040 |

Native zero-displacement RMS is13.648. Both base arms improve over the parent,
but all four endpoints miss the registered0.8-times-persistence bound.
The endpoint treatment's primary MSE gains over base are **-12.35%**
(95% group bootstrap interval[-54.61%,10.39%]) and **-12.71%**
([-66.52%,15.80%]). Neither passes the positive-gain criterion.
Centered actual-versus-zero-action gains are10.31% and10.47%, with positive
intervals; this partial action signal does not rescue the failed combined gate.

Source audit displacement RMS changes base→endpoint from11.681→11.771 and
11.416→11.365; there is no consistent source displacement gain.
Legacy evaluation reuses12 primary cases and the common41 candidates, with
the fixed learned readout goal metric and action penalty. The regret increase
is another reason not to promote the endpoint treatment. Zero finite-bank regret
is not zero goal distance or closed-loop success.

The successful T50 direct belief/future-action probes had native audit RMS8.141
and8.175. Those probes differ in objective, capacity, seeds and update budget;
they are evidence of available predictive information, not a fair architecture
superiority comparison with this200-update dynamics pilot. Its goal metric also
differs from T51's learned-readout legacy cost.

## Interpretation and successor

A post-hoc **calibration-only** decomposition verifies the exact identity:

`displacement_error = endpoint_error - anchor_readout_error`

For seed5114, adding the endpoint objective lowers calibration endpoint MSE
149.56→122.63, but lowers twice the endpoint/anchor error inner product
50.15→19.48; anchor MSE remains36.25. Displacement MSE therefore rises
135.67→139.41. Seed5115 shows the same pattern. This identifies an objective/
measurement mismatch worth testing: improving absolute endpoints can remove
error cancellation with the fixed anchor readout. It is not proof that one
replacement loss will solve action discrimination or control.

At the close of T51, the following T52 plan was unexecuted. The subsequent
[T52 displacement comparison](displacement_h4_dynamics.md) is now complete:
prediction improves, but the complete adoption criterion fails in both seeds.
The original T51 successor plan follows for provenance.

**T52 plan at T51 close:** register a train/calibration analysis of
anchor readout bias and displacement-aligned supervision. If that qualification
supports it, compare one aligned displacement auxiliary against the same base
control at a fixed budget. Preserve this endpoint-loss result and the base
control; do not tune against the inspected audit set or launch an alpha/scale
sweep. Include absolute endpoint accuracy, candidate discrimination and physical
selection regret so merely reproducing anchor bias cannot count as success.
No new simulator backend or larger GPU is currently justified by this result.

The T49 geometric coverage gate remains failed. The native audit was already
inspected in earlier diagnostic work, and the source parent saw the original
training episodes. These are exploratory held-out branch/probe comparisons,
not pristine confirmatory generalization. The main protocol remains draft.8.

## Execution and artifacts

Readout/path qualification took120.44 seconds on CPU. The first complete pair
took48.29 seconds, including correctness/recovery, four fits and evaluation;
the full repeat took47.76 seconds. These timings concern frozen-perception
cached dynamics training, not full scratch pretraining throughput or peak GPU
memory. No GPU, HF transfer, new simulator rollout, remote runtime, publication
or new local model-weight file was created. Diagnostic endpoint weights remained
ephemeral; exact reconstruction is demonstrated by the repeat.

Implementation: [anchored windows](../../src/aistheion/training/anchored_h4.py),
[cached dynamics trainer](../../src/aistheion/training/cached_h4.py),
[qualification runner](../../scripts/qualify_anchored_dynamics.py), and
[paired runner](../../scripts/run_anchored_dynamics_pair.py).
The runners require prior hash-bound registrations and fresh output directories.
Private registrations, raw arrays, failure records and resume notes stay
under the ignored local records directory. Public numerical evidence is in the
[result record](../results/anchored_h4_dynamics_20260914.json).
