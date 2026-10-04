# Displacement-aligned H4 dynamics

T52, 2026-09-14. **Implementation and CPU qualification passed. Displacement
prediction improved, but neither seed passed the complete adoption criterion.**
The physical action-selection safeguard failed in both seeds. The main v1,
partial-observation and closed-loop control gates remain open.

This follows [T51](anchored_h4_dynamics.md), whose absolute endpoint auxiliary
improved absolute positions but worsened displacement prediction. T52 changes
one auxiliary objective while retaining the actual recursive transition path,
frozen representation, data, sampler and update budget.

## Registered change

Let `r` be the frozen T41 image-centroid readout, `z_anchor` the projected latent
of the observed decision image, and `z_hat` the four-step predicted image latent.
The new auxiliary is

`L_delta = mean((((r(z_hat) - stopgrad(r(z_anchor))) - stopgrad(xy_future - xy_anchor))/256)^2)`.

Both numeric centroids come from the inherited RGB-only target extractor.
They are labels, not model or planner inputs. The anchor readout is detached;
only the predicted future latent receives the auxiliary gradient. Belief and
projected image latent coordinates remain distinct.

The inherited window contains seven real observations and six actions:
three prefix observations followed by four future observations. Only the
decision at index 2 contributes an H4 target. The current belief sees neither
future RGB/proprioception nor future labels. No padding or longer-history
substitution was introduced.

Both arms begin at the owned scratch T36 step-1,000 checkpoint. Train only
`transition` and `latent_predictor`: 446,208 parameters within the
13,121,209-parameter model. Perception, projector, modality fusion, temporal
belief, other heads, readout and normalization buffers stay frozen.

Use the same 3,005 source fit anchors and 2,351 native fit endpoints.
Source roles are 100 fit / 22 calibration / 22 audit episodes within the original
144 training episodes. Native roles are 48 fit / 12 calibration / 12 audit
initial-state groups, with candidate descendants kept together.
One inherited invalid native endpoint remains excluded.

Each update samples 32 source and 32 native fit rows, uniformly by group and
then by row. Both arms use fresh AdamW at 3e-5, weight decay .01 and gradient
clipping 1. Run exactly 200 updates per arm for seeds 5114 and 5115, with no
checkpoint selection. The base is unchanged H4 latent MSE plus proprioception
MSE. Frozen-only terms remain omitted after their derivative equivalence was
checked against the complete original objective.

The control uses auxiliary weight 0. The treatment weight is
**1.1813685894012451**, chosen before fitting by the inherited rule
`clip(.25 * median(base_gradient_norm / auxiliary_gradient_norm), .01, 100)`
on the first four permitted mixed fit batches. T51's endpoint weight .8800124
is retained as historical evidence; the same gradient-scale rule, rather than
the same numerical coefficient, is used for the new loss.

## Qualification

The T51 readout qualification is unchanged. A new fit/calibration-only check
verifies anchor readout identity and the displacement target contract.

| Check | Result |
|---|---:|
| Cached versus direct anchor readout maximum gap | 3.05e-5 canvas units |
| Full versus cached base gradient maximum gap | 9.31e-9 |
| Explicit full-window versus cached auxiliary gradient gap | 2.33e-9 |
| Directional derivative relative error | 7.38e-5 |
| CPU BF16 versus FP32 total-gradient cosine | .999851 |
| CPU BF16 versus FP32 relative loss gap | .001327 |
| Update 1 RAM save → update 2 exact replay, both arms | Pass |

The native calibration anchor readout RMS is 6.021; source calibration is 8.295.
This has a concrete implication: a hypothetical perfect displacement predictor
under this loss can still inherit the anchor readout's absolute endpoint bias.
That is why absolute endpoint and physical action-selection safeguards are
registered alongside displacement error.

The implementation explicitly detaches anchor features and both image labels.
Tests verify this gradient boundary, the zero-anchor-bias reduction to the old
endpoint loss, common coordinate-translation cancellation, invalid input
rejection, frozen coordinates, resume-contract rejection and exact zero-weight
control updates. **30 scoped tests pass.**

## Fixed-endpoint results

Native audit scores use 12 initial-state groups and 588 candidate endpoints.
RMS errors use canvas units and equal group weights, not 588 independent trials.

| Native audit quantity | Base 5114 | Displacement 5114 | Base 5115 | Displacement 5115 |
|---|---:|---:|---:|---:|
| Displacement RMS | 12.342 | **11.430** | 12.142 | **11.330** |
| Absolute endpoint RMS | 12.695 | **12.470** | 12.829 | **12.297** |
| Candidate-centered error RMS | 9.353 | 9.336 | 9.346 | 9.327 |
| Latent target MSE | .05377 | .05385 | .05312 | .05321 |
| Legacy mean physical regret | **0** | 2.040 | **0** | 2.040 |

The parent displacement RMS is 17.018; zero-displacement persistence is 13.648.
The registered 0.8-times-persistence bound is **10.918**. Neither treatment
reaches it.

The treatment's displacement MSE gains over the matched base are:

- Seed 5114: **14.23%**, 95% group-bootstrap interval **[5.21%, 21.00%]**.
- Seed 5115: **12.93%**, interval **[-0.26%, 22.67%]**.

The point gains both exceed 10%, but the second interval includes zero.
Centered actual-versus-zero-action gains are 10.25% and 10.43%, with positive
intervals. Zero actions here mean normalized absolute target 0 (canvas center),
not a physical hold instruction.

Both absolute endpoint RMS and latent MSE safeguards pass: endpoint RMS is at
most 1.10 times base, and latent MSE is at most 1.05 times base.
However, the unchanged legacy learned-goal cost selects actions with mean
physical regret 2.040 instead of the base's 0. The registered requirement of no
regret worsening therefore fails in both seeds. This evaluation reuses 12 cases
with the same 41 candidates each; finite-bank regret is not closed-loop success.

Source audit displacement RMS also improves: 11.681 → 11.353 and
11.416 → 11.133. Source absolute endpoint RMS improves from 13.109 → 12.670
and 12.973 → 12.485. These are bounded exploratory improvements, not evidence
that the complete world-model protocol is ready.

The original T51 endpoint-arm results remain unchanged. Their native displacement
RMS was 13.082 / 12.891, absolute endpoint RMS 11.159 / 11.109, and legacy regret
2.040 / 2.040. T52 restores the intended displacement objective's alignment
without preserving all of the old auxiliary's absolute-position improvement.

## What improved, and what remains unresolved

A post-hoc **calibration-only** decomposition separates group-mean prediction
error from within-group candidate error:

| Native calibration quantity | Base 5114 | Displacement 5114 | Base 5115 | Displacement 5115 |
|---|---:|---:|---:|---:|
| Group-mean error MSE | 56.626 | 45.595 | 55.402 | 48.103 |
| Candidate-centered error MSE | 79.042 | 79.186 | 79.042 | 79.126 |
| Predicted candidate RMS spread | 1.027 | 1.024 | 1.039 | 1.040 |

The actual candidate RMS spread is **9.394**. The main improvement therefore
concerns scene-level offsets; it does not establish materially stronger
differentiation among candidate actions. This is descriptive evidence, not a
new selection criterion or proof that any particular component is the bottleneck.

The subsequent [T53 candidate-response diagnosis](candidate_response.md) is
complete. It supports qualifying candidate-centered supervision and preserves
T52's failed adoption result. The original T52-close plan follows for provenance.

**T53 plan at T52 close:** diagnose candidate-response and action-selection
errors before another training run. Use the stored calibration predictions and
actual projected endpoint latents to separate dynamics response, readout response
and goal-cost/ranking effects. Retain the base control and both failed auxiliary
results. Start with fit/calibration data; legacy cases remain a separate reused
evaluation diagnosis. Register any subsequent centered or contrastive objective
only after that analysis, with the same physical and absolute-position safeguards.
Do not automatically extend steps, sweep weights, change architecture or scale.

No new simulator backend or larger GPU is required for that cache-based diagnosis.
The native audit has already been inspected in prior units, and the parent was
trained on the original training episodes. A fresh confirmatory study is still
needed before broad generalization claims. T49's original geometric coverage
gate remains failed; protocol v1 remains draft.8.

## Reproduction and evidence

The [runner](../../scripts/run_displacement_dynamics_pair.py) has separate
`qualify` and `pair` phases, requires a prior hash-bound registration, and writes
to a fresh output directory. It reuses T51's extraction and evaluation helpers
without changing those sources. The new
[trainer and loss](../../src/aistheion/training/displacement_h4.py)
extend the existing sampler, optimizer and RAM-recovery contract.

Both base arms reproduce T51's complete update values and final model hashes
exactly. A fresh process repeats all four T52 fits, with exact agreement on
256 prediction/target arrays and every training trace and model hash.
Independent verification checks 273 pinned inputs, 204 score blocks, all 60
legacy readout costs/selections/errors, four bootstrap comparisons and every
sample index across 800 updates. It also verifies 128 unchanged T51 control
and shared arrays. No implementation or experiment failure occurred.

Qualification took 7.58 seconds; the complete pair took 44.41 seconds; the
full repeat took 43.91 seconds, all on CPU. These are cached, frozen-perception
diagnostic timings, not full-model pretraining throughput or GPU memory profiles.
Weights remain ephemeral; no new model weights, GPU session, HF transfer,
simulator rollout, commit or publication was created.

Public numerical evidence is in the
[result record](../results/displacement_h4_dynamics_20260914.json).
Registrations, raw predictions, traces, independent verification and dated
continuation notes remain under the ignored local records directory.
