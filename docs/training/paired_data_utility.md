# Paired-data utility with a frozen representation

T50, 2026-09-14. **Adding fresh paired data improves held-out native prediction
and action discrimination with the same frozen T36 representation. Both seeds
pass the registered diagnostic criteria.**
[Numerical results](../results/paired_data_utility_20260914.json).

This is a trained diagnostic MLP on frozen features. The main perception,
temporal backbone, transition and latent predictor are unchanged. No new
foundation-model checkpoint or closed-loop control result is claimed.

[T49 collection](paired_native_collection.md) failed its geometric support
qualification gate. That failure remains unchanged. T50 separately registered
a direct test of parametric data utility; it does not retrospectively lower
or pass the T49 threshold.

## Fixed comparison

The source data retain4,235 anchors from the original144 training episodes:
100 fit,22 calibration and22 audit episodes. Their representations use the
T47 three-observation cache. T36 previously trained on all144, so source audit
is not representation-held-out evidence.

The new native data contain72 initial-state groups:48 fit,12 calibration and
12 audit, with49 candidate trajectories per group. The one invalid fit endpoint
is excluded, leaving2,351 native fitting rows. All candidate descendants remain
in their parent's role. Native audit was already inspected for T49 data
qualification; it is held out from model fitting, not pristine confirmatory data.

Native feature extraction uses only the three real prefix images, normalized
agent XY and two already executed targets. The first previous action is zero.
Future images, endpoint labels, physical state and numeric goal pose do not
enter the representation. Direct, streamed and alternate cached-prefix
extraction agree within1.20e-6 across all72 groups. The complete T36 parameter
and buffer hash is unchanged.

Each seed4513/4514 has four200-input arms:

- Observable coordinate history, with future-action slots zero.
- Observable coordinate history plus the four future absolute targets.
- Frozen belief history, with future-action slots zero.
- Frozen belief plus the four future absolute targets.

Coordinate history contains image-derived block centroid, observed agent XY,
recent displacements and executed targets; it contains no physical block pose.
All arms use the same128x128SiLU MLP with42,498 trainable parameters.

For each arm, source-only fitting draws128 source examples per update.
Paired fitting draws64 source and64 native examples. Sampling is group-uniform
and then uniform over valid rows/candidates. Both treatments use1,000 AdamW
updates, learning rate0.001, weight decay0.001 and128 examples per update.
Source-fit feature and target normalization is identical across treatments.
Thus the added-data treatment also substitutes half of the source exposure
within a fixed budget; it does not add extra updates.

Both treatments select the earliest minimum native-calibration group-macro RMS
among updates250/500/1000. Source audit and legacy native outcomes cannot select
a checkpoint. This calibration rule differs from T47's source-calibration rule;
these are newly registered controls, not silently relabeled old fits.

## Native audit results

RMS is Euclidean image-centroid displacement error in canvas units, averaged
equally over the12 audit initial-state groups before taking the square root.
Persistence predicts zero block displacement: RMS13.648.

| Seed | Belief + actions, source only | Belief + actions, paired | Paired coordinates + actions | Paired belief, no future actions |
|---|---:|---:|---:|---:|
| 4513 | 10.792 | 8.141 | 7.620 | 10.360 |
| 4514 | 10.086 | 8.175 | 7.929 | 10.328 |

The registered comparisons use MSE gains, not RMS percentage reductions.

| Diagnostic quantity | Seed4513 | Seed4514 |
|---|---:|---:|
| Paired data MSE gain over source-only belief + actions | 43.10% | 34.31% |
| Exploratory95% group-bootstrap interval | [29.33%,55.84%] | [16.45%,49.08%] |
| Future-action MSE gain over paired belief history | 38.25% | 37.35% |
| Corresponding interval | [14.51%,56.56%] | [14.80%,55.36%] |
| Candidate-centered action MSE gain over history | 58.30% | 58.36% |
| Corresponding interval | [50.55%,65.47%] | [52.39%,63.85%] |
| Paired belief RMS / paired coordinate RMS | 1.068 | 1.031 |

All three gains exceed the registered10% minimum, all bootstrap lower bounds
exceed zero, and paired belief prediction beats persistence in both seeds.
The separate representation-closeness bound of1.25x coordinate RMS also passes.

Candidate-centered error removes each initial state's mean prediction and mean
outcome before scoring its action variations. It therefore checks more than a
better average displacement estimate. Paired belief centered RMS is6.364/6.359,
versus9.855 for the corresponding history-only predictors. Moving-above-five-unit
RMS improves from13.234/12.278 to10.371/10.237.

Intervals resample the12 initial-state groups with2,000 bootstrap draws and
fixed seed5014. They are exploratory intervals on this data, not large-sample
claims about new tasks, environments or universal representations. Training
seeds share the same audit states and are not independent datasets.

## Transfer tradeoffs and limits

On the reused legacy12-state x41-candidate bank:

| Quantity | Seed4513: source -> paired | Seed4514: source -> paired |
|---|---:|---:|
| Displacement RMS | 5.673 -> 8.939 | 6.885 -> 8.777 |
| Mean selected-action physical regret within the bank | 10.234 -> 0.000 | 11.435 -> 0.000 |

The selected candidates achieve the best recorded physical endpoint distance
within each fixed bank, but their predicted positions become less accurate.
Zero finite-bank regret is not zero goal error, closed-loop success, robust
planning, or proof of orientation control. The stored physical outcomes are
used only by the evaluator, after checkpoint selection.

Source-audit belief prediction also degrades modestly:6.545->6.715 and
5.992->6.545. The native benefit is therefore not lossless transfer everywhere.

The data treatment changes native contact-state and scene distributions as well
as supplying multiple action outcomes per state. This comparison supports the
utility of the combined data intervention; it does not isolate pure
action-coverage causality. Geometric nearest-reference coverage remained
incomplete under T49's criterion, yet parametric prediction improved under this
separately registered test.

## Verification

- 61 scoped tests passed, including five new group-sampling, target-isolation
  and candidate-centering tests.
- Tests verify that changing native audit and source non-fit targets cannot
  change fitting/selection, and changing native fit labels cannot alter the
  source-only control.
- All249 registered source/input pins verified; no predecessor artifacts changed.
- The complete16-fit comparison was repeated in a fresh process using the
  bound native feature cache. Selected steps, numerical reports and every
  saved prediction array reproduce exactly.
- Independent arithmetic checked198 aggregate score blocks,48 calibration
  checkpoints,192 legacy case selections/errors and six bootstrap comparisons.
  Saved selected-calibration predictions agree exactly.
- Main execution took135.68 seconds on CPU, including native feature extraction.
  Repeat timing is recorded in the numerical summary.
- All16 diagnostic fits trained ephemeral heads in memory. No new model weights,
  GPU allocation, HF/network transfer or simulator rollout was created.
- No measured run failed. The T49 failed qualification flag is preserved.

The new entry point is `scripts/evaluate_paired_utility.py`, with fitting and
scoring helpers in `aistheion.diagnostics.paired_utility`.
Raw features, predictions, registrations and operational records remain local.

## Next T51: connect the actual dynamics path

The registered utility and representation-closeness results support a minimal
test through the actual transition/latent-predictor path. T50's direct MLP sees
the entire proposed H4 action sequence alongside current belief; it does not
establish that the existing recursive dynamics or latent objective uses this
information successfully.

Use the same protected initial-state groups and fixed history contract.
First qualify the readout and target coordinate space on native train/calibration
data: a belief feature, a projected image target and a predicted latent share
a width but are not interchangeable. Retain the successful direct probe as a
diagnostic reference.

Prepare aligned three-observation prefixes and four-action targets for the
existing rollout path, with only the intended decision anchor contributing to
the H4 objective. Do not pad these into a nominal16-step episode or reuse
T43's old sampler/optimizer contract as an exact continuation.

The proposed bounded contrast is a new frozen-perception/belief dynamics branch
with a common source/paired mixture and common budget, comparing the same base
objective with and without a qualified image-displacement/endpoint objective.
Preregister target/readout, loss scale, selection/endpoints and precision,
gradient and recovery checks before execution. Keep masks, real action timing,
normalization buffers and all held-out groups fixed. Inspect both prediction
error and action selection; legacy ranking improvements alone cannot pass
the next research gate.

T51 was unexecuted at the close of T50. Its subsequent
[readout qualification and dynamics comparison](anchored_h4_dynamics.md) are now
complete; the endpoint auxiliary failed its diagnostic utility gate.
Main v1, learned closed-loop control, PO-memory
qualification and the full scratch pre/mid/post-training pipeline remain open.
