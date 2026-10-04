# Candidate-response and action-selection diagnosis

T53, 2026-09-14. **The cache-based diagnosis and independent verification are
complete. No model was trained and no scientific adoption criterion changed.**

In the inspected native calibration groups, most of the missing candidate
response is already missing from the predicted image latents. The frozen
readout can express the observed variation. A separate reused-evaluation
diagnosis explains the T52 selection regression as a small predicted goal-cost
advantage being outweighed by the unchanged action penalty.

This follows [T52](displacement_h4_dynamics.md). Its displacement improvement
and failed complete adoption criteria remain unchanged.

## Data and method

The response study uses only **12 native calibration groups with 49 candidate
futures each**, all sharing the same observed prefix within a group. Source
episode windows are not interchangeable counterfactual candidates and are
excluded from this grouped analysis. No source or native audit array is decoded.

Reuse the five fixed endpoints: the T36 parent, T51/T52 base seeds 5114/5115,
and T52 displacement-objective seeds 5114/5115. The saved arrays contain the
four-step predicted image latents, actual projected endpoint image latents and
RGB centroid targets. Only the existing frozen T41 readout is loaded; neither
the backbone nor a training checkpoint is reconstructed.

Within each group, subtract the candidate mean and measure total centered
energy, prediction-to-target RMS spread ratio, centered error and cosine.
Aggregate energies with equal group weights. Report raw latent coordinates
and coordinates divided by the readout's existing frozen scale; there is no
new normalization fit or performance-based selection.

The second part reuses the **12 legacy primary cases and 41 fixed candidates**.
It is separate from the calibration response study. Physical scores are the
frozen evaluator's Euclidean distance between block body-origin positions.
They are not image-mask centroid distances or closed-loop success.

## Candidate response is compressed before readout

| Calibration response | Parent | Base 5114 | Displacement 5114 | Base 5115 | Displacement 5115 |
|---|---:|---:|---:|---:|---:|
| Predicted / actual latent RMS spread | .127 | .166 | .165 | .165 | .165 |
| Centered latent error reduction versus zero response | 10.47% | 13.24% | 13.22% | 13.28% | 13.26% |
| Predicted XY candidate RMS spread | .703 | 1.027 | 1.024 | 1.039 | 1.040 |

Actual RGB centroid candidate RMS spread is **9.394**. Applying the frozen
readout to the actual projected image latents gives **9.591**. Its centered
error is 84.18% lower than predicting zero candidate response, with response
cosine .923. This is a descriptive paired-error measure, not a newly fitted
explained-variance model or a population-level significance result.

The trained endpoints retain only about **16.5%** of actual latent response
amplitude. Dividing by the readout's frozen coordinate scales produces the
same qualitative result. The action response is not zero, but it is strongly
compressed. T52 mostly improved scene offsets, as its earlier decomposition
suggested.

These observations localize the issue to the output of the combined
transition-and-latent-predictor path. They do not distinguish which internal
module or training limitation is responsible, or prove that the current
architecture cannot learn stronger response.

## Mean/residual interventions separate two explanations

For predicted candidate latents, write `z_hat = predicted_mean + predicted_residual`;
do the same for actual future image latents. Cross the two means with the two
residual sets and apply the unchanged nonlinear readout.

These are **oracle diagnostic interventions**: actual future image information
is used. The mixed latents need not lie on the training distribution. They are
not deployable planner inputs, policies, training examples or a substitute for
a controlled learning experiment.

| Intervention, displacement endpoints | Seed 5114 | Seed 5115 |
|---|---:|---:|
| Predicted mean + true residual: XY spread / actual-image readout spread | .998 | .996 |
| True mean + predicted residual: same ratio | .111 | .113 |

Replacing the mean alone leaves candidate response weak. Providing true
candidate residuals at the predicted mean almost restores the full response.
Thus a readout operating-point shift alone is insufficient to explain the
compression in these groups. The frozen readout has useful response capacity
at the current predicted mean.

The preregistered engineering routing rule requires actual-image centered
error reduction of at least .5, predicted-residual spread below .5 at the true
mean, and true-residual spread of at least .5 at the predicted mean. All five
endpoints route to **candidate-centered supervision qualification**.
These thresholds select the next diagnostic priority; they are not scientific
adoption gates or proof of a unique causal explanation.

## Why the legacy action choice worsened

The preserved cost is

`norm(predicted_xy - readout(goal_latent))/512 + .001*mean(relative_action^2)`.

Seven fixed diagnostics compare the original cost, removing its action penalty,
using actual future image readouts, using actual future RGB centroids, correcting
the prediction mean, replacing candidate residuals, and replacing the goal
readout with its image centroid. All actual-future substitutions are explicitly
oracle analyses. Physical evaluator labels only score already computed costs.

The two T52 displacement endpoints each incur regret in **one case,
contact-11**: candidate 7 is selected rather than candidate 6.
That case's physical regret is 24.480, producing the previously reported
mean regret **2.040 across 12 cases**.

| Cost difference in contact-11 | Seed 5114 | Seed 5115 |
|---|---:|---:|
| Predicted goal-only advantage of candidate 6 | .000496887 | .000328230 |
| Extra action penalty for candidate 6 | .000500000 | .000500000 |
| Penalized advantage of candidate 7, FP64 recomputation | .000003113 | .000171770 |

The unchanged penalty outweighs the compressed predicted goal improvement.
This is not an exact floating-point tie; the selection repeats, and recomputing
the differences in FP64 preserves the reversal.

Removing the penalty yields zero finite-bank regret for both displacement
endpoints on these reused cases. Supplying actual future image readouts or
actual RGB centroid costs also yields zero regret. These analyses explain
the observed reversal; **the penalty is not removed from the protocol and T52
is not reclassified as successful**.

Goal-readout error and offsets can also affect choices: replacing only the goal
centroid or correcting only the prediction mean does not reliably remove regret
across all cases. Replacing candidate residuals does remove it in this bank,
but uses unavailable future information. No new policy is selected from these
oracle results.

## Next T54: qualify grouped candidate supervision

The planned successor is an isolated candidate-centered objective, qualified
before any bounded training comparison. For valid candidate endpoints from one
initial-state group, the proposed auxiliary compares

`(readout(z_hat_k) - mean_j readout(z_hat_j))`

with

`(RGB_centroid_k - mean_j RGB_centroid_j)`.

This removes a shared scene offset from the auxiliary signal and directly tests
candidate-response learning. The predicted mean must remain differentiable;
only the image labels are detached. It remains a proposal, not an implemented
or measured improvement.

Register a group-aware native sampler and masks first. If full valid candidate
groups or grouped minibatches replace T52's independent row sampler, apply the
same new sampler to **both** base and treatment arms. Do not claim exact T52
optimizer/sampler continuation. Define source/native loss weighting, valid
candidate counts, gradient scaling, precision and exact recovery before fitting.
Retain the original base latent/proprio objectives, fixed representation and
physical/absolute-endpoint safeguards.

Keep the original action penalty during that contrast. Any later cost-scale
calibration must be a separately registered comparison using permitted fit/
calibration cases and fresh evaluation, not a way to erase contact-11's failure.
There is no justification here for automatically changing architecture,
increasing model scale, rebuilding a simulator, or sweeping steps and weights.

T54 is **planned, not executed**. The broader main v1, PO and learned closed-loop
control claims remain unqualified. The T49 geometric gate and T51/T52 failed
adoption criteria are preserved. These reused developer data still require a
fresh confirmatory study before broad conclusions.

## Verification and artifacts

The new [diagnostic helpers](../../src/aistheion/diagnostics/candidate_response.py)
and [runner](../../scripts/diagnose_candidate_response.py) require a prior
hash-bound registration and a fresh output directory.

- Eight scoped tests pass, including offset invariance, amplitude compression,
  exact mean/residual reconstruction, equal-group weighting and stable tie rules.
- Independent verification checks 280 pinned inputs, 533 response-statistic
  blocks, 240 readout interventions and 420 legacy cost/selection calculations.
- A fresh process reproduces all 811 output arrays and all non-timing results.
- Stored predicted readouts and original legacy costs are reproduced; the
  readout remains frozen and no audit arrays are scored.

The main run took 6.10 seconds and the repeat 5.74 seconds on CPU. No optimizer
updates, backbone reconstruction, new weights, GPU session, HF transfer,
simulator rollout, commit or publication occurred.

The [public result record](../results/candidate_response_20260914.json) contains
the numerical summary. Registrations, raw diagnostic arrays, access receipts,
independent verification and dated continuation notes remain under the ignored
local records directory.
