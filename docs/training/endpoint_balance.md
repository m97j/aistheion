# T66: endpoint-balanced H4 learning

Date: 2026-09-14. **Implementation and verification pass; both seeds fail the registered developer criterion.** The fixed-coordinate objective branch stops. No model is adopted and no neighboring weight, step size or longer run follows.

This executes the single comparison selected in [T65](learning_gate_review.md), with the unchanged [proposal](../../configs/experiments/endpoint_balance_v1.json). See the [numerical results](../results/endpoint_balance_20260914.json) and [dedicated runner](../../scripts/run_endpoint_balance.py).

## What ran

Both arms restart from the owned scratch T36 step-1,000 parent, with fresh AdamW and identical source/native sample streams. Only the actual recursive transition and latent predictor train: 446,208 parameters within the 13,121,209-parameter owned model. The separate 115,714-parameter RGB-centroid readout and all perception, belief, fusion, other heads and normalization remain frozen. This is a cached fixed-coordinate learning comparison, not full end-to-end pretraining or a pretrained-model LoRA experiment.

The base is 0.5 source latent/proprioception MSE plus 0.5 native latent/proprioception MSE. The treatment adds native endpoint MSE with coefficient 100. The existing finite-bank identity gives `100*C_hat + 100*M_hat = 100*sample_endpoint_MSE`; this is ordinary squared error, not a new objective. The mean estimator is not clipped or recalibrated.

Use seeds 5114/5115, 200 updates per arm, LR 3e-5, weight decay .01 and gradient clipping 1. Each batch has 32 source rows and seven native group draws with seven candidates per draw. All sample indices match the corresponding T56 base. Both base final hashes and complete traces reproduce T56 exactly.

H4 uses three prefix observations, decision index 2 and target index 6 after four executed actions, or 0.4 seconds. Fit populations remain 100 source episodes / 3,005 windows and 48 native groups / 2,351 valid candidate endpoints, including the unchanged one-endpoint exclusion.

Only after all four endpoints are locked, measure 22 source calibration episodes and 12 native calibration groups / 588 candidates, followed by the existing 12 legacy cases. These are repeatedly inspected developer data, not fresh confirmation. No audit prediction members, original development/test episodes or new simulator rollouts are used. Existing shared feature/metadata containers remain distinct from role-filtered payload and evaluation access.

## Results

Native calibration errors below use equal initial-state-group weighting and canvas units. Legacy regret uses physical block body-origin distance in the fixed candidate bank; it is not the RGB centroid metric or a closed-loop success score.

| Metric | Base 5114 | Endpoint 5114 | Base 5115 | Endpoint 5115 |
| --- | ---: | ---: | ---: | ---: |
| Displacement RMS | 11.8764 | 13.5846 | 11.6885 | 14.0372 |
| Absolute endpoint RMS | 12.9141 | 11.9848 | 12.4679 | 11.8108 |
| Candidate-centered RMS | 8.9040 | 8.7651 | 8.9035 | 8.7620 |
| Native latent MSE | .056334 | .060536 | .055224 | .061005 |
| Native proprioception MSE | .001053 | .001421 | .000947 | .001687 |
| Legacy mean physical regret | 0.0000 | 2.0400 | 0.0000 | 2.0400 |

Displacement MSE worsens by **30.83% and 44.23%** against the paired base. Candidate-centered MSE improves by only **3.09% and 3.15%**, below the registered 10% gain. Actual-versus-zero centered gains are 12.94%/13.00% and pass their checks. A normalized zero absolute action targets canvas center; it is not physical hold.

The paired within-seed displacement gain intervals are [-107.26%, 10.77%] and [-115.77%, -5.82%]. The first includes zero. These descriptive group-bootstrap intervals do not account for repeated developer selection or provide independent pretraining-seed inference.

Calibration persistence RMS is 13.0792, giving the fixed .8-times bound of 10.4634. Both treatment endpoints miss it. These calibration values must not be substituted for the different historical audit-population persistence values.

Absolute native endpoint error improves, yet displacement and decision quality worsen. Source endpoint RMS also increases from 11.7612 to 14.1214 and from 11.8358 to 13.8806. Both source endpoint guards and both native/source proprioception guards fail; native latent retention fails in both seeds, while source latent retention passes only in seed 5114. Every condition and per-case decision/margin is retained in the numerical record.

All original prediction, retention and regret thresholds remain unchanged. Both complete developer decisions fail. No seed averaging, weaker comparator substitution or checkpoint selection rescues the result.

## Qualification, implementation and repairs

The dedicated runner uses the existing base and mean-controlled trainers with fixed coefficient 100. It does not invoke the historical T57 coefficient calibration or audit-opening execution path. A persistent ledger charges every attempted qualification/training update before calling the optimizer, carries cost across registration repairs and enforces the shared cap. Measurement refuses non-calibration roles.

Actual-model checks establish:

- Full-window versus cached total-gradient maximum gap: 8.34e-7.
- Direct ordinary endpoint versus decomposed-objective gradient maximum gap: 1.19e-7.
- Active full-window versus cached loss gap: 1.19e-7; omitted frozen-term gradient maximum: 0.
- Future RGB/proprioception perturbation effect on the selected belief: 0.
- CPU BF16 total-loss relative gap: .000920; auxiliary-gradient relative gap: .003488. Both cosine checks pass; raw FP32 cosine rounding can slightly exceed one, and the verifier independently recomputes in FP64.
- Both arms recover the exact next model/optimizer/sampler/RNG state through RAM serialization; the reference snapshot remains immutable and frozen coordinates stay unchanged.

Two implementation issues are preserved explicitly:

1. Initial preflight incorrectly compared the full scalar loss, including frozen-only terms, with the cached active scalar loss. It stopped before any optimizer update. The repair compares active values, retains full-gradient equivalence and separately requires omitted gradients to be zero. The omitted scalar contribution is .4764956; its derivative on the trained modules is zero. No training objective or threshold changed.
2. The primary qualification summary reported two scalar gaps after a variable had been reused for another batch. The actual qualification comparisons ran before that reuse. The planned fresh repeat captures the correct values and exactly reproduces the scientific outputs. The primary raw report and a two-field erratum are preserved, rather than overwritten.

Verification covers **69 scoped tests**, 385 pinned inputs, 194 exactly matching arrays, all four training traces and final hashes, 96 metric blocks, 48 legacy case evaluations, six bootstrap comparisons and 28 endpoint decisions. The 48 evaluations are four models on the same 12 cases, not 48 independent tasks. Except for declared registration identities and the two repaired report fields, the primary and repeated result JSON match exactly.

Position metrics, group centering, latent/proprioception errors, bootstrap draws, unchanged goal-readout action costs, selection margins and physical regret are recomputed independently from saved arrays. This is not an independently implemented model forward pass or external peer review.

## Compute and decision

The primary and repeat each use 800 pair updates plus six qualification updates. Total: **1,612 updates and 130,572 row presentations**, below the 1,624-update / 131,544-row cap. Repeated endpoints and base replay are verification cost, not additional research seeds. The failed preflight adds zero updates. Row counts refer to optimizer-bearing batches; forward-only qualification and evaluation calls are outside that count and inside the measured execution phases.

Measured execution phases total 58.52 CPU seconds: 5.08 failed preflight, 26.97 primary, 26.47 repeat. Independent verification takes another 1.47 seconds. Phase timing excludes interpreter/import startup, prior input hashing, development and tests; it is not full scratch-pretraining throughput. No GPU allocation, HF transfer, new disk checkpoint or external action occurred. Model states were discarded from RAM after analysis; results and traces remain available for exact replay.

This result rejects the selected coefficient-100 fixed-coordinate recipe. It does not prove continuous infeasibility, defective perception, impossible learning, or that unfreezing a particular module will solve the problem. T54-T65 outcomes and the main `sensorimotor-v1 draft-2026-09-11.8` remain unchanged. Prediction competence, meaningful closed-loop PO evaluation and the confirmatory study remain open.

**Proposed T67, not executed:** transition from this closed diagnostic branch to a task/data admission contract for the next integrated learning and control comparison. Identify the required feedback, observation-history and action-coverage capabilities, define fresh family-level train/developer/final roles, and select a bounded baseline/collection/verifier contract before collecting data or launching another training run. This implements the previously planned environment-capability decision before data/evaluation freeze.

Use the existing native backend if it can supply the selected capabilities. If an essential capability is unsupported, specify one bounded PraxWorld producer slice and verify its actual status before making it a dependency. T66 does not establish that a new simulator is necessary. Follow the [environment admission policy](../integration/environment_boundary.md) and retain the [cue-and-clock failure boundary](../evaluation/po_shortcuts.md). Do not continue this branch with neighboring coefficients, arbitrary extra updates or more one-step optimization probes.
