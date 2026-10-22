# Cue first-choice task contract and developer corpus

Evidence date: 2026-09-28. Status: **task contract frozen for the developer / fit roles; corpus collected; memory requirement unvalidated; no learned control trained.** Study: sensorimotor-v1, protocol [draft-2026-09-11.8](../protocols/v1/experimental_protocol.md). Machine-readable record: [po_cue_first_choice_corpus_20260928.json](../results/po_cue_first_choice_corpus_20260928.json).

The primary partial-observation task of the four-arm study is the cue first-choice family of the [partial-observation proposal](../evaluation/po_contract.md) and the [native manipulation witnesses](../evaluation/po_manipulation.md): a timed cue panel names one of two reachable block targets, the panel disappears, the agent holds through a hidden interval, and the first free decision must enter the required target first (entering the other first is terminal failure). The two treatments are the retained cue (window [0, 2), decision at observation 18, gap 16 ticks) and the contradictory update (windows [0, 2) and [4, 6), gap 12 ticks); the scripted prefix is 18 zero commands; observations are 3 x 288 x 224 (native 224 plus the 64-row cue panel).

## Generator and split

Of the 240 registered centers, 37 failed construction (the native reset settling moved the requested initial state) and 5 failed validation (the reset settling moved a measured cue target), all recorded and none resampled; the 198 passed families are two below the registered 200-family threshold, so the corpus is reported as short by the registered rule rather than extended. The generator's registration record and its two amendments (a validation-stage failure tolerance added after the first validation aborted on one family; the source pins updated because the validator pins its own source) are kept with the unit. Block centers were drawn once with a private root inside the extended candidate envelope (x 165 to 345, y 85 to 315, every route waypoint inside the 20-unit canvas margin), with the waypoint duration drawn from 20, 24 and 28 ticks; nothing was resampled on any outcome. Physical reachability is established per family by construction (both recorded routes must move the block at least 40 units and end at their target first) and by validation of every route under both cue assignments in two processes with an exact replay comparison. The split is by physical connected components with a registered seed: the developer count is fixed at 48 components and the train count is the number of passed components minus it; 48 final-reserved centers are listed under a separate root and remain physically ungenerated until the freeze artifact opens final access.

| Outcome | Value |
|---|---:|
| Centers requested / families constructed / failed | 240 / 198 / 42 |
| Episodes (four per family: two treatments x two sides) | 792 (600 train, 192 developer) |
| Transitions | 96840 |
| Block displacement of the recorded routes (min / median / max, canvas units) | 70.0 / 83.1 / 90.0 |
| Fresh-process replay exact | True |
| Short of the registered 200-family threshold | yes: reported as short by the registered rule, not extended |
| Construction / validation A / validation B / collection (seconds) | 120 / 680 / 771 / 703 |

## Failure rules registered for the learned arms

The control score S of the four-arm matrix is the required-target first-choice rate on the developer families (chance 0.5). Before the freeze artifact, on the developer families: a tuned reactive policy without the cue in its history must read at or below 0.60 (no cue or clock shortcut), an equal-history attention policy with the complete cue must read at or above 0.75 on the retained treatment (learnable under the registered exposure), the reveal control must read at or above 0.90, and the cue-free control at or below 0.60. None of these is evaluated by this unit; failing any of them withholds the corpus from the confirmatory study.

## Boundaries

One physical family recipe (translated upright-T vertical pushes, two recorded routes, three waypoint durations) is not broader manipulation coverage and not a benchmark. The scripted teacher follows the recorded correct route, so the corpus can be solved by choosing between the two routes from the cue; whether world dynamics must be learned is decided by the failure rules, not by this collection. The main protocol stays draft-2026-09-11.8; this page freezes the task contract and the developer / fit corpus, not the freeze artifact of the protocol's section 9.

## Behavior-cloning adapter selection

The common policy adapter of the four-arm study was selected on this corpus with two candidates on the same attention-history developer model (224 x 288, width 64, reset-origin history of 224 with the 18-tick prefix excluded from the targets): the deterministic tanh regression head (masked MSE) and a per-dimension discretized head (21 uniform bins on [-1, 1], cross-entropy, expectation decode), each at three registered learning rates, one seed, one exposure (1,000 updates of 8 episode windows, about 13 passes over the 600 training episodes), in one GPU session; the developer evaluations ran locally with the registered evaluator over the 192 developer episodes at a free horizon of 200 ticks ([po_bc_adapter_selection_20260928.json](../results/po_bc_adapter_selection_20260928.json)). The selection metric is the required-target first-choice rate under the normal full-history intervention (chance 0.50). The reading is that neither adapter learns the task under the registered exposure (both at or below 0.60) (`not_learnable`).

| Arm | Training | Full-history first-choice rate | Retained / conflict | Developer BC term at 1,000 | Seconds per update |
|---|---|---:|---:|---:|---:|
| deterministic-lr0.0001 | completed | 0.00 | 0.00 / 0.00 | 0.0058 | 0.71 |
| deterministic-lr0.0003 | completed | 0.00 | 0.00 / 0.00 | 0.0039 | 0.71 |
| deterministic-lr0.001 | completed | 0.00 | 0.00 / 0.00 | 0.0015 | 0.71 |
| discretized-lr0.0001 | completed | 0.08 | 0.07 / 0.08 | 0.1562 | 0.71 |
| discretized-lr0.0003 | completed | 0.14 | 0.14 / 0.14 | 0.0231 | 0.71 |
| discretized-lr0.001 | completed | 0.00 | 0.00 / 0.00 | 0.0130 | 0.72 |

 The failure-rule readings V/R/X are defined for a learnable selected adapter and were not taken. Post-hoc, unregistered diagnostics on the same evaluations locate the failure at the first free decision. Closed loop, the policies move (median agent displacement over free control 222 canvas units for discretized-lr0.0003, 352 for deterministic-lr0.001) but rarely enter either endpoint region (52 of 192 arrivals for discretized-lr0.0003, 0 for deterministic-lr0.001), and among arrivals the required endpoint is chosen at the paired-route chance (26 of 52 for discretized-lr0.0003). Under open-loop teacher forcing on the recorded developer observations (1808 post-prefix ticks of 16 episodes) the commands agree with the teacher's (error 0.0013 for deterministic-lr0.001 and 0.0011 for discretized-lr0.0003 against 0.0365 for the constant mean predictor and 0.0068 for copying the previous command; cosine 0.98 and 0.98), and zeroing the previous-command input leaves them almost unchanged (cosine between the two streams 0.994 and 0.992), so the agreement is not a copy of the previous command. The agreement does not include the decision itself: at the first free tick, where the closed-loop observation history equals the recorded one (agent position error 0), the closed-loop command differs from the teacher's by 0.35 (deterministic-lr0.001) and 0.36 (discretized-lr0.0003) against a teacher command of norm 0.50, and the agent is 89 and 95 canvas units off the teacher's path eight ticks later. Under teacher forcing the same holds (32 developer episodes): the first free command's error is 0.35 (deterministic-lr0.001) and 0.36 (discretized-lr0.0003) with a median cosine of 0.70 and 0.71 to the teacher's, while four ticks into the teacher's route the error is 0.006 and 0.007 (cosine 1.00 and 1.00); with the proprioceptive velocity fields zeroed the first command changes little (0.35 and 0.36) and the agreement four ticks in falls to 0.32 and 0.36 (cosine 0.64 and 0.53). The adapters learned to continue the observed motion from the velocity and the frames, which predicts every route tick but the first; the one tick per episode that requires the cue held in memory is not learned under this exposure, and the closed loop, which never receives the teacher's first move, wanders from it. These readings suggest that the next unit measure the first free command's teacher-forced error alongside the rate, and that an exposure step alone may not reach the decision tick, whose share of the policy loss is about one tick in sixty. 

The adapter selection's training profile was loader-bound (0.712 s per update: 81% episode decoding and host-side float conversion, 11% transfer, 8% GPU compute; 6.4 GB of the GPU's 102 GB in use). A host cache of the decoded episodes (20 GB; the 600 training episodes are 14.3 GB decoded) with uint8 image transport converted on the device gives 0.147 s per update with the training ledger identical bit for bit to the reference arm ([loader_transport_probe_20260929.json](../results/loader_transport_probe_20260929.json)); the exposure step runs under this transport.The registered next step by the decision rule: neither adapter learns the task under the registered exposure: one registered exposure step (more updates or a larger model) is the next unit, with the same search cap; not a change of task. No gate is declared.

## Exposure step of the adapter selection

The registered next step of the adapter selection was one exposure step under the same search cap: the same six arms (deterministic tanh head and discretized head, learning rates 1e-4 / 3e-4 / 1e-3, seed 1211, batch 8, context 224, prefix 18) trained for 4,000 updates (four times the selection exposure; the cosine schedule stretched to the new length) with the cached uint8 loader transport, in one GPU session; the developer evaluations ran locally with the registered evaluator over the 192 developer episodes at a free horizon of 200 ticks ([po_bc_exposure_step_20260929.json](../results/po_bc_exposure_step_20260929.json)). The selection metric is again the required-target first-choice rate under the normal full-history intervention (chance 0.50); the first free command's teacher-forced error and cosine to the teacher's command (32 developer episodes; the first free tick and tick 4) are read alongside as a descriptive signal of whether the exposure reaches the decision tick. The reading is that neither adapter learns the task under the four-fold exposure either (both at or below 0.60) (`not_learnable`).

| Arm | Training | Full-history first-choice rate | Retained / conflict | Developer BC term at 4,000 | First free command error / cosine | Tick-4 error / cosine |
|---|---|---:|---:|---:|---:|---:|
| deterministic-lr0.0001 | completed | 0.00 | 0.00 / 0.00 | 0.0019 | 0.35 / 0.71 | 0.01 / 1.00 |
| deterministic-lr0.0003 | completed | 0.00 | 0.00 / 0.00 | 0.0011 | 0.35 / 0.71 | 0.00 / 1.00 |
| deterministic-lr0.001 | completed | excluded | excluded / excluded | 0.0011 | 0.35 / 0.71 | 0.00 / 1.00 |
| discretized-lr0.0001 | completed | 0.01 | 0.01 / 0.00 | 0.0144 | 0.35 / 0.71 | 0.00 / 1.00 |
| discretized-lr0.0003 | completed | excluded | excluded / excluded | 0.0126 | 0.35 / 0.71 | 0.00 / 1.00 |
| discretized-lr0.001 | completed | excluded | excluded / excluded | 0.0123 | 0.35 / 0.71 | 0.00 / 1.00 |

The failure-rule readings V/R/X are defined for a learnable selected adapter and were not taken. Three completed arms (deterministic 1e-3, discretized 3e-4 and 1e-3) are excluded from the registered selection by the training record's divergence rule as registered (a per-step total rising more than 3x above its minimum), which on a 4,000-update ledger flags single hard batches of finite, non-diverging runs (their 100-step medians stay within 1.1x of the minimum); the registered reading stands, and an unregistered alternative over all six arms under the smoothed rule (best rates 0.037 deterministic, 0.073 discretized) is recorded beside it in the result file; both read the same key. The first free command's teacher-forced error is 0.35 with a median cosine of 0.71 on every arm (the same hedge between the two routes as at 1,000 updates) while from tick 1 on the error is below 0.011 with cosine 1.00, and the developer BC term plateaus from about update 1,500 at the floor this one unlearned tick sets, so the exposure step reached its ceiling without reaching the decision. The registered next step by the decision rule: neither adapter learns the task under the four-fold exposure: the exposure step of the update count is exhausted; the next registered change is the objective's credit assignment at the decision tick (a registered adapter / objective change: the policy loss reweighted toward the first free decision, or the decision tick supervised as a separate term), not a change of task and not a larger model unless the auxiliary reading shows the first command learned while the rate stays low. No gate is declared.

## The decision tick at parity in the behavior-cloning term

The adapter selection and its exposure step located the failure at the single cue-conditioned tick per episode, whose share of the behavior-cloning term is one in about 104. This unit changes one thing: the first free decision of every window is weighted 100 in a weighted mean of the term (parity with the 103 other post-prefix targets of a mean training episode; about half of the term), with the same six arms, seed, batch and the selection exposure of 1,000 updates and the cached uint8 loader, in one GPU session; the developer evaluations ran locally with the registered evaluator over the 192 developer episodes at a free horizon of 200 ticks ([po_bc_decision_tick_weight_20260929.json](../results/po_bc_decision_tick_weight_20260929.json)). The selection metric is the required-target first-choice rate under the full-history intervention (chance 0.50); the first free command's teacher-forced error and cosine (32 developer episodes; the first free tick and tick 4) are read alongside, and, with the rate low, the reveal intervention on the best arm per adapter separates a cue that is not read from a cue that is not held. The reading is that neither adapter learns the task with the decision tick at parity either (both at or below 0.60) (`not_learnable`: cue_not_read).

| Arm | Full-history first-choice rate | Retained / conflict | Best weighted developer term (tracking) | First free command error / cosine | Tick-4 error / cosine |
|---|---:|---:|---:|---:|---:|
| deterministic-lr0.0001 | 0.00 | 0.00 / 0.00 | 0.0342 | 0.35 / 0.71 | 0.11 / 1.00 |
| deterministic-lr0.0003 | 0.00 | 0.00 / 0.00 | 0.0335 | 0.35 / 0.71 | 0.06 / 1.00 |
| deterministic-lr0.001 | 0.00 | 0.00 / 0.00 | 0.0320 | 0.35 / 0.71 | 0.02 / 1.00 |
| discretized-lr0.0001 | 0.00 | 0.00 / 0.00 | 0.5007 | 0.35 / 0.71 | 0.14 / 0.99 |
| discretized-lr0.0003 | 0.00 | 0.00 / 0.00 | 0.3724 | 0.35 / 0.71 | 0.06 / 1.00 |
| discretized-lr0.001 | 0.00 | 0.00 / 0.00 | 0.3501 | 0.35 / 0.71 | 0.01 / 1.00 |

The failure-rule readings V/R/X are defined for a learnable selected adapter and were not taken. With the required target visible at the decision (reveal), deterministic-lr0.001 reaches 0.00 (cue_not_read). With the required target visible at the decision (reveal), discretized-lr0.001 reaches 0.00 (cue_not_read). The reveal reading presupposes that the policy executes a route to an endpoint: under the full-history and the reveal interventions no episode of any arm arrived at either endpoint (every episode at the deadline), so the letter of the rule reads cue_not_read while the evidence is that the reweighted term produced policies that no longer complete a route at all, which the selection and the exposure step did (0 to 52 arrivals of 192). The first free command is the same hedge as at weight 1 (error 0.35, cosine 0.71 on every arm), so the actor's output at the decision carries no cue information whatever the loss share; the route ticks (tick 1 to 4) fit worse (error 0.01 to 0.14 against 0.002 to 0.01). The registered branch stands; the unregistered alternative recorded beside it is that the next step should test cue availability directly (whether the belief at the decision, or the encoder's features of the cue frames, predict the cue side) before any further training. The remote training ledgers of this unit were lost with the session (the collection failed and the session was released before the count check; recorded in the result file), so the training record is what the snapshots carry: the trainer contract (the objective weight, the 1,000 updates, the loader, the seed and learning rate) and the checkpoint tracking's best weighted developer total. The registered next step by the decision rule: the first command still hedges at parity and the reveal intervention leaves the best arm's rate below 0.75: the cue panel is not read by the developer encoder at all; the next registered change is the cue-reading capacity (a registered model change: patch or width on the cue panel, or a cue-aware pooling), not the objective weight and not the exposure. No gate is declared.

## Where the cue is available along the model's path

The three learned-arm units read the same first free command on every trained arm, so this diagnostic asks, on recorded developer episodes and without training or an environment, where the cue is available along the path ([cue_availability_probe_20260930.json](../results/cue_availability_probe_20260930.json); the public script `scripts/probe_cue_availability.py`). The instrument is the developer pair, two episodes of one family that differ only in the cue: for the raw cue panel, the vision encoder's pooled features of the cue frames, and the actor's belief right after the cue and at the decision tick under teacher forcing over the recorded prefix, the within-pair separation (the distance between the two sides' feature vectors relative to the feature magnitude) is read next to the across-family spread (two different scenes) and the encoder's response to the panel itself (cue frame against blank frame of the same episode). A linear probe on the symmetrized within-pair differences is reported but descriptive: the cue's rendering differs per family, and even the raw-pixel probe reads chance (the two sides' panels differ by 9.5e-02 of the panel magnitude, as much as two families' panels, 1.0e-01). The reading is that the pooled visual feature is near-constant across scenes and cues on every trained snapshot and already at initialization, so the actor's belief cannot carry the cue whatever the objective or the exposure (`vision_path_blind:architectural`).

| Model | Encoder cue separation (R2) | Encoder scene spread (R3) | Encoder panel response (R4) | Belief cue after the cue (R5) | Belief cue at the decision (R6) | Belief scene spread at the decision |
|---|---:|---:|---:|---:|---:|---:|
| t107 deterministic-lr0.0001 | 7.1e-04 (cue_blind) | 2.2e-03 (scene_blind) | 3.8e-02 | 3.9e-04 (cue_absent) | 4.1e-05 (cue_absent) | 2.8e-01 |
| t107 deterministic-lr0.0003 | 3.2e-04 (cue_blind) | 1.0e-03 (scene_blind) | 4.7e-02 | 1.8e-04 (cue_absent) | 5.2e-05 (cue_absent) | 2.7e-01 |
| t107 deterministic-lr0.001 | 1.8e-04 (cue_blind) | 6.0e-04 (scene_blind) | 1.1e-01 | 8.0e-05 (cue_absent) | 3.4e-05 (cue_absent) | 1.8e-01 |
| t107 discretized-lr0.0001 | 3.8e-04 (cue_blind) | 1.3e-03 (scene_blind) | 6.3e-02 | 3.0e-04 (cue_absent) | 4.0e-05 (cue_absent) | 1.7e-01 |
| t107 discretized-lr0.0003 | 1.5e-04 (cue_blind) | 5.5e-04 (scene_blind) | 6.3e-02 | 8.0e-05 (cue_absent) | 1.9e-05 (cue_absent) | 1.2e-01 |
| t107 discretized-lr0.001 | 9.2e-05 (cue_blind) | 3.3e-04 (scene_blind) | 6.8e-02 | 1.7e-05 (cue_absent) | 3.2e-06 (cue_absent) | 5.8e-02 |
| t108 deterministic-lr0.0001 | 3.6e-04 (cue_blind) | 1.1e-03 (scene_blind) | 6.1e-02 | 3.8e-04 (cue_absent) | 1.4e-04 (cue_absent) | 3.2e-01 |
| t108 deterministic-lr0.0003 | 1.6e-04 (cue_blind) | 5.3e-04 (scene_blind) | 6.5e-02 | 1.3e-04 (cue_absent) | 4.8e-05 (cue_absent) | 1.9e-01 |
| t108 deterministic-lr0.001 | 1.2e-04 (cue_blind) | 4.1e-04 (scene_blind) | 1.6e-01 | 3.7e-05 (cue_absent) | 1.6e-05 (cue_absent) | 1.1e-01 |
| t108 discretized-lr0.0001 | 1.7e-04 (cue_blind) | 5.8e-04 (scene_blind) | 5.4e-02 | 1.1e-04 (cue_absent) | 1.8e-05 (cue_absent) | 1.1e-01 |
| t108 discretized-lr0.0003 | 1.1e-04 (cue_blind) | 3.8e-04 (scene_blind) | 6.3e-02 | 2.7e-05 (cue_absent) | 6.1e-06 (cue_absent) | 6.6e-02 |
| t108 discretized-lr0.001 | 6.9e-05 (cue_blind) | 2.3e-04 (scene_blind) | 1.7e-01 | 7.3e-06 (cue_absent) | 1.9e-06 (cue_absent) | 8.0e-02 |
| t109 deterministic-lr0.0001 | 3.9e-04 (cue_blind) | 1.2e-03 (scene_blind) | 5.5e-02 | 2.2e-04 (cue_absent) | 2.0e-05 (cue_absent) | 3.0e-01 |
| t109 deterministic-lr0.0003 | 2.4e-04 (cue_blind) | 7.6e-04 (scene_blind) | 5.3e-02 | 1.1e-04 (cue_absent) | 1.4e-05 (cue_absent) | 2.2e-01 |
| t109 deterministic-lr0.001 | 1.8e-04 (cue_blind) | 6.0e-04 (scene_blind) | 6.9e-02 | 5.8e-05 (cue_absent) | 1.6e-05 (cue_absent) | 1.6e-01 |
| t109 discretized-lr0.0001 | 3.2e-04 (cue_blind) | 1.1e-03 (scene_blind) | 6.0e-02 | 1.1e-04 (cue_absent) | 9.3e-06 (cue_absent) | 9.6e-02 |
| t109 discretized-lr0.0003 | 1.6e-04 (cue_blind) | 5.3e-04 (scene_blind) | 5.7e-02 | 3.5e-05 (cue_absent) | 3.1e-06 (cue_absent) | 5.5e-02 |
| t109 discretized-lr0.001 | 9.2e-05 (cue_blind) | 3.3e-04 (scene_blind) | 5.8e-02 | 1.2e-05 (cue_absent) | 9.4e-07 (cue_absent) | 3.9e-02 |
| rand1211 | 1.1e-03 (weak) | 3.7e-03 (scene_blind) | 7.2e-02 | 6.3e-04 (cue_absent) | 4.0e-05 (cue_absent) | 4.4e-01 |
| rand1212 | 1.4e-03 (weak) | 4.8e-03 (scene_blind) | 7.9e-02 | 8.1e-04 (cue_absent) | 5.6e-05 (cue_absent) | 5.0e-01 |
| rand1211 initial | 7.2e-02 (cue_read) | 2.6e-01 (scene_sensitive) | 1.1e+00 | 6.9e-02 (cue_enters) | 3.0e-03 (weak) | 9.1e-01 |
| rand1212 initial | 1.2e-01 (cue_read) | 3.5e-01 (scene_sensitive) | 1.1e+00 | 1.1e-01 (cue_enters) | 3.7e-03 (weak) | 9.6e-01 |
| rand1211 rms | 1.1e-03 (weak) | 3.7e-03 (scene_blind) | 7.2e-02 | 7.5e-04 (cue_absent) | 1.7e-05 (cue_absent) | 3.8e-01 |
| rand1211 both | 7.2e-02 (cue_read) | 2.6e-01 (scene_sensitive) | 1.1e+00 | 4.8e-02 (cue_enters) | 1.3e-03 (weak) | 8.3e-01 |

Bands: cue separations at or above 1e-2 read present, at or below 1e-3 absent; the scene spread at or above 5e-2 reads scene-sensitive, at or below 1e-2 scene-blind; the panel response at or above 1e-2 reads responding. The candidate pre-test on untrained networks: vision_standardization=initial: restores_reading (encoder cue separation 7.2e-02, 1.2e-01, scene spread 2.6e-01, 3.5e-01, belief at the decision 3.0e-03, 3.7e-03); fusion_normalization=rms: not_carried_forward (encoder cue separation 1.1e-03, scene spread 3.7e-03, belief at the decision 1.7e-05); both: restores_reading (encoder cue separation 7.2e-02, scene spread 2.6e-01, belief at the decision 1.3e-03). The registered next step by the decision rule: the pooled visual feature is near-constant by construction (attention pooling over the patch tokens of mostly white frames), so no training unit on this path could read the cue; the next registered change is the model's pooled-feature standardization (vision_standardization=initial, the existing option) if R7 reads restores_reading, registered as a single model change on the T107 arms and exposure, with this probe rerun on the trained snapshots as the first reading. No gate is declared.

## The pooled-feature fold on the behavior-cloning arms

The cue availability probe read the developer model's visual path as blind by construction and the existing `vision_standardization=initial` option (a one-time fold of the pooled feature's per-dimension mean and standard deviation on the first training batch into the pool's output projection) as restoring the encoder's cue and scene sensitivity at initialization. This unit changes one thing against the adapter selection: that fold, reading only the real observations of the padded windows, with the same six arms, seed, batch, the selection exposure of 1,000 updates, the plain behavior-cloning term and the cached uint8 loader, in one GPU session ([po_bc_vision_fold_20260930.json](../results/po_bc_vision_fold_20260930.json)). The first reading is the probe on the six trained snapshots (encoder cue separation R2 and scene spread R3, belief cue separation right after the cue R5 and at the decision tick R6; the probe's bands), then the required-target first-choice rate under the full-history intervention (chance 0.50) and the first free command's teacher-forced error and cosine. The reading is that neither adapter learns the task with the fold either (both at or below 0.60) (`not_learnable`: cue_not_read).

| Arm | Encoder cue (R2) | Encoder scene (R3) | Belief cue after the cue (R5) | Belief cue at the decision (R6) | Full-history first-choice rate | Developer BC term at 1,000 | First free command error / cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| deterministic-lr0.0001 | 1.2e-02 (cue_read) | 4.1e-02 | 1.2e-02 | 1.3e-04 (cue_absent) | 0.05 | 0.0157 | 0.47 / 0.45 |
| deterministic-lr0.0003 | 2.3e-03 (weak) | 8.2e-03 | 2.3e-03 | 1.1e-04 (cue_absent) | 0.00 | 0.0082 | 0.39 / 0.71 |
| deterministic-lr0.001 | 4.1e-04 (cue_blind) | 1.5e-03 | 4.0e-04 | 1.1e-05 (cue_absent) | 0.00 | 0.0064 | 0.35 / 0.71 |
| discretized-lr0.0001 | 1.0e-02 (cue_read) | 3.3e-02 | 9.5e-03 | 6.0e-04 (cue_absent) | 0.00 | 0.6273 | 0.47 / 0.52 |
| discretized-lr0.0003 | 2.1e-03 (weak) | 7.2e-03 | 2.1e-03 | 3.0e-04 (cue_absent) | 0.04 | 0.3871 | 0.40 / 0.62 |
| discretized-lr0.001 | 7.2e-04 (cue_blind) | 2.5e-03 | 7.3e-04 | 2.7e-04 (cue_absent) | 0.00 | 0.2447 | 0.45 / 0.70 |

The failure-rule readings V/R/X are defined for a learnable selected adapter and were not taken. With the required target visible at the decision (reveal), deterministic-lr0.0001 reaches 0.00 (cue_not_read). With the required target visible at the decision (reveal), discretized-lr0.0003 reaches 0.00 (cue_not_read). The probe on the trained snapshots qualifies that letter: the fold survives training only at the smallest learning rate (encoder cue separation 1.2e-2 at 1e-4, 2.3e-3 at 3e-4, 4.1e-4 at 1e-3 for the deterministic head; the same order for the discretized head), so behavior cloning drives the visual feature back toward a constant in proportion to the learning rate; where it survives, the cue enters the belief right after the cue (1.2e-2 at tick 1) and is gone by the decision (1.3e-4 at tick 18), which is the memory path, not the encoder. The reveal intervention shows the panel at the decision, a visual input the trained policies never saw, and no episode of either best arm reaches an endpoint under it, so its rate reads 'cue not read' by the letter while the evidence is a policy that does not execute under that input. The route fit is also worse than without the fold (developer BC term 0.006 to 0.016 against 0.0011 to 0.0058 at the same exposure; tick-1 command error 0.04 to 0.41 against 0.01), so the exposure of this model is not the selection exposure. The registered next step by the decision rule: the first command still hedges at parity and the reveal intervention leaves the best arm's rate below 0.75: the cue panel is not read by the developer encoder at all; the next registered change is the cue-reading capacity (a registered model change: patch or width on the cue panel, or a cue-aware pooling), not the objective weight and not the exposure. No gate is declared.

## The running standardization of the pooled visual feature

The pooled-feature fold restored the encoder's sensitivity at initialization and lost it under behavior cloning in proportion to the learning rate. This unit changes one thing against the adapter selection: `vision_standardization=running`, a per-dimension standardization of the pooled visual feature over the real observations of every training batch (running estimates at inference; no affine after it, so the objective cannot shrink it back; no extra parameters), with the same six arms, seed, batch, the selection exposure of 1,000 updates, the plain behavior-cloning term and the cached uint8 loader, in one GPU session ([po_bc_vision_running_20260930.json](../results/po_bc_vision_running_20260930.json)). The first reading is the scale reading of the probe on the six trained snapshots (scale kept when the encoder cue separation reads present on all six arms), then the probe's other readings, the required-target first-choice rate under the full-history intervention (chance 0.50) and the first free command's teacher-forced error and cosine. The scale reading is `scale_lost`; the reading is that neither adapter learns the task with the running standardization either (both at or below 0.60) (`not_learnable`: scale_lost).

| Arm | Encoder cue (R2) | Encoder scene (R3) | Belief cue after the cue (R5) | Belief cue at the decision (R6) | Full-history first-choice rate | Developer BC term at 1,000 | First free command error / cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| deterministic-lr0.0001 | 2.1e-03 (weak) | 6.8e-03 | 1.9e-03 | 3.8e-04 (cue_absent) | 0.00 | 0.0057 | 0.36 / 0.71 |
| deterministic-lr0.0003 | 1.1e-03 (weak) | 3.2e-03 | 1.1e-03 | 3.2e-04 (cue_absent) | 0.00 | 0.0044 | 0.35 / 0.71 |
| deterministic-lr0.001 | 3.9e-04 (cue_blind) | 1.2e-03 | 3.7e-04 | 1.8e-04 (cue_absent) | 0.03 | 0.0014 | 0.35 / 0.71 |
| discretized-lr0.0001 | 8.0e-04 (cue_blind) | 2.4e-03 | 7.9e-04 | 3.0e-04 (cue_absent) | 0.01 | 0.1890 | 0.36 / 0.71 |
| discretized-lr0.0003 | 6.1e-04 (cue_blind) | 1.8e-03 | 6.0e-04 | 2.3e-04 (cue_absent) | 0.00 | 0.0658 | 0.39 / 0.60 |
| discretized-lr0.001 | 7.9e-04 (cue_blind) | 2.8e-03 | 7.1e-04 | 1.6e-04 (cue_absent) | 0.02 | 0.0156 | 0.35 / 0.70 |

The failure-rule readings V/R/X are defined for a learnable selected adapter and were not taken. With the required target visible at the decision (reveal), deterministic-lr0.001 reaches 0.00 (cue_not_read). With the required target visible at the decision (reveal), discretized-lr0.001 reaches 0.00 (cue_not_read). The standardization did what it promises and not what was needed: the pooled feature keeps unit spread per dimension (the encoder's response to the panel's presence is 1.0 of the feature magnitude on every arm), but that variance is carried by the panel's on / off and the scene, not by the cue, and behavior cloning still drives the cue's share down (encoder cue separation 4e-4 to 2e-3 after 1,000 updates against 0.07 to 0.12 at initialization, about 20 times the fold's 5e-5 at the same learning rate in a 40-update smoke), so the first free command is the same hedge (cosine 0.71 on every arm) and the belief at the decision carries no cue (2e-4 to 4e-4). A constraint on the total variance cannot make the objective keep a direction it does not use; the reveal intervention again shows no execution under an input the policies never saw. The registered next step by the decision rule: the running standardization did not keep the visual scale under behavior cloning (R2 cue_blind on an arm): the standardization form is exhausted at this level; the next registered change is on the objective's use of the visual pathway (an auxiliary visual term) or on the pooling itself, chosen after the per-arm readings. No gate is declared.

## A cue-retention term: the pre-read

The running standardization left the objective without a reason to keep the cue, so the next candidate was an auxiliary term that rewards holding the cue in the belief across the gap: a linear readout of the belief the actor never reads, trained over the ticks after the first cue frame up to the decision. Its forms were pre-read on CPU (40 to 60 behavior-cloning updates at the collapse-prone learning rate, then the availability probe on the snapshot) before any GPU, with the rule that only a form that raises the belief's cue separation right after the cue or at the decision is registered. None did: supervising the cue index stays at chance, because the cue's rendering differs per family and no feature carries a family-invariant linear direction for it (the pixel probe itself reads chance); regressing the panel content of the cue frame (the encoder's feature of the cue frame minus the blank frame's) fits the panel's presence, the same for every episode, while the cue content is about a thousandth of that difference, and standardizing that difference over a few rows or with running statistics either removes the signal or diverges as the encoder moves. The belief's cue separation stayed at 4e-4 to 8e-4 after the cue and 2e-5 to 4e-5 at the decision on every form, against the base's 7e-4 and 4e-5. No GPU session was used; the options remain in the code, default off. The next direction is a target that isolates the cue content without a label and without the constant panel component, the contrast between the two sides of a developer pair sampled in one batch, or a task-side change of the cue's visibility, each pre-read on CPU first.

## The pair-contrast retention: the pre-read

The last retention form isolates the cue content without a label and without the panel's constant component: both sides of a developer pair are sampled into one batch as adjacent rows, the target is the difference of the two sides' cue-frame encoder features, and the prediction is the difference of a linear readout of their beliefs over the window, the error relative to the target's size. Its CPU pre-read (60 updates at the collapse-prone learning rate, 4 pairs per batch, weight 1) failed the gate: the relative error stayed at 1 on the developer split (nothing explained), the belief's cue separation fell below the base (1.0e-4 after the cue, 8e-7 at the decision, against 7e-4 and 4e-5 without the term), the belief's spread fell from 0.3 to 0.08 and the behavior-cloning term worsened (0.036 against 0.008): the readout did not latch on within the smoke and the term's gradient reached the encoder and the backbone as noise. No GPU session was used; the options remain in the code, default off. With five retention forms across two units leaving the belief unmoved, the retention line stops here; the decisive test of the behavior-cloning line is an architectural cue register (the standardized cue-frame feature stored at the cue ticks and given to the actor at every later tick, so the decision needs no learned memory), pre-read by the first free command's teacher-forced cosine on a CPU smoke.

## The cue register: the pre-read

The retention line having stopped, the decisive test of the behavior-cloning line removes the need for memory altogether: `model.cue_register` projects the first observation's pooled visual feature of a window (of a streaming episode: captured at the first call and carried in the evaluator's caches) through a linear map and adds it to every later observation's visual feature before the fusion, so the cue is present at the decision by construction; `cue_register_standardize` standardizes that register per dimension over the batch (running estimates at inference) so its cue content is of order one. A task-specific architectural prior, stated as such: it tests whether the cue is decodable, not whether it is remembered. The CPU pre-read (lr 1e-3, batch 4, deterministic head, running-standardization base, seed 1211) read the probe and the first free command on 32 developer episodes under teacher forcing, and the command difference between the two sides of a developer pair on 64 episodes (the teacher's difference is 0.71).

| Pre-read | Belief cue after the cue (R5) | Belief cue at the decision (R6) | First free command cosine | Pair command difference | Fraction of episodes with cosine above 0.9 |
|---|---:|---:|---:|---:|---:|
| Base (no register), 100 updates | 1.4e-03 | 1.5e-04 | 0.68 | 2.6e-05 | 0.33 |
| Register, 100 updates | 1.3e-03 | 1.5e-03 | -0.67 | 5.1e-04 | 0.00 |
| Standardized register, 100 updates | 1.2e-02 | 1.2e-02 | -0.69 | 2.3e-03 | 0.00 |
| Standardized register, 300 updates | 2.3e-02 | 6.3e-02 | -0.69 | 9.2e-03 | 0.00 |
| Standardized register with the decision-tick weight 100, 300 updates | 1.9e-02 | 5.3e-02 | 0.74 | 6.8e-03 | 0.19 |

The mechanism reading passes by a wide margin: the standardized register puts the cue at the decision at six percent of the belief's size, four hundred times the base. The decision reading fails: the command still differs between the two sides of a pair by about one percent of the teacher's difference, and with the decision-tick weight the first command leans toward one of the two routes (cosine 0.87 on the episodes whose required target is the second, 0.50 on the first; the 19 percent of episodes above 0.9 come from that lean) rather than choosing by the cue. Behavior cloning at this exposure does not turn a present cue into a choice, so the unit was not registered and no GPU session was used; the options remain in the code, default off. The reading is that the cue's rendering is not decodable into a family-invariant decision by this developer model (the within-pair feature difference is of order 7e-2 relative size and its direction depends on the family: the pair-contrast probes read chance). The remaining lever is the task's cue, not the model: a registered task amendment renders the required target as a family-invariant code (a fixed symbol per target index, or the required target marked in the scene), the corpus is regenerated and frozen with the same tooling and rules, the pair-contrast probe on the new cue frames must read well above chance before any GPU, and the adapter selection reruns on the register base.

## The index-symbol cue: task amendment A3

The cue register having shown that the target-render cue reaches the decision without being turned into a choice, the task's cue code changes (the only untested side): the cue panel shows the required target's index as one fixed symbol (the upper half of the 64 x 64 map lit for index 0, the upward target; the lower half for index 1, the downward target) instead of the native render of the required pose, so the two sides of a pair differ by the same pixel pattern in every family. Everything else of the task freeze is unchanged (task id, recipe, envelope, treatments, prefix, endpoint, centers, roots, split rule, failure rules; the native target render still checks both targets' physical identity, and the code requires the upward target at index 0). The corpus was regenerated with the same tooling ([po_cue_index_symbol_corpus_20260930.json](../results/po_cue_index_symbol_corpus_20260930.json)): 198 families (42 of the 240 centers failed as before, none resampled), 792 episodes (600 train, 192 developer), the same physical families and developer split as the target-render corpus (the per-pair cue assignment is re-derived, since the family hash includes the cue assets), fresh-process replay exact, short of the registered 200-family threshold by the registered rule. The cue now names which of two known directions is required rather than the goal pose; the memory question is unchanged (the cue is gone by the decision; the conflict treatment still requires the last cue to win).

Two CPU gates were registered before any GPU. G1 (with one erratum: the registered reading labels the cue-tick features by the required target, which on the conflict treatment is the opposite of the first cue, so the pooled probe is at chance by construction there; the reading of record labels the cue-tick features by the first cue value, the decision-tick reading stands as registered, thresholds unchanged, both readings kept in the record): the cue availability probe on the developer split at random initialization (running standardization, with and without the standardized cue register; two seeds): the pair-contrast ridge probe on the encoder feature at the cue ticks must read at or above 0.90 (Wilson lower bound above 0.75) and the within-pair separation at or above 0.01 on every variant (the panel pixels themselves read 1.00). G2: the cue-register pre-read repeated on this corpus (300 behavior-cloning updates, lr 1e-3, batch 4, deterministic head, running standardization, the standardized register): a cue-conditioned choice reads as a median pair command difference at or above 0.20 with alignment at or above 0.50 (the teacher's difference is 0.71; the hedge below 0.05 fails).

| Random-init variant | Encoder cue separation (R2) | Encoder pair-contrast probe [Wilson 95] | Belief after the cue (R5) / probe | Belief at the decision (R6) / probe | G1 |
|---|---:|---:|---:|---:|---|
| running-init-s1211 | 4.4e-01 | 1.00 [0.98, 1.00] | 4.1e-01 / 1.00 | 1.4e-02 / 1.00 | pass |
| running-init-s100 | 5.6e-01 | 1.00 [0.98, 1.00] | 5.3e-01 / 1.00 | 2.5e-02 / 1.00 | pass |
| register-std-init-s1211 | 4.4e-01 | 1.00 [0.98, 1.00] | 3.9e-01 / 1.00 | 3.1e-01 / 0.99 | pass |
| register-std-init-s100 | 5.6e-01 | 1.00 [0.98, 1.00] | 5.8e-01 / 1.00 | 4.8e-01 / 1.00 | pass |

G2 after 300 updates: first free command cosine 0.91 (32 episodes, teacher forcing), pair command difference 0.255 with alignment 0.98 (64 episodes), 0.67 of episodes above 0.9, route ticks 1 / 4 cosine 1.00 / 1.00, developer behavior-cloning term 0.0058; on the trained snapshot the belief's cue separation at the decision reads 1.2e+00 with the decision-tick probe at 1.00. Reading: both gates pass: the cue is decodable by the encoder at initialization and the first free command chooses by it after 300 behavior-cloning updates; the adapter selection on this corpus is the registered next unit (GPU; a separate registration). No GPU was used.

## Behavior-cloning adapter selection on the index-symbol corpus

With the cue code amended (A3) and both CPU gates passed, the adapter selection of the first corpus is rerun on the amended corpus with one registered model configuration, the running standardization plus the standardized cue register, and the same six arms (deterministic / discretized policy head x learning rate 1e-4 / 3e-4 / 1e-3), seed, batch, the selection exposure of 1,000 updates, the plain behavior-cloning term and the cached uint8 loader, in one GPU session, plus one registered control arm without the register (deterministic head, lr 1e-3) ([po_bc_adapter_selection_sym_20261001.json](../results/po_bc_adapter_selection_sym_20261001.json)). The primary reading is the required-target first-choice rate under the full-history intervention on the 192 developer episodes (chance 0.50), then the failure rules on the selected checkpoint; the control, the probe on the trained snapshots and the first free command's teacher-forced cosine are read alongside. The reading is that the discretized head is selected but the corpus fails a registered rule (X) (`adapter_selected_not_admitted`).

| Arm | Register | Full-history first-choice rate | Retained / conflict | Wrong first choices / deadlines (of 192) | Developer BC term at 1,000 | First free command cosine | Belief cue at the decision (R6) |
|---|---|---:|---:|---:|---:|---:|---:|
| deterministic-lr0.0001 | on | 0.00 | 0.00 / 0.00 | 0 / 192 | 0.0061 | 0.80 | 1.1e+00 |
| deterministic-lr0.0003 | on | 0.26 | 0.15 / 0.36 | 0 / 143 | 0.0040 | 1.00 | 9.7e-01 |
| deterministic-lr0.001 | on | 0.56 | 0.57 / 0.54 | 0 / 85 | 0.0006 | 1.00 | 1.3e+00 |
| discretized-lr0.0001 | on | 0.35 | 0.43 / 0.28 | 0 / 124 | 0.1863 | 1.00 | 1.0e+00 |
| discretized-lr0.0003 | on | 0.62 | 0.64 / 0.60 | 0 / 73 | 0.0144 | 1.00 | 1.1e+00 |
| discretized-lr0.001 | on | 0.81 | 0.75 / 0.86 | 0 / 37 | 0.0071 | 1.00 | 9.2e-01 |
| deterministic-lr0.001-noreg | off | 0.23 | 0.24 / 0.23 | 0 / 147 | 0.0015 | 0.97 | 9.1e-01 |

On the selected checkpoint (discretized-lr0.001): full-history rate on the retained treatment 0.75 (viable); memory cleared at every observation 0.00 (no_shortcut); the required target visible at the decision 0.00 (endpoint_or_task_defect); history dropped at the decision 0.00. Control: the no-register arm reads 0.23 against 0.56 for the register arm of the same head and learning rate (difference 0.32): indeterminate.  The registered next step by the decision rule: the adapter is selected but the corpus fails a registered rule: the rule's failure is recorded; a shortcut reading (R) opens a task amendment unit (cue panel timing or route diversity) before any further training; a viability (V) or reveal (X) failure opens one registered exposure or endpoint change. No gate is declared.

## The reveal control's form: amendment A4

The reveal rule (X) asks whether the required target made visible at the decision restores the first choice (at or above 0.90). Its original form composed the required cue panel into every observation from the decision tick on, which never occurs in training; on the selected checkpoint of the index-symbol selection, whose belief is dominated by the panel, it read 0.00 with every episode at the deadline and no wrong first choice. The amended form (`visible_cue_at_decision`, registered before the outcome, [po_bc_reveal_form_20261001.json](../results/po_bc_reveal_form_20261001.json)) re-shows the required cue from the decision tick for one cue window (two observations, the training-time panel timing) and leaves the panel blank afterwards. No training: the same step-1,000 checkpoints.

| Checkpoint | Full history (selection) | Reveal, original form | Reveal, amended form | Wrong first choices / deadlines under the amended form |
|---|---:|---:|---:|---:|
| discretized-lr0.001 (selected) | 0.81 | 0.00 | 0.47 (0.50 retained / 0.45 conflict) | 27 / 74 |
| deterministic-lr0.001 | 0.56 | 0.00 | 0.00 (0.00 / 0.00) | 0 / 192 |

X under the amended form reads `endpoint_or_task_defect` (0.47 against 0.90); every non-success is on the mixed (27 wrong, 74 deadlines). The other adapter's best checkpoint (deterministic-lr0.001) reads 0.00 under the same form (0 wrong, 192 deadlines; 0.56 under the full history). The adapter selection's key stands (adapter_selected_not_admitted); the amended form confirms the X failure and locates it: mixed (27 wrong, 74 deadlines). The control band is amended alongside (C2: the register is needed when the register arm exceeds the no-register control by at least 0.10 and reads above chance): on the selection's rates (0.56 against 0.23) it reads `register_needed`; the selection's own reading by its letter (indeterminate) stays recorded. No gate is declared.

## The learned reveal control

The task freeze registered the reveal rule as one of the four learned controls; the adapter-selection units read it as an evaluator intervention, which the index-symbol selection showed cannot be read on a panel-sensitive policy (0.00 under the original form, 0.47 under the amended form). This unit reads the rule as registered. A third treatment, `reveal`, is added to the cue first-choice contract: cue windows [[0, 2], [18, 19]], the first cue at ticks 0-1 and its complement at the decision observation (the required target is the decision-tick cue; the panel is blank at every other tick; no hidden gap; the contract carries `reveal_at_decision`). The treatment was collected alone on the same generator, families and developer split with the index-symbol cue (198 families, 396 episodes, 300 train / 96 developer; [po_bc_reveal_control_20261001.json](../results/po_bc_reveal_control_20261001.json)), and one arm with the selected configuration (discretized head, lr 1e-3, running standardization, the standardized cue register, 1,000 updates, seed 1211) was trained on it in one GPU session and evaluated on the 96 reveal developer episodes.

| Reading | Value |
|---|---:|
| X3: required-target first-choice rate, full history (threshold 0.90) | 0.99 (0.99; wrong first choices 0, deadlines 1 of 96) |
| D3: history dropped at the decision (descriptive) | 0.00 (wrong 0, deadlines 96) |
| Developer behavior-cloning term at updates 250 / 500 / 750 / 1000 | 0.9118 / 0.0071 / 0.3367 / 0.0066 |
| Divergence rule | no divergence |

The reveal reading is `reveal_restores`. The execution still uses the history (0.00 against 0.99). The adapter selection's key is amended to adapter_selected_viable: equal-history viability (0.75), no reactive shortcut (0.00) and the learned reveal control satisfy the three developer rules on the index-symbol corpus; the line proceeds to the profiling unit with the discretized head at lr 1e-3 and the standardized cue register. No gate is declared.

## Profiling of the selected configuration

The real-host evidence that section 9 of the protocol requires, measured on the selected configuration (discretized head, lr 1e-3, running standardization, the standardized cue register, the index-symbol corpus) in one GPU session, with the evaluation, startup and collection timings and the unique-job ledger derived from the recorded units ([profiling_20261001.json](../results/profiling_20261001.json)). Host: NVIDIA RTX PRO 6000 Blackwell Server Edition x 1 (102.0 GB; driver 580.82.07), AMD EPYC 9B45 (48 logical cores), 185477148 kB RAM, kernel 6.6.122+, PyTorch 2.11.0+cu128 / CUDA 12.8 / cuDNN 91900; single-process eager execution.

| Run (updates measured after warmup) | Step s: median / p90 / max | Data wait | Transfer | Forward-backward-optimizer | CUDA peak allocated / reserved |
|---|---:|---:|---:|---:|---:|
| bc300 | 0.145 / 0.290 / 0.426 | 0.066 | 0.019 | 0.059 | 6.4 GB / 10.9 GB |
| resume | 0.361 / 0.406 / 0.763 | 0.282 | 0.019 | 0.060 | 6.4 GB / 8.9 GB |
| latent150 | 0.172 / 0.400 / 0.447 | 0.070 | 0.019 | 0.082 | 6.4 GB / 9.1 GB |
| fp32 | 0.403 / 0.445 / 0.450 | 0.296 | 0.020 | 0.086 | 10.0 GB / 13.2 GB |
| bf16 | 0.373 / 0.421 / 0.424 | 0.294 | 0.019 | 0.060 | 6.4 GB / 8.9 GB |

Checkpoints: 7 encoded and uploaded to the private Hub with immutable receipts during the 300-update run; 3.32 s per checkpoint including its developer evaluation; a snapshot is 55.0 MB. Recovery: a fresh process resumed from the step-250 checkpoint and reproduced the uninterrupted run's rows 251-300 and final weights exactly (max abs diff 0.0; identical safetensors hash): `recovery_exact`. Precision: bf16 autocast against the fp32 reference over 20 updates from the same initialization and batches reads `precision_deviates` by the declared tolerance (median per-step loss relative difference 0.157, max 0.281, final weights relative difference 1.89); the step-1 losses agree to 0.2 percent while the bf16 gradient norm is 769 against 1.9. A post-hoc CPU diagnostic locates it: the vision encoder's gradient under bf16 is 502 against 1.7 only when the running vision standardization and the register standardization are both on (register not standardized: 7.0 against 9.0; vision standardization off: 2.3 against 2.3); the 1.0 clip bounds every update, so the bf16 runs of the line trained, but their update direction differs from the fp32 reference. Every gradient and loss was finite. The freeze unit decides between an fp32 matrix (about 8 percent slower per step, 10.0 GB against 6.4 GB peak) and an fp32 standardization path under autocast (a registered code change with the gradient-norm agreement as its pre-read).

| Matrix scenario (4 arms x 3 seeds) | GPU s per run | GPU h, 12 runs | with startup and collection | local CPU evaluation h |
|---|---:|---:|---:|---:|
| N_pre=0,N_adapt=1000 | 162 | 0.54 | 0.72 | 12.0 |
| N_pre=1000,N_adapt=1000 | 351 | 1.17 | 1.34 | 12.0 |
| N_pre=4000,N_adapt=4000 | 1303 | 4.34 | 4.52 | 12.0 |
| N_pre=0,N_adapt=4000 | 598 | 1.99 | 2.17 | 12.0 |

Ledger: 52 GPU sessions since 2026-09-10, 12.79 session hours in all, 5.66 on the learning line since 2026-09-28; failed or retried sessions are listed in the record. The compute-unit rate per session hour and the shared-budget reservation remain inputs from the provider's accounting. The decision key is `profiling_complete_with_deviations` (precision).

## The four-arm matrix (developer result, three seeds)

The frozen matrix ([matrix_20261001.json](../results/matrix_20261001.json); freeze version 2): A00 attention / scratch, A10 attention / predictive pretraining then matched behavior cloning, A01 hybrid (delta + attention) / scratch, A11 hybrid / pretrained, each run two stages (4,000 updates then 1,000, the optimizer reset at the boundary; latent_sigreg pretraining for the P=1 arms, behavior cloning throughout for the P=0 arms), fp32, the register adapter with the learned-query pool in fp32, seeds 1211 / 1212 / 1213, one session per seed, and the reactive control (the register off, no temporal mixing) per seed. S is the required-target first-choice rate under the full history on the 192 developer episodes, macro over the two treatments.

| Arm | seed 1211 | seed 1212 | seed 1213 | mean | seed spread (sd) |
|---|---:|---:|---:|---:|---:|
| A00 attention, scratch | 0.94 | 0.31 | 0.70 | 0.65 | 0.259 |
| A10 attention, pretrained | 0.00 | 0.07 | 0.52 | 0.20 | 0.228 |
| A01 hybrid, scratch | 0.89 | 0.00 | 0.00 | 0.30 | 0.420 |
| A11 hybrid, pretrained | 0.18 | 0.00 | 0.00 | 0.06 | 0.086 |
| reactive control | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 |

| Contrast (difference of rates) | seed 1211 | seed 1212 | seed 1213 | on the means |
|---|---:|---:|---:|---:|
| predictive S10 minus S00 | -0.94 | -0.24 | -0.18 | -0.45 |
| predictive S11 minus S01 | -0.71 | 0.00 | 0.00 | -0.24 |
| memory S01 minus S00 | -0.05 | -0.31 | -0.70 | -0.35 |
| memory S11 minus S10 | 0.18 | -0.07 | -0.52 | -0.14 |
| interaction I | 0.23 | 0.24 | 0.18 | 0.22 |

Rules on each arm's best seed: A00: V 0.96 (viable), R 0.00 (no_shortcut), D 0.00; A10: V 0.57 (not_viable), R 0.00 (no_shortcut), D 0.00; A01: V 0.86 (viable), R 0.00 (no_shortcut), D 0.00; A11: V 0.17 (not_viable), R 0.00 (no_shortcut), D 0.00. Reactive control: seed 1211: 0.00 (no_shortcut), seed 1212: 0.00 (no_shortcut), seed 1213: 0.00 (no_shortcut). First free command (teacher forcing, cosine): see the record. Decision: `matrix_admitted`. The final-access record freezes the effect threshold at 51.88 percentage points (max(5, 2 x the seed spread of the best-reading arm A00)) and the evaluation count before the 48 final-reserved centers are generated. No gate beyond the developer matrix is declared.

## Snapshot stability of the matrix runs (developer result, CPU)

Evaluating the stage-1 end (step 4,000) and the stage-2 snapshots 250 / 500 / 750 of A00 and A01 for the three seeds on the selection pass ([snapshot_stability_20261002.json](../results/snapshot_stability_20261002.json); the step-1,000 column is the matrix reading):

| Run | stage 1 end | 250 | 500 | 750 | 1,000 | range |
|---|---:|---:|---:|---:|---:|---:|
| A00 seed 1211 | 0.00 | 0.00 | 0.00 | 0.00 | 0.94 | 0.94 |
| A00 seed 1212 | 0.00 | 0.00 | 0.00 | 0.00 | 0.31 | 0.31 |
| A00 seed 1213 | 0.00 | 0.00 | 0.00 | 0.00 | 0.70 | 0.70 |
| A01 seed 1211 | 0.00 | 0.00 | 0.00 | 0.00 | 0.89 | 0.89 |
| A01 seed 1212 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| A01 seed 1213 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Median within-run range: A00 0.70 (between-seed sd at step 1,000: 0.26), A01 0.00 (sd 0.42). Snapshots with the retained rate at or above 0.75: A00 1 of 15, A01 1 of 15. The single-batch dev loss at the snapshot predicts S (Spearman -0.59 over 30 points); the 100-step median training loss predicts it (-0.50). Wrong first choices: at most 0 on any snapshot (every failure is a deadline). Decision: `mixed`; the registered consequence is both proposals; a separate decision follows. No gate is declared and the matrix record is unchanged.

Addendum (registered after the readings, exploratory): the stage-1 step-1,000 snapshots (the lowest dev loss of several runs, before the stage-1 overfit, at a high learning rate) read seed 1211 A00 0.26, seed 1211 A01 0.14, seed 1212 A00 0.00, seed 1212 A01 0.17, seed 1213 A00 0.01, seed 1213 A01 0.00. Over the six stage-2 end points alone the dev loss at the snapshot orders S with Spearman -1.00: the between-seed swing of the matrix is the depth of the final annealed dev-loss dip, not a snapshot lottery along the run.

## Warm-restart pilot on the weak matrix runs (developer result)

One more cosine cycle of 1,000 behavior-cloning updates with the optimizer reset (lr 1e-3 to 1e-4) from the stage-2 end weights of three weak runs, and one control continued at the constant floor learning rate 1e-4 for 1,000 updates ([warm_restart_20261002.json](../results/warm_restart_20261002.json); fp32; the host's torch build was 2.11.0+cu130 against 2.11.0+cu128 in the matrix sessions, disclosed in the record):

| Run | dev loss, parent end | dev loss, cycle end | S parent | S cycle end | wrong first choices / deadlines |
|---|---:|---:|---:|---:|---:|
| R1 A01 seed 1212, restart | 1.402 | 0.031 | 0.00 | 0.95 | 0 / 10 |
| R2 A01 seed 1213, restart | 2.090 | 1.560 | 0.00 | 0.00 | 0 / 192 |
| R3 A00 seed 1212, restart | 0.156 | 0.276 | 0.31 | 0.14 | 11 / 155 |
| C1 A00 seed 1212, floor control | 0.156 | 2.132 | 0.31 | 0.00 | 0 / 192 |

The T123 bands: 1 point(s) at or below a dev loss of 0.06 (all at or above S 0.70), 2 point(s) at or above 0.5 (all at S 0.00). Decision: `partial` (restart runs meeting both thresholds: R1); the registered consequence is no single consequence; a separate decision follows. Session 0.944 hours (8.4 compute units). No gate is declared and the matrix record is unchanged.

## A dense developer loss as the checkpoint selector (developer result, CPU)

For the four restart-pilot runs (cycle-2 steps 250 / 500 / 750 / 1,000) and the three parent matrix ends, the developer BC loss over every developer item (the trainer's own aggregation, batch 8, cpu) against the closed-loop first-choice rate ([dense_dev_loss_selection_20261002.json](../results/dense_dev_loss_selection_20261002.json); the offline script reproduces the trainer's logged 8-batch value exactly):

| Run | S at 250 / 500 / 750 / 1,000 | dense loss at 250 / 500 / 750 / 1,000 | dense selector picks | single-batch selector picks |
|---|---|---|---|---|
| R1 | 0.00 / 0.00 / 0.00 / 0.95 | 1.943 / 1.621 / 1.018 / 0.041 | 1000 (0.95, hit) | 1000 (0.95, hit) |
| R2 | 0.00 / 0.00 / 0.01 / 0.00 | 1.313 / 2.241 / 0.467 / 1.571 | 750 (0.01, hit) | 750 (0.01, hit) |
| R3 | 0.00 / 0.00 / 0.00 / 0.14 | 1.448 / 1.222 / 1.603 / 0.332 | 1000 (0.14, hit) | 1000 (0.14, hit) |
| C1 | 0.00 / 0.00 / 0.00 / 0.00 | 0.702 / 1.106 / 1.123 / 2.124 | 250 (0.00, hit) | 250 (0.00, hit) |

Rank relations over 19 points: S against the dense loss -0.71, against the single-batch loss -0.71; dense against single-batch 1.00. Bands on the dense loss: 1 point(s) at or below 0.06 (all at S >= 0.70), 15 at or above 0.5 (all at S = 0). Decision: `dense_selection_works` (dense selector 4 of 4, single-batch 4 of 4); the registered consequence is freeze version 3 = restart cycles as a sampler plus the dense dev-loss checkpoint rule, then the matrix rerun. No gate is declared and the earlier records are unchanged.

## The restart cycle at a lower peak learning rate (developer result)

The T124 warm-restart cycle at a peak learning rate of 3e-4 instead of 1e-3 (cosine, 1,000 updates, fp32) from the same three parent snapshots ([stage2_learning_rate_20261002.json](../results/stage2_learning_rate_20261002.json)). The host session vanished before its ledger could be collected, so the dev losses below are offline reconstructions of the trainer's 8-batch value from the hub checkpoints (the reconstruction script reproduces the logged value exactly; the start weights were verified from the step-0 checkpoints):

| Run | dev loss at 250 / 500 / 750 / 1,000 (3e-4) | dev loss at 1,000 (1e-3 cycle) | S at the end (3e-4) | S (1e-3 cycle) | S parent |
|---|---|---:|---:|---:|---:|
| L1 A01 seed 1212 | 1.797 / 1.270 / 0.129 / 0.034 | 0.031 | 0.96 | 0.95 | 0.00 |
| L2 A01 seed 1213 | 1.841 / 2.906 / 1.274 / 0.443 | 1.560 | 0.02 | 0.00 | 0.00 |
| L3 A00 seed 1212 | 2.019 / 1.481 / 0.905 / 0.133 | 0.276 | 0.68 | 0.14 | 0.31 |

Low-loss visits (points at or below 0.10) and the within-cycle range: L1 1 of 4, range 1.76 (1e-3 cycle: 1 of 4, 1.93); L2 0 of 4, range 2.46 (1e-3 cycle: 0 of 4, 1.78); L3 0 of 4, range 1.89 (1e-3 cycle: 0 of 4, 1.33). The T123 bands hold on the new points. Decision: `partial` (runs meeting both thresholds: L1); the registered consequence is a separate decision between the two. Session 0.36 hours to the last heartbeat (3.2 compute units; the billing end is unknown). No gate is declared and the earlier records are unchanged.

## A second 3e-4 cycle on the unresolved runs (developer result)

The registered 3e-4 cycle applied once more from the cycle-2 end weights of the two runs that had not arrived ([stage2_second_cycle_20261003.json](../results/stage2_second_cycle_20261003.json); collection and release in the same chain this time):

| Run | dev loss, cycle-2 end | dev loss at 250 / 500 / 750 / 1,000 (cycle 3) | descent continues (argmin) | S cycle-2 end | S cycle-3 end | S parent |
|---|---:|---|---|---:|---:|---:|
| M2 A01 seed 1213 (from L2) | 0.443 | 2.469 / 2.321 / 2.617 / 1.104 | no (end) | 0.02 | 0.00 | 0.00 |
| M3 A00 seed 1212 (from L3) | 0.133 | 1.603 / 1.051 / 0.929 / 0.041 | yes (end) | 0.68 | 0.95 | 0.31 |

The T123 bands hold on the new points. Decision: `second_cycle_stalls`; the registered consequence is the data side (more training episodes) is next. Session 0.249 hours (2.22 compute units). No gate is declared and the earlier records are unchanged.

## The four-arm matrix under freeze version 3 (developer result, three seeds)

The matrix rerun under version 3 ([matrix_v3_20261003.json](../results/matrix_v3_20261003.json)): stage 2 as three cycles (A at lr 1e-3, B and C at 3e-4) and every run read on the cycle end with the lowest logged developer BC loss (the selected cycle in parentheses; cycle A = 2, B = 3, C = 4). Developer evaluations ran on Colab CPU runtimes.

| Arm | seed 1211 | seed 1212 | seed 1213 | mean | seed spread (sd) | selected ends in the arrival band (dev loss at or below 0.06) |
|---|---:|---:|---:|---:|---:|---:|
| A00 attention, scratch | 0.94 (4) | 0.71 (2) | 1.00 (4) | 0.88 | 0.123 | 3 |
| A10 attention, pretrained | 0.88 (2) | 0.00 (4) | 0.55 (3) | 0.48 | 0.361 | 2 |
| A01 hybrid, scratch | 0.47 (3) | 0.84 (4) | 0.93 (3) | 0.75 | 0.199 | 2 |
| A11 hybrid, pretrained | 0.83 (2) | 0.00 (4) | 0.26 (3) | 0.36 | 0.346 | 2 |
| reactive control | 0.00 (3) | 0.00 (4) | 0.00 (3) | 0.00 | 0.000 | 0 |

| Contrast (difference of rates) | seed 1211 | seed 1212 | seed 1213 | on the means |
|---|---:|---:|---:|---:|
| predictive S10 minus S00 | -0.06 | -0.71 | -0.45 | -0.41 |
| predictive S11 minus S01 | 0.36 | -0.84 | -0.67 | -0.39 |
| memory S01 minus S00 | -0.47 | 0.13 | -0.07 | -0.14 |
| memory S11 minus S10 | -0.05 | 0.00 | -0.30 | -0.11 |
| interaction I | 0.42 | -0.13 | -0.22 | 0.02 |

Against version 2 (means A00 0.65, A10 0.20, A01 0.30, A11 0.06; seed spread of A00 0.259). Rules on each arm's best seed: A00: V 1.00 (viable), R 0.00 (no_shortcut); A10: V 0.90 (viable), R 0.00 (no_shortcut); A01: V 0.93 (viable), R 0.00 (no_shortcut); A11: V 0.81 (viable), R 0.00 (no_shortcut). Reactive control: seed 1211: 0.00 (no_shortcut), seed 1212: 0.00 (no_shortcut), seed 1213: 0.00 (no_shortcut). Decision: `matrix_admitted`. The final-access record freezes the effect threshold at 24.60 percentage points (max(5, 2 x the seed spread of the best-reading arm A00)) and the evaluation count before the 48 final-reserved centers are generated. 9.42 session hours (83.8 compute units) for training; the evaluation sessions used CPU runtimes without compute units.

## Final access (the final-reserved centers, one evaluation per checkpoint)

The 48 final-reserved centers (root 360928) were constructed, validated (A, then B in a fresh process) and collected with the registered generator on three Colab CPU runtimes independently (36 families passed; the three family-manifest hashes agree; 144 episodes), and every selected checkpoint of the version-3 matrix was evaluated once on that corpus by three further CPU sessions (the collector's contract comparison, the evaluator's foreign-corpus request and the content binding of hub snapshots after the history squash were registered as amendments before any final reading; the evaluation sessions were released by their idle guards after a host standby, after every full report had reached the private hub, so the readings are taken from those reports, bound by content to the registered corpus and checkpoints) ([final_access_20261004.json](../results/final_access_20261004.json)). The threshold frozen before final access is 24.6 percentage points.

| Arm | seed 1211 | seed 1212 | seed 1213 | final mean | seed spread (sd) | developer mean |
|---|---:|---:|---:|---:|---:|---:|
| A00 attention, scratch | 0.96 | 0.81 | 1.00 | 0.92 | 0.084 | 0.88 |
| A10 attention, pretrained | 0.94 | 0.00 | 0.60 | 0.51 | 0.388 | 0.48 |
| A01 hybrid, scratch | 0.42 | 0.76 | 0.90 | 0.69 | 0.202 | 0.75 |
| A11 hybrid, pretrained | 0.76 | 0.00 | 0.28 | 0.34 | 0.313 | 0.36 |
| reactive control | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 |

| Contrast | seed 1211 | seed 1212 | seed 1213 | on the means | beyond threshold | sign on two seeds | developer on the means |
|---|---:|---:|---:|---:|---|---|---:|
| predictive S10 minus S00 | -0.02 | -0.81 | -0.40 | -0.41 (-41.0 pp) | yes | yes | -0.41 |
| predictive S11 minus S01 | 0.34 | -0.76 | -0.62 | -0.35 (-34.7 pp) | yes | yes | -0.39 |
| memory S01 minus S00 | -0.54 | -0.04 | -0.10 | -0.23 (-22.9 pp) | no | yes | -0.14 |
| memory S11 minus S10 | -0.18 | 0.00 | -0.32 | -0.17 (-16.7 pp) | no | yes | -0.11 |
| interaction I | 0.36 | 0.04 | -0.22 | 0.06 (6.2 pp) | no | yes | 0.02 |

Reactive controls on the final set: seed 1211: 0.00 (no_shortcut), seed 1212: 0.00 (no_shortcut), seed 1213: 0.00 (no_shortcut). Decision: `main_effects_only`. The final set carries the train split label by the manifest builder's constraint; nothing trained on it and it was scored once.

## Dense teacher routes: task amendment A4

P004 U3 ([record](../results/p004_u3_teacher_terminal_20261020.json)) read the scripted teacher's required-target-1 route as a sparse burst-and-idle command stream (55 percent of its free actions below 0.05; a 77-action parking leg mostly idle): the generator follows each waypoint for a fixed dwell of 24 ticks with a proportional controller that goes idle once the agent arrives, and the pretrained policies that reproduce that stream lose the placed block on the weak seeds during a parking leg that never finishes. A4 changes the generator only: the route advances to its next waypoint as soon as the agent is within 5 native units of the current one and the block is at rest (hidden physics, read at construction only; the last waypoint keeps its full dwell so the discovered target pose is settled); the dwell becomes a cap. The waypoints, the controller, the action limit, the envelope, the centers, the roots, the split rule, the failure rules and the index-symbol cue are unchanged ([registration](../results/p004_u4_dense_corpus_20261020.json)). The target poses are re-discovered by executing the dense routes, so the physical families differ from the A3 corpus and the developer split (a hash rank over family content) differs with them (11 of 48 developer families in common): policies trained on either corpus are read on their own developer set.

The pipeline of the A3 corpus reran under the dense recipe: 203 of 240 centers constructed, 190 validated (A3: 198; the failures are the same reset-settling families plus a few whose settled target changed), validation B a fresh-process exact replay, 760 episodes (568 train, 192 dev) in `work/data/po_cue_index_symbol_dense_20261020_v1`, every closeout check passed. The teacher's required-target-1 train routes now take a median 80 free actions (A3: 155) with an idle share of 0.14 (A3: 0.555); the block first moves at free action 33 (A3: 74) at a pre-engagement command norm of 0.50 (A3: 0.018), and the parking leg takes 43 actions at a median norm of 0.39 in the last 20 units (A3: 77 at 0.007); the remaining idle is the wait, at contact, for the block to stop after a push. Required target 0: 35 actions (A3: 55).

The cue gate of A3 was repeated on the new developer split (random-init developer models, first-cue label):

| Random-init variant | Encoder cue separation (R2) | Encoder pair-contrast probe [Wilson 95] | Gate |
|---|---:|---:|---|
| running-init-s1211 | 4.7e-01 | 1.00 [0.98, 1.00] | pass |
| running-init-s100 | 5.4e-01 | 1.00 [0.98, 1.00] | pass |
| register-std-init-s1211 | 4.7e-01 | 1.00 [0.98, 1.00] | pass |
| register-std-init-s100 | 5.4e-01 | 1.00 [0.98, 1.00] | pass |

The registered policy-side reading (a scratch behavior-cloning pilot on both corpora, 4,000 updates, seeds 1214 to 1216, each policy on its own developer set, keyed on required-target-1 conflict route completion by the P002 rule) is a GPU decision that follows these gates; nothing here trains a policy.

## Execution noise on the teacher with clean labels: task amendment A5

P005 U2 and U3 ([U2](../results/p005_u2_mode_connectivity_20261022.json), [U3](../results/p005_u3_closed_loop_selection_20261022.json)) read the run-level variance of scratch cloning as the closed-loop reading's sensitivity to weight displacements the developer loss does not resolve: compounding error under small policy perturbations. A5 changes the generator only, in the DART form: during route discovery the teacher executes its waypoint command plus Gaussian noise (standard deviation 0.05 command units per tick, clipped to the action limit 0.5) while the clean waypoint command from the perturbed state is the recorded label; the executed route is replayed exactly in validation and collection, the targets are the end poses of the executed routes, and the corpus episodes carry the clean labels as actions. The noise level came from a construction-only pre-read at 0.02 / 0.05 / 0.1 (targets move 2 / 4 / 8 units on average; the idle share of the labels falls from 0.50 to 0.50 / 0.17 / 0.06). Everything else is the A3 corpus: the 240 centers, the roots, the sparse fixed-dwell routes, the index-symbol cue, the 48 developer components.

The pipeline ran on a Colab CPU runtime ([record](../results/p005_u4_noisy_teacher_20261022.json)): 203 of 240 centers constructed, 196 validated and bound (148 train, 48 dev), validation B a fresh-process exact replay, 784 episodes in `po_cue_index_symbol_noise005_20261022_v1` (on the store under `data/`), every episode's recorded actions differing from its executed route (0.060 command units per tick on average). The cue gate of A3 passed on the new developer split (encoder pair-contrast probe 1.00 [0.98, 1.00] on all four random-init variants). The label distribution changed in a way the policy head did not anticipate: the A3 labels are bimodal (76 percent of components below 0.02, 14 percent saturated at 0.5), the A5 labels put 29 percent of components in [0.02, 0.05), straddling the central bin of the 21-bin discretized head (bin width 0.095).

The registered pilot (five scratch runs at the recipe of record, 1,000 updates, the five U3 candidates per seed read closed-loop on the corpus's own developer split against the A3 runs' candidates) read a floor: every candidate of every seed completed no required-target-1 route (A3 arm: 0.71 / 0.96 / 0.29 / 0.83 / 0.88 on the held-out half), with the teacher-forced developer cross-entropy 30 to 70 times A3's at a comparable mean-squared error and the policies derailing after a correct first command (two seeds never touch the block, two wander, one approaches). The amendment is not admitted as a recipe; the record reads it as untested rather than refuted, with the head's resolution as the confound.

The amendment was read once more at 0.02 ([record](../results/p005_u5_noisy_teacher_002_20261023.json)): `po_cue_index_symbol_noise002_20261022_v1` (196 families, the recorded actions differing from the executed route by 0.024 command units per tick, the cue gate passed) keeps the corrections inside the head's central bin. The same pilot read the form as learnable (one seed completes 0.90 of conflict routes, the level of A3's best) but unsettled (four of five runs never reach a loss trough at the recipe of record and complete no route; the developer cross-entropy floor stays 10 to 300 times A3's because the perturbed states lie below the render's resolution). Neither level is a recipe candidate; the A5 branch is closed with both corpora kept on the store.
