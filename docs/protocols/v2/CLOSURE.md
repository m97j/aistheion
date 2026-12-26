# Closure record: protocol P002 (`aistheion-p002`)

Closed 2026-10-10. Protocol document: [experimental_protocol.md](experimental_protocol.md) (draft-2026-10-09.1); confirmatory design [confirmatory_design.md](confirmatory_design.md); freeze [aistheion-p002_freeze_20261009.yaml](freeze/aistheion-p002_freeze_20261009.yaml) (identity `e16529a3...`, [record](../../results/p002_freeze_20261009.json)); results [p002_confirmatory_matrix_20261010.json](../../results/p002_confirmatory_matrix_20261010.json) and [p002_final_access_20261010.json](../../results/p002_final_access_20261010.json); the exploratory units and their records on the [units page](../../training/p002_units.md).

## Objective

P002 asked why predictive pretraining under the latent-prediction objective hurt the cue-conditioned first choice in P001 (Q1), and under which objective and task structure predictive pretraining stops hurting or helps a memory-dependent policy, with memory separated from attention history by design (Q2). The exploratory phase (U1 to U4b) produced a claim; the confirmatory stage tested it on a sealed final set with five fresh seeds.

## Frozen claim and readings

Claim: on the index-symbol cue first-choice family under the memory-separating contract (cue register on, attention window 6), with four times the P001 training episodes and 16,000 stage-1 updates, predictive pretraining with the cue-preserving next-frame objective (P16) does not improve the hybrid policy's cue-conditioned first choice or its route completion relative to scratch behavior cloning at matched exposure, and its encoder cue retention is seed-dependent. Primary endpoint: choice-given-contact under the conflict treatment, paired difference C1 - C0 over seeds where both arms arrive (at least 10 contacts), threshold 15 points with two-thirds sign agreement, `underpowered` below three such seeds. Secondary: route completion and the macro first-choice rate S. Non-arriving seeds recorded, never rerun.

## Planned versus actual procedure

Planned (section 3 of the protocol): U1 diagnostic, U2 objective forms, U3 memory-separating task, U4 scale, then a frozen confirmatory matrix. Actual: U1 (loss sits in the encoder, seed-bimodal), U2 (P16 preserves the cue and rescues collapsed seeds at the P001 size), U3 and U3b (memory separated by a model contract: window 6 plus the register; the recurrent carry of the last cue exists and is created by P16 at 1x data), U4 (4x data at a fixed update count: the scratch hybrid acquires the carry, P16 collapses), U4b (exposure scaled with the data: P16's retention is seed-bimodal, the scratch hybrid is the strongest condition), then the design page, the freeze (option A, five new seeds), the matrix and the final access. Model scale and a second task structure were not explored.

## Deviations

All recorded in the unit records before the affected outcomes. The confirmatory matrix needed replacement sessions for two seeds whose runtimes vanished mid-run and ran in two batches because the account's concurrent-session cap was shared with another project; the training ledgers of the 16,000-update stage exceeded the metadata collector's per-file budget and were collected in a separate checked tar; the first training round of U4 was loader-bound and amended before any reading. No predeclared reading was changed after an outcome. The final set carries the train split label by the frozen manifest builder's requirement; no model trained on it.

## Artifacts

- Training corpus: the merged corpus (the P001 corpus plus 470 train-only families; 2,480 training episodes, the P001 developer set of 192 unchanged); final corpus: 35 of 48 reserved families passed, 140 episodes, built identically by three independent CPU runtimes (family manifest `49cd7a30...`, episode manifest `dff0a806...`).
- Checkpoints: 10 selected (C0 and C1 for seeds 1214 to 1218), bound by snapshot-manifest and config hashes, with the stage-1 snapshots every 4,000 updates of the P16 arm; the exploratory units' selected checkpoints retained in the private store.
- Reports: 10 final evaluation reports and every developer report; training ledgers of every GPU line; the encoder cue trajectories.
- Code: the repository at the closure commit; the frozen source bundles per session; the public merge script and the concurrent-writer retry of the checkpoint writer added during P002.

## Results

Final set, five seeds. Primary key `pretraining_effect_on_choice`: **within** (paired conflict choice-given-contact deltas 0.00 / -0.17 / 0.00 over the three seeds where both arms arrive; mean -5.7 points against the 15-point threshold). Arrival: scratch 5 of 5 seeds, P16 3 of 5 (the two seeds whose encoder never acquired the cue in pretraining never arrive). Route completion under conflict, means: scratch 0.78, P16 0.24; macro first-choice rate S, means: scratch 0.73, P16 0.20, with P16 below scratch on every seed. Cue retention at the pretraining end: 3 of 5 seeds. Developer readings agree in sign on every seed.

## Interpretation and failure analysis

Where the P16-pretrained policy arrives, it chooses the last cue as well as the scratch policy (choice-given-contact 1.00 on both arms on the two cue-preserving seeds; both near chance on the seed where the cue was lost): pretraining neither helps nor hurts the memory mechanism itself. What pretraining costs is arrival and route competence: fewer seeds arrive, and the arriving ones complete a third of the routes the scratch policy completes. The recurrent carry of the last cue across a gap the attention cannot span is therefore reached by behavior cloning alone given data and exposure, and no predictive objective tried across P001 and P002 (latent prediction; cue-region-weighted reconstruction or next-frame prediction; 1x or 4x data; 4,000 or 16,000 updates) improves on it. The seed-bimodal cue retention of the pretrained encoder (U1, U4b, and 3 of 5 here) remains unexplained mechanistically; it is the first question for a scale or architecture study.

## Decision

**Protocol passed with its claim confirmed on the primary endpoint as `within` and the secondary deficits reported; not a release milestone.** P002 settles, for one task structure and one data and exposure point, that predictive pretraining does not help a memory-dependent cue-conditioned policy relative to scratch cloning at matched exposure and that the memory mechanism emerges from cloning given data. It produced no artifact outside users would run. Paper intent (protocol section 6) is not met by P002 alone: a second task structure is required.

## Next protocol

`P003` candidates, in the order the evidence suggests: (1) a second task structure with the same memory-separating contract, so that the claim can be tested across structures; (2) the seed-bimodal cue retention of the pretrained encoder under model scale and vision-pooling alternatives (the pooled feature has been the locus of cue loss since T110); (3) the teacher data's quality for route competence (the hedged first command of the scripted teacher) now that the choice itself is learned. Each starts as a registered exploratory unit; a confirmatory stage follows only when a claim is on the table.

Correction (2026-12-27): the results above (left as written) say that the two seeds whose encoder never acquired the cue in pretraining never arrive. In the final-access record the P16 seeds that do not arrive are 1214 and 1216 (`arrival_paired`); the encoder cue separation at 16,000 updates is 0.12 on seed 1214 and 1.98 on seed 1216, and seed 1217, at 0.08, arrives (`E_at_16000_developer`; the retention rule is a separation of at least 0.35) ([p002_final_access_20261010.json](../../results/p002_final_access_20261010.json)). The primary key, the arrival counts, the route and choice readings and the cue-retention count (3 of 5) are unchanged.
