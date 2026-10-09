# P002 confirmatory stage: design for the freeze

Draft 2026-10-09.1. Status: **design only, nothing frozen, no GPU spent.** This page turns the exploratory units of P002 ([experimental protocol](experimental_protocol.md), [units](../../training/p002_units.md)) into a confirmatory stage that can be frozen as P001 was ([lifecycle](../LIFECYCLE.md)). It states the claim, the arms, the seeds, the endpoints and their thresholds, the sealed final set, the non-arrival rule and the budget options. The freeze artifact is written only after the budget decision; every number here is derived from recorded developer readings and cites them.

## 1. The claim to confirm

P001 found that predictive pretraining under the latent-prediction objective lowers the cue-conditioned first-choice rate ([closure](../v1/CLOSURE.md)). P002's exploratory units asked whether that was a property of the objective and of the regime. They found: the loss sits in the encoder (U1); a cue-region-weighted next-frame term (P16) keeps the cue and rescues collapsed seeds at the P001 size (U2); a window and register contract separates memory by construction (U3, U3b); with four times the training episodes the scratch hybrid acquires the recurrent carry of the last cue while P16 collapses at a fixed update count (U4); and with the pretraining exposure scaled to the data, P16's cue retention is seed-bimodal and the pretrained hybrid completes fewer routes than the scratch control wherever both arrive (U4b).

**Claim (to be confirmed or refuted on a sealed final set):** on the index-symbol cue first-choice family under the memory-separating contract (cue register on, attention window 6), with four times the P001 training episodes and 16,000 stage-1 updates, predictive pretraining with the cue-preserving next-frame objective (P16) does not improve the hybrid policy's cue-conditioned first choice or its route completion relative to scratch behavior cloning at matched exposure, and its encoder cue retention is seed-dependent.

Positive, null and negative readings are all legitimate outcomes; the stage is admitted whatever the result.

## 2. Arms

| Arm | Stage 1 (16,000 updates) | Stages 2 to 4 | Inherited from |
|---|---|---|---|
| C0 scratch hybrid | behavior cloning | three cycles of 1,000 (1e-3, 3e-4, 3e-4), developer-loss checkpoint rule | U4b RB01 |
| C1 P16 hybrid | latent prediction + SIGReg + cue-region-weighted next-frame term (P16) | the same | U4b RB11 |
| R reactive control (optional) | behavior cloning with the register off and no temporal mixing | the same | P001 reactive control, on this corpus and exposure |

Model, loader and recipe are those of U4b: hybrid backbone, discretized head, cue register on, attention window 6, running vision standardization, fp32 pool path, fp32, batch 8, context 224, prefix 18, 64 GB uint8 loader cache; stage-1 snapshots every 4,000 updates for the encoder probe. The attention arms of U4 are not repeated: they learn neither treatment under the window and served as construction controls only ([U4 record](../../results/p002_u4_data_scale_20261007.json)).

## 3. Corpus, splits and the sealed final set

- Training: the merged corpus `po_cue_index_symbol_x4_20261007_v1` (the P001 corpus plus 470 train-only families; 2,480 training episodes; [U4 record](../../results/p002_u4_data_scale_20261007.json)). Checkpoint selection: the P001 developer set (192 episodes) with the evaluator's foreign-corpus option, as in U4 and U4b.
- Final set: a new pool of 48 reserved centers drawn on 2026-10-09 from a new private root (the P001 final root plus 100,000; family, cue and split roots offset the same way), distinct from every earlier pool, physically ungenerated until the final access opens; constructed, validated and collected on CPU runtimes by the P001 final-access procedure (three independent builds must agree; a failing center is excluded, never resampled). Every checkpoint is evaluated once on the final set; test scoring stays off in every training session.

## 4. Seeds

The P002 readings are seed-bimodal on both arms (U4b: scratch 0.77 / 0.00 / 0.49, P16 cue retention 1.96 / 0.13 / 0.18). Three seeds cannot carry a confirmatory reading. The stage uses **five or six new seeds** (1214 onward), fresh runs under the frozen procedure; the three U4b runs stay outside the confirmatory set as the exploratory replication reference. Option C below reuses them instead, at a recorded cost in cleanliness.

## 5. Endpoints, thresholds and the non-arrival rule

- **Primary: choice-given-contact under the conflict treatment** on the final set: successes / (successes + wrong first choices), per arm and seed. It reads the memory mechanism (the last cue chosen first) separately from route completion, which U3b and U4 showed to be the volatile part. A seed's reading on an arm is defined only with at least 10 contacts; otherwise the seed is **non-arriving** on that arm (a recorded outcome, never a rerun).
- **Secondary:** route completion (1 - deadlines / episodes) per treatment, and the macro first-choice rate S (the P001 metric, for comparability with the P001 final access).
- **Encoder reading:** cue separation at the stage-1 snapshots (4,000 to 16,000) for C1, and at the C0 stage-1 end.
- **Effect threshold (primary):** 15 percentage points on the per-seed paired difference C1 - C0, fixed here a priori: the developer choice-given-contact of U4b reads 1.00 wherever the scratch arm arrives and 1.00 / 0.58 / 0.48 on the P16 arm, so a 15-point gap separates "chooses the last cue" from "chooses at chance" with margin, and P001's rule (the larger of 5 points and twice the best arm's seed spread) gives 5 points here because the arriving scratch readings do not vary.
- **Effect threshold (secondary, route completion):** twice the developer seed spread of the best arm under the conflict treatment at the freeze (U4b scratch 0.79 / 0.00 / 0.32, spread 0.33, so 65 points): unreachable at this seed count, which is why route completion is secondary and reported with its arrival fraction rather than decided.
- **Decision keys:** `pretraining_effect_on_choice` = hurts if the mean of C1 - C0 over seeds where both arms arrive is at or below -15 points and the sign agrees on at least two thirds of those seeds; helps symmetric; within otherwise; `underpowered` if fewer than three seeds have both arms arriving. `arrival` = the fraction of seeds arriving per arm, with the same sign rule on the paired arrival indicator. `cue_retention` = the fraction of C1 seeds whose encoder cue separation at 16,000 is at or above 0.35 (the U2 / U3b preserved level). The reactive control, if run, must read at or below 0.60 on the final set for the no-shortcut reading to stand.

## 6. Budget options (8.9 compute units per hour; U4b sessions took 5.2 hours for the two arms at 16,000 updates)

| Option | Seeds | Arms | GPU hours | Compute units | Note |
|---|---|---|---|---|---|
| A | 5 new (1214 to 1218) | C0, C1 | about 26 | about 230 | the clean confirmatory set |
| A+ | 5 new | C0, C1, R | about 30 | about 270 | adds the shortcut control on this corpus |
| B | 6 new (1214 to 1219) | C0, C1 | about 31 | about 280 | one more seed against the bimodality |
| C | 3 new (1214 to 1216) + the 3 U4b runs | C0, C1 | about 16 | about 140 | mixes pre-freeze runs into the confirmatory set; recorded as a deviation if chosen |

Plus CPU runtimes (no compute units): developer readings about one hour per seed, the final-set build (three builds) and the final evaluations (one CPU runtime per seed). Sessions run in parallel (three G4 sessions at once were allocated on 2026-10-07); losses of the kind recorded in U4 and U4b (launch-gate failures, a vanished session) should be budgeted at about 10 percent.

## 7. What the stage does and does not settle

It settles the claim for one task structure at one data and exposure point. The paper intent of P002 ([experimental protocol](experimental_protocol.md), section 6) asks for a second task structure; that is a question for the next protocol, not for this stage. The preferred choice at the freeze is option A, with option B if the budget allows; option C is not preferred.
