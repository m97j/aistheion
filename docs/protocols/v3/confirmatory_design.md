# P003 confirmatory stage: design for the freeze

Draft 2026-10-13.1. Status: **design for the freeze; the freeze artifact follows this page.** This page turns the exploratory units of P003 ([experimental protocol](experimental_protocol.md), [units](../../training/p003_units.md)) into a confirmatory stage frozen as P001 and P002 were ([lifecycle](../LIFECYCLE.md)). It states the claim, the arms, the seeds, the endpoints and their thresholds, the sealed final set, the non-arrival rule and the budget. Every number cites a recorded reading.

## 1. The claim to confirm

P002 confirmed that predictive pretraining with the cue-preserving next-frame objective (P16) does not improve the hybrid policy's cue-conditioned first choice over scratch cloning at matched exposure and costs arrival and route completion ([P002 closure](../v2/CLOSURE.md)). P003's exploratory units located the cost: the learned-query pool is a near-uniform mean pool and the cue's fate is decided in its value path (U1); a token channel through the cross-attention fusion collapses route competence on both arms (U2); and adding an explicit demand for the block's position to the predictive objective (the block-centroid targets on the rolled belief and on the projected embedding, weight 1 each) restores the block code in the pooled feature beyond the scratch level, keeps the cue on two of three seeds and brings the pretrained policy's route completion to the scratch level on the same three seeds (U3: conflict route completion 0.83 / 0.55 / 0.70 against the P002 scratch 0.00 / 1.00 / 0.64 and P16 0.08 / 0.02 / 0.00; [U3 record](../../results/p003_u3_block_demand_20261013.json)).

**Claim (to be confirmed or refuted on a sealed final set):** on the index-symbol cue first-choice family under the memory-separating contract (cue register on, attention window 6), with the merged corpus and 16,000 stage-1 updates, predictive pretraining whose objective demands the manipulated object's position (P16 plus the block-centroid targets) is not behind scratch behavior cloning at matched exposure on route completion and on the cue-conditioned first choice, and it repairs the route deficit of P16 pretraining.

Positive, null and negative readings are all legitimate outcomes; the stage is admitted whatever the result.

## 2. Arms

| Arm | Stage 1 (16,000 updates) | Stages 2 to 4 | Source |
|---|---|---|---|
| C0 scratch hybrid | behavior cloning | three cycles of 1,000 (1e-3, 3e-4, 3e-4), developer-loss checkpoint rule | the P002 confirmatory checkpoints, seeds 1214 to 1218, bound by their snapshot hashes ([P002 final access](../../results/p002_final_access_20261010.json)); not retrained |
| C1 P16 hybrid | latent prediction + SIGReg + cue-region-weighted next-frame term | the same | the same P002 checkpoints |
| B block-demand hybrid | C1's objective plus the block-centroid targets on the rolled belief and the projected embedding (`model.block_head`, `objective.block_weight` 1, `objective.embedding_block_weight` 1) | the same | trained in this stage on the same seeds under the identical contract (U3 B1, [U3 record](../../results/p003_u3_block_demand_20261013.json)) |

Model, loader and recipe are those of the P002 confirmatory stage: hybrid backbone, discretized head, cue register on, attention window 6, running vision standardization, fp32 pool path, fp32, batch 8, context 224, prefix 18, 64 GB uint8 loader cache; stage-1 snapshots every 4,000 updates for the encoder probes. The B arm adds 260 parameters (two linear heads). Reusing the P002 checkpoints as C0 and C1 is the budget option chosen (option B below): the contract, the corpus and the seeds are identical, the checkpoints are content-bound on the private store, and they receive their first and only evaluation on the new final set like the B checkpoints.

## 3. Corpus, splits and the sealed final set

- Training: the merged corpus `po_cue_index_symbol_x4_20261007_v1` (2,480 training episodes; [U4 record](../../results/p002_u4_data_scale_20261007.json)). Checkpoint selection for B: the P001 developer set (192 episodes) with the evaluator's foreign-corpus option, as in P002.
- Final set: a new pool of 48 reserved centers drawn on 2026-10-13 from a new private root (the P002 final root plus 100,000; family, cue and split roots offset the same way), distinct from every earlier pool, physically ungenerated until the final access opens; constructed, validated and collected on CPU runtimes by the P001 / P002 final-access procedure (three independent builds must agree; a failing center is excluded, never resampled). Every checkpoint is evaluated once on it; test scoring stays off in every training session.

## 4. Seeds

The five P002 confirmatory seeds (1214 to 1218). C0 and C1 exist for them; B is trained for them now. The three U3 seeds (1212, 1214, 1216) stay as the exploratory reference; seeds 1214 and 1216 are re-trained under the freeze (fresh runs, new sessions) and the U3 runs are not reused.

## 5. Endpoints, thresholds and the non-arrival rule

- **Primary: route completion under the conflict treatment** on the final set (1 - deadlines / episodes), per arm and seed; defined on every seed. The paired difference B - C0 over the five seeds reads the claim's first clause; the paired difference B - C1 reads the repair.
- **Memory endpoint: choice-given-contact under the conflict treatment** (successes / (successes + wrong first choices)), per arm and seed, defined with at least 10 contacts; a seed with fewer contacts on an arm is **non-arriving** on that arm (recorded, never rerun). The paired difference B - C0 over seeds where both arrive reads the claim's second clause.
- **Secondary:** the macro first-choice rate S (the P001 metric), arrival per arm, route completion under the retained treatment.
- **Encoder readings:** cue separation and block decodability of the pooled feature at the B stage-1 snapshots (4,000 to 16,000) and the selected checkpoint, against the P002 values of C0 and C1 on the same seeds ([U1 record](../../results/p003_u1_pool_locus_20261010.json)).
- **Effect threshold:** 15 percentage points on the mean paired difference with sign agreement on at least two thirds of the paired seeds, the P002 rule. Basis: U3's developer deltas against the P002 scratch were +0.83 / -0.45 / +0.06 (mean +0.15) and against the P002 P16 +0.75 / +0.53 / +0.70; the P001 rule (the larger of 5 points and twice the best arm's seed spread) gives an unreachable value for route completion (the P002 scratch spread on the final set was 0.16, so 32 points), so the stage reads non-inferiority within a fixed 15-point band rather than a superiority test on route completion.
- **Decision keys:** `block_demand_vs_scratch_route` = hurts if mean(B - C0) over the five seeds is at or below -15 points with sign agreement on at least two thirds; helps symmetric; within otherwise. `repair_vs_p16_route` = repaired if mean(B - C1) is at or above +15 points with two-thirds sign agreement; not_repaired otherwise. `block_demand_vs_scratch_choice` = hurts / helps / within on choice-given-contact over seeds where both B and C0 arrive, `underpowered` below three such seeds. `arrival` per arm. `cue_retention` = the fraction of B seeds with encoder cue separation at 16,000 at or above 0.35 (the P002 convention) and at or above 1.0. **The claim is confirmed** if `block_demand_vs_scratch_route` is within or helps, `block_demand_vs_scratch_choice` is within or helps, and `repair_vs_p16_route` is repaired; it is refuted if the route key reads hurts; any other combination is reported as partial with the keys that failed.

## 6. Budget (8.9 compute units per hour; the U3 one-arm sessions took 2.3 hours)

| Option | Seeds | Arms trained | GPU hours | Compute units | Note |
|---|---|---|---|---|---|
| A | 5 new (1219 to 1223) | C0, C1, B | about 34 | about 300 | fresh runs of every arm |
| B (chosen) | 1214 to 1218 | B only; C0 and C1 are the P002 checkpoints | about 12 | about 110 | the identical contract, corpus and seeds; the P002 checkpoints bound by hash |

Plus CPU runtimes (no compute units): developer readings per seed, the final-set build (three builds) and the final evaluations (fifteen checkpoints). Sessions run in parallel under the account's three-session cap (two batches); losses of the kinds recorded in P002 and P003 (launch-gate failures, vanished runtimes) are budgeted at about 10 percent. P003 spend before this stage: about 185 compute units; the amended cap is 300.

## 7. What the stage does and does not settle

It settles the claim for one task structure at one data and exposure point and for one form of the object-position demand. A second task structure remains a question for the next protocol. The stage reuses pre-stage checkpoints as two of its three arms, which is recorded as the chosen option; the B arm's runs are fresh under the freeze.
