# Protocol P003 (`aistheion-p003`, opened 2026-10-10)

Living protocol: [experimental_protocol.md](experimental_protocol.md). Executed units: [P003 units](../../training/p003_units.md). Protocol numbers are independent of release numbers ([lifecycle](../LIFECYCLE.md)); P003 does not imply a release.

P003 is the third research cycle, after P001 ([closure](../v1/CLOSURE.md)) and P002 ([closure](../v2/CLOSURE.md)). Nothing is frozen at the opening; a freeze precedes only a confirmatory stage, if the exploratory units put a claim on the table.

## What P002 handed over

- A confirmed, bounded claim: on the index-symbol cue first-choice family under the memory-separating contract, with four times the P001 data and 16,000 stage-1 updates, predictive pretraining with the cue-preserving next-frame objective (P16) does not improve the cue-conditioned first choice over scratch behavior cloning at matched exposure (primary key `within`) and costs arrival (3 of 5 seeds against 5 of 5) and route completion (0.24 against 0.78 under conflict).
- Two unexplained regularities in the pretrained arm, both upstream of the belief. (1) The encoder's cue retention at the pretraining end is bimodal by seed: over the eight P16 seeds read in P002 (U4b and the confirmatory matrix) the pooled feature's cue separation at 16,000 updates is either about 1.9 to 2.0 (seeds 1211, 1215, 1216, 1218) or about 0.08 to 0.18 (seeds 1212, 1213, 1214, 1217), with the fate visible by 4,000 updates and the random initialization sitting between the two modes (about 0.45). (2) Where the cue is retained, the pretrained policy still completes fewer routes than the scratch policy (conflict route completion 0.49 / 0.00 / 0.40 against 0.82 / 0.64 / 0.90 on the three retaining confirmatory seeds; 0.30 against 0.77 in U4b), with the first command matching the teacher's.
- A publication intent that P002 alone does not meet: a coherent claim across at least two task structures, explained mechanistically.

## What P003 asks

The pooled visual feature is the only visual channel into the belief, and it is one learned query's attention-weighted average of the 252 patch values per head, 64 dimensions wide, shared by everything the belief needs to see (the 16 panel patches that carry the cue, the block, the targets). P003 asks whether that pooling is the common locus of both regularities: whether cue retention is decided by where the query attends and by the pixel path's collapse to the pair-mean panel (an initialization lottery that the objective then amplifies), whether predictive pretraining displaces the block's position code in the same feature (the route deficit), and whether a pooling that removes the lottery and the capacity contest changes the sign of the pretraining effect. The first unit is a CPU diagnostic on the snapshots P002 retained; a pooling intervention follows only if the diagnostic locates the loss in the pool.

## Why this before a second task structure

A second task structure would test the P002 claim across structures, as the publication intent requires, but with the same pooling it would most likely replicate the negative result with its mechanism still unexplained, and a reviewer could attribute both results to a bottleneck of this architecture rather than to predictive pretraining. The teacher's route competence is a ceiling on every arm alike and does not touch the mechanism. P003 therefore takes the mechanism first, at a cost of no GPU for its first unit, and leaves the second task structure to the protocol that runs under a pooling that is not the lottery.
