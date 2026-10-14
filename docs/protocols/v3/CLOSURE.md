# Closure record: protocol P003 (`aistheion-p003`)

Closed 2026-10-14. Protocol document: [experimental_protocol.md](experimental_protocol.md) (draft-2026-10-13.1); confirmatory design [confirmatory_design.md](confirmatory_design.md); freeze [aistheion-p003_freeze_20261013.yaml](freeze/aistheion-p003_freeze_20261013.yaml) (identity `bead6a15...`, [record](../../results/p003_freeze_20261013.json)). Unit records: [P003 units](../../training/p003_units.md).

## Objective

P003 asked whether the single-query visual pool is the locus of the two regularities P002 left unexplained in the pretrained arm: the seed-bimodal retention of the cue at the pooled feature, and the route-completion deficit of the pretrained policy against scratch cloning (Q1, Q2), and whether a pooling or objective change at that locus removes them (Q3). The exploratory phase ran three units: a pool diagnostic on the P002 snapshots (U1), a token-fusion intervention (U2) and an objective-demand intervention (U3).

## Frozen claim and readings

Claim (frozen 2026-10-13, option B of the design): under the P002 contract and exposure (the merged corpus, 16,000 stage-1 updates, cue register on, attention window 6), adding explicit block-centroid targets to the cue-preserving next-frame objective (P16) brings the pretrained hybrid policy to the scratch level on conflict route completion and repairs it against P16. Readings on the sealed final set (42 of 48 reserved families passed the registered failure rule, 168 episodes, built identically by three CPU runtimes), one evaluation per checkpoint, five seeds (1214 to 1218), the B arm against the P002 scratch (C0) and P16 (C1) checkpoints of the same seeds bound by hash before any outcome:

- `block_demand_vs_scratch_route` (primary, claim): **hurts**. Conflict route completion B - C0 = -0.44 / -0.23 / +0.01 / -0.01 / -0.10 (mean -0.15 against the 15-point threshold, four of five negative). B 0.54 / 0.54 / 0.69 / 0.48 / 0.79; scratch 0.98 / 0.76 / 0.68 / 0.49 / 0.88.
- `repair_vs_p16_route` (primary, repair): **repaired**. B - C1 = +0.54 / +0.07 / +0.69 / -0.06 / +0.45 (mean +0.34). Arrival (at least ten contacts): B 5 of 5, scratch 5 of 5, P16 3 of 5.
- `block_demand_vs_scratch_choice` (memory): **within**. Choice-given-contact under conflict 1.00 on every B seed; scratch 1.00 / 1.00 / 1.00 / 0.78 / 1.00; deltas 0 / 0 / 0 / +0.22 / 0.
- Claim: **refuted** (failing key: the route key against scratch).

Developer side (the matrix record): the block code is restored at the pretraining end on every seed (pooled block error 8.4 / 10.1 / 9.2 / 7.5 / 11.7 against 11.8 to 19.8 for the P002 scratch snapshots read in U3), cue retention at 16,000 updates 0.30 / 0.21 / 1.38 / 1.92 / 1.57 (three of five at or above 1.0, the P002 rate), and seed 1215 lost its block code again by the selected cloning checkpoint (32.1).

## Planned versus actual procedure

Planned (section 3 of the protocol): U1 pool diagnostic, U2 pooling intervention, then a confirmatory stage if a claim emerged. Actual: U1 (the pool is a near-uniform mean pool, rendering weak, block code displaced in the P16 feature; `pool_locus_capacity`), U2 (patch tokens through the cross-attention fusion: `fusion_hurts`, the lottery flips rather than resolves), U3 (explicit block-centroid targets: block code restored, routes at the scratch level on three seeds, repaired against P16; claim candidate), then the frozen confirmatory stage on five seeds with a sealed final set. The confirmatory stage changed its execution form once before any outcome (registration versions 2 and 3): after four training runtimes vanished at the provider in one night, a lost session is continued exactly from the store (resume points every 2,000 updates, ledger slices, pruning of stale snapshots, a runtime-free namespace identity) instead of being restarted; two seeds (1217, 1218) were completed that way.

## Deviations

All recorded in the unit records before the affected outcomes (the matrix record lists five, the final-access record four). The provider's runtimes vanished four times during training and once during a final evaluation; two concurrent continuation attempts collided once on one run id (the second attempt owns the run; a per-run lock prevents a repeat); seed 1214 was evaluated twice on the final set because the client lost the first session after it had completed (the first evaluation, recovered from the store, is the reading of record; the repeat is kept beside it and agrees to within one episode); the first-stage ledgers of the two continued seeds carry a recorded gap (the probes read the stored snapshots, not the ledgers).

## Artifacts

- Corpus: the P002 merged corpus (2,480 training episodes, 192 developer); final corpus: 42 of 48 reserved families, 168 episodes (roots 560928 / 560901 / 560902 / 560903), three independent builds agreeing byte for byte.
- Checkpoints: 15 bound by registration (five B, five scratch, five P16), with the stage-1 snapshots every 4,000 updates and the cycle ends of the B arm in the private store; the exploratory units' selected checkpoints retained.
- Reports: 15 final evaluation reports and every developer report (pool probes, cue-availability probes, first command, developer evaluations); training ledgers of every GPU line (two with a recorded gap).
- Code: the repository at the closure commit; the frozen source bundles per session; added during P003: the pool attention probe, the cue register conditioning the cross-attention fusion, the block-centroid targets, and the store-continuity helpers (listing, resumable step, pruning, ledger slices, resume across runtimes, the runtime-free namespace contract) with their tests.

## Results

The claim is refuted on its primary route key: with the block demand, the pretrained policy still completes fewer conflict routes than the scratch policy (0.60 against 0.76 on average). The two other frozen keys hold: the block demand repairs the P16 policy (+34 points, arrival 5 of 5 against 3 of 5) and the cue-conditioned choice is at ceiling on every B seed (within). The deficit against scratch is carried by the two seeds whose encoder lost the cue during pretraining (1214, 1215: -44 and -23 points); on the three cue-retaining seeds it is +1 / -1 / -10 points.

## Interpretation and failure analysis

P003 settles two of its three questions. The pool is a near-uniform average over patches (U1), and what it loses under predictive pretraining is a capacity contest between the cue, the block code and the next-frame rendering (U1, U3): an explicit block demand restores the block code and repairs the route deficit against P16. What the block demand does not do is remove the retention lottery: three of five seeds keep the cue at the pooled feature and two lose it, the same rate as P002, and the lost seeds are exactly the seeds that fall short of scratch. The P002 negative claim (pretraining costs arrival and route completion against scratch) therefore stands, narrowed: the cost is paid on the seeds that lose the cue, and the mechanism P003 named (displacement of position codes at the pool) is real but not the whole of it. The token-fusion form of a pooling change (U2) made routes worse on every arm, so a pooling intervention that removes the lottery is still untested in a form that does not also break the scratch policy.

## Decision

**Protocol closed with its confirmatory claim refuted; not a release milestone.** P003 is recorded as a mechanistic result (pool locus, capacity contest, block demand as a repair against P16) and a negative confirmatory result (the block demand does not reach the scratch level). No model from P003 is selected for the next stage; the P002 scratch checkpoints remain the reference policy.

## Next protocol

`P004` candidates, in the order the evidence suggests: (1) the retention lottery as the direct target: a pooling that reserves capacity for the cue panel (a panel-anchored second query, or the cue register fed from the panel region rather than the pooled feature) tested first by the pool probes at the pretraining end over the eight P002 seeds plus the five of P003, before any policy training; (2) a second task structure under the P002 and P003 contracts, so that the negative claim can be stated across structures; (3) teacher quality (the P002 handover's third candidate), untouched so far. The budget decision precedes any GPU unit.
