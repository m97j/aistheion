# Protocol P004 (`aistheion-p004`, opened 2026-10-14, closed 2026-10-21)

**Closed 2026-10-21 with no claim: [closure record](CLOSURE.md).** The pages below are the protocol as it was written at the opening and revised during the units.

Living protocol: [experimental_protocol.md](experimental_protocol.md). Executed units: [P004 units](../../training/p004_units.md). Protocol numbers are independent of release numbers ([lifecycle](../LIFECYCLE.md)); P004 does not imply a release.

P004 is the fourth research cycle, after P001 ([closure](../v1/CLOSURE.md)), P002 ([closure](../v2/CLOSURE.md)) and P003 ([closure](../v3/CLOSURE.md)). Nothing is frozen at the opening; a freeze precedes only a confirmatory stage, if the exploratory units put a claim on the table.

## What P003 handed over

- The pool is the locus of the cue loss, and the loss is in the pool's projection, not upstream. Read from the P002 and P003 records after their outcomes (a synthesis, not a registered key): on every one of the thirteen pretrained seeds read so far, the cue-panel patch tokens separate the developer pairs at the cue tick (1.4 to 1.8 at 16,000 updates), while the pooled feature separates them on seven seeds (1.4 to 2.0) and not on six (0.08 to 0.30). Along the P003 trajectories the token separation stays within 1.38 to 1.59 at every retained snapshot while the pooled separation wanders (seed 1214: 0.12, 0.51, 1.02, 0.83, 0.30). The cue survives the spatial layers on every seed; a seed-dependent drift of the shared pool's projection removes it.
- The route deficit of the pretrained policy against scratch is carried by the seeds that lose the cue (P003 final access: -44 and -23 points on the two cue-losing seeds, +1 / -1 / -10 on the three retaining ones), and an explicit block demand repairs the P16 policy without reaching the scratch level.
- A pooling change that routes the patch tokens through the cross-attention fusion made routes worse on every arm (P003 U2): a pooling intervention has to leave the shared visual path as it is.

## What P004 asks

Whether reserving part of the pooled feature for the cue-panel tokens, a slice that only those tokens can write, removes the seed-dependent loss of the cue at the pool (Q1), keeps the block code the P003 block demand restored (Q2), and brings the pretrained policy to the scratch level on route completion on the seeds that lost the cue under the P003 arm (Q3). The reserved slice is the projected mean of the sixteen panel tokens (eight of the 64 pooled dimensions); the learned-query pool keeps the other 56; everything downstream is unchanged.

## Why this before a second task structure

The P002 negative claim (pretraining costs arrival and route completion against scratch) now has a candidate mechanism with a candidate removal that touches one module and no objective. If the reserved slice removes the lottery and the deficit, the claim across task structures becomes a positive one with a named bottleneck and its repair, which is what the publication intent asks for; if it removes the lottery but not the deficit, the deficit is located downstream of the pool for the first time, and the second task structure runs under the reserved pool with that knowledge. Either outcome is cheaper to obtain than a second task structure under the old pool, whose result could not be attributed.
