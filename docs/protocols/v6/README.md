# Protocol P006 (`aistheion-p006`, opened 2026-11-07, closed 2026-12-15)

Protocol document: [experimental_protocol.md](experimental_protocol.md). Closure record: [CLOSURE.md](CLOSURE.md). Executed units: [P006 units](../../training/p006_units.md). Protocol numbers are independent of release numbers ([lifecycle](../LIFECYCLE.md)); P006 does not imply a release.

P006 is the sixth research cycle, after P001 ([closure](../v1/CLOSURE.md)), P002 ([closure](../v2/CLOSURE.md)), P003 ([closure](../v3/CLOSURE.md)), P004 ([closure](../v4/CLOSURE.md)) and P005 ([closure](../v5/CLOSURE.md)). Nothing is frozen at the opening; a freeze precedes only a confirmatory stage, if the exploratory units put a claim on the table.

## What P005 handed over

- The recipe of record: the T117 scratch recipe with the dev-loss snapshot rule and closed-loop developer selection on half of the developer families (the other half reporting), at least five seeds, the runs that never reach a loss trough reported.
- The location of the run-level variance: closed-loop sensitivity on a connected late-training loss landscape (policies whose developer losses differ by 0.001 complete 0.3 to 0.5 more or fewer routes), not basin selection; averaging, data scale, a noisy teacher and a longer exposure leave it in place.
- One execution-side mechanism (the temporal ensemble of a chunked head, +0.43 on identical weights across five seeds), a pilot without replication, and a chunk objective that does not settle at the recipe's schedule.
- The capacity question as the one training-side lever not yet tested: every reading so far is at width 64, where the policy path holds about 0.35 M parameters (the 13.0 M of the stored model are mostly a linear pixel head that behavior cloning never trains).

## What P006 asks

Whether a wider network at the recipe of record reduces the run-level spread of closed-loop route completion across seeds and raises its mean (Q1); whether the temporal-ensemble effect replicates on new seeds and whether capacity lets the chunk objective settle (Q2); and, as secondary readings, whether independently trained runs converge in their representations as width grows and whether competent runs resemble each other more than failing ones (Q3).

## Why capacity before a second task structure

The P005 closure ranked a second task structure first. The direction review of 2026-11-07 moved capacity ahead: it is a single change at the recipe of record, it is the one training-side explanation of the variance the protocols have not excluded, theory predicts its sign (the variance due to initialization falls with width in over-parameterized networks), its width-64 arm on new seeds is the replication of the recipe of record, and a second task structure would otherwise inherit an untested model size. The second task structure is designed on the CPU in parallel and becomes the next protocol if capacity is ruled out.

Note (2026-12-05): the width-64 arm's comparison with P005 arm C (U2 K3) reads differs by the letter, inside the seed spread ([p006_u2_capacity_20261205.json](../../results/p006_u2_capacity_20261205.json)).

Correction (2026-12-05): the wording above (left as written) calls the P005 U6 ensemble effect (+0.43) an effect on identical weights. +0.43 is the mean half-B difference between the candidates each execution selected for itself on half A (the two executions selected different candidates on three of five seeds); on identical weights the effect is +0.20 at the fixed final snapshot (almost all from seed 1215) and +0.21 averaged over the 25 candidates. The P005 records are unchanged; the values are recomputed from the P005 U6 record in the P006 U3 record ([p006_u3_chunk_capacity_20261205.json](../../results/p006_u3_chunk_capacity_20261205.json)).
