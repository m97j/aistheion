# Protocol P005 (`aistheion-p005`, opened 2026-10-21, closed 2026-10-29)

Closure record: [CLOSURE.md](CLOSURE.md) (no claim; the recipe of record and the ensemble mechanism recorded). Protocol: [experimental_protocol.md](experimental_protocol.md). Executed units: [P005 units](../../training/p005_units.md). Protocol numbers are independent of release numbers ([lifecycle](../LIFECYCLE.md)); P005 does not imply a release.

P005 is the fifth research cycle, after P001 ([closure](../v1/CLOSURE.md)), P002 ([closure](../v2/CLOSURE.md)), P003 ([closure](../v3/CLOSURE.md)) and P004 ([closure](../v4/CLOSURE.md)). Nothing is frozen at the opening; a freeze precedes only a confirmatory stage, if the exploratory units put a claim on the table.

## What P004 handed over

- The route deficit of the pretrained policies against scratch sits on the required-target-1 side of every developer pair (the push back toward the agent after circling the T) and ends as a terminal near miss; it is not the cue at the pool (the reserved channel keeps it), not the choice, not the horizon, not the teacher's sparse parking leg (a dense teacher of the same waypoints leaves it within 15 points) and not the step size (a lower peak learning rate trades oscillation for incomplete convergence).
- Scratch behavior cloning itself carries the lottery: on the 600-episode corpus, at either peak learning rate and on either teacher, the logged dev loss oscillates by two orders of magnitude inside a 1,000-update run, some runs never visit a trough, and whether a run does decides its route completion more than any intervention tested (P004 U4 / U5; T123 to T127 on the v1 matrix).
- Measurement rules that every later comparison keeps: snapshots every 250 updates with the lowest logged dev loss evaluated, at least five seeds, the runs that never reach a trough reported, and each policy read on its own corpus's developer set (or on the P001 developer set with the foreign-corpus option).

## What P005 asks

Whether the run-level variance of scratch behavior cloning is reduced by weight averaging over the saved snapshots (Q1) or by data scale (the merged four-times corpus under the same recipe, Q2), with the dev-loss snapshot rule kept, five seeds, and route completion read at the same developer set; and, once a recipe whose seeds agree exists, whether the pretraining question of P002 to P004 reads differently on it (Q3, a later unit).

## Why this before a second task structure

Every negative claim of P002 to P004 was read through a policy whose seeds disagree by more than the effects sought. A second task structure would inherit the same measurement noise. Fixing the recipe whose seeds agree is cheaper than any structural change and makes every later comparison, including a second structure, readable.
