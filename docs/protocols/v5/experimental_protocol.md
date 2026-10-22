# Protocol P005: the run-level variance of scratch behavior cloning

Identifier `aistheion-p005`. Revision draft-2026-10-21.1. Status: **open, exploratory** (nothing frozen). Scope page: [README](README.md). Executed units and outcomes: [P005 units](../../training/p005_units.md).

## 1. Question

P004 ([closure](../v4/CLOSURE.md)) excluded, one by one, the cue at the pool, the choice, the horizon, the teacher's sparsity and the step size as causes of the route deficit that P002 and P003 read on their weak seeds, and located the remaining variance in the training process of scratch behavior cloning itself: the logged dev loss oscillates by two orders of magnitude inside a 1,000-update run and the runs that never visit a trough complete no routes.

**Q1 (averaging).** Does averaging the weights of the saved snapshots (a uniform average of the last three checkpoints, 250 updates apart) reduce the spread of required-target-1 conflict route completion across five seeds and remove the runs that never reach a trough, without lowering the mean?

**Q2 (data scale).** Does the merged four-times corpus (2,480 training episodes), under the same recipe and exposure, do the same?

**Q3 (pretraining, later).** On a recipe whose seeds agree, does predictive pretraining still hurt route completion against scratch (the P002 / P003 reading), and does the reserved cue channel still read `within`?

Positive, null and negative answers are all legitimate outcomes. A recipe whose seeds agree closes the measurement question of P002 to P004 and makes Q3 readable; no such recipe locates the variance in the task and the model size, and the next protocol is a second task structure.

## 2. What P005 inherits and may change

Inherited unchanged unless a unit changes it with a reason: the task family and the index-symbol cue (A3 corpus), the dense corpus of P004 as an available teacher, the split and failure rules, the P001 developer set as the common evaluation set (foreign-corpus option for policies trained on the merged corpus), the T117 scratch recipe (po_developer base, running standardization, standardized cue register, discretized head, fp32 pool path, batch 8, context 224, cosine with 50 warmup updates to a tenth, 1,000 updates), the snapshot rule (checkpoints and evaluations every 250 updates; the lowest logged dev loss selected), the keys' form (the P002 rule on five seeds: mean beyond 15 points with three-of-five sign agreement), the store-resilient pilot pipeline (each completed run uploaded; a relaunch reuses stored runs).

Free to change, when a unit's evidence asks for it: the averaging form (uniform tail average first; EMA if the trainer gains it), the exposure, the corpus.

## 3. Exploratory units (planned; each registered before its outcome)

| Unit | Kind | Question it serves | Readings declared at registration |
|---|---|---|---|
| U1 run variance: weight averaging and data scale | GPU, one G4 session: arm C (A3 corpus, the recipe; the selected snapshot and the uniform average of the snapshots at 500 / 750 / 1,000 both evaluated), arm D (the merged four-times corpus, the same recipe and exposure, read on the P001 developer set with the foreign-corpus option; selected and averaged snapshots), seeds 1214 to 1218 | Q1, Q2 | K1 troughs (the no-trough count per arm and reading); K2 competence (required-target-1 conflict route completion per seed, averaged minus selected within C for Q1, D minus C for Q2, the P002 rule); K3 spread (the standard deviation across seeds halved); the next rule in the registration |
| U1 outcome (2026-10-22) | [record](../../results/p005_u1_run_variance_20261022.json) | Q1, Q2 | K2 hurts for both single changes; the averaged snapshot collapses (snapshots 250 updates apart are not one basin), four times the data reorders the seeds without narrowing the spread; by the letter D_averaged is a candidate (a collapsed reading; the candidacy rule had no floor on the mean), in substance none. Next: a CPU mode-connectivity reading of the stored snapshots before any EMA unit |
| U2 mode connectivity | GPU, one G4 session: the U1 arm C runs retrained (deterministic) with their snapshots at 250 / 500 / 750 / 1,000 kept and stored; the developer loss along the linear path between consecutive snapshots (eleven points, 750 -> 1,000 primary), the midpoint of 750 -> 1,000 evaluated, the path between seeds' selected snapshots as a secondary reading | Q1 (why averaging collapsed) | K1 connectivity (a barrier above the no-trough level on at least three of five runs -> barriered; at most one -> connected); K2 midpoint competence (the P002 rule against the selected reading); the next rule in the registration: connected and within -> a short-horizon average or EMA unit; barriered or hurts -> no EMA, the variance is basin selection |
| U2 outcome (2026-10-22) | [record](../../results/p005_u2_mode_connectivity_20261022.json) | Q1 | K1 connected (no dev-loss barrier on 750 -> 1,000 for any seed; early segments barriered on two or three seeds), K2 hurts by the letter: the midpoints read required-target-1 route 0.71 / 0.83 / 0.0 / 0.0 / 0.69 against the selected snapshots' 0.17 / 0.92 / 0.27 / 0.85 / 0.85 at dev losses within 0.001 to 0.003 of each other (seed 1217's midpoint still descending). In substance the run-level variance is the closed-loop reading's sensitivity to weight displacements the developer loss does not resolve, not basin selection; the retrain reproduced the dev loss to 0.5 percent and the route reading to one episode (addendum). Next: no EMA unit; preferred: closed-loop developer selection among nearby candidate weights (split developer families), the registered branches (capacity, objective, closure) second |
| U3 closed-loop developer selection | local CPU, no GPU: the U2 retrained runs' snapshots 750 and 1,000 and three path points between them (five candidates per seed), each read closed-loop on the whole developer split; the 48 developer families split by sorted position into half A (selection) and half B (report) | Q1 (the selector in place of the optimizer) | K1 spread (half-B required-target-1 conflict route completion across seeds, closed-loop against dev-loss selection; narrows at half); K2 competence (the P002 rule on half B); candidacy = narrows, helps or within, and the half-B mean not below the dev-loss selection's; the next rule in the registration: candidate -> replication on new seeds with the selection in the pipeline; otherwise robustness training or closure |
| U3 outcome (2026-10-22) | [record](../../results/p005_u3_closed_loop_selection_20261022.json) | Q1 | K1 unchanged (half-B sd 0.235 against 0.306), K2 within (mean +0.09: seed 1214 rescued, 0.25 -> 0.71 on half B, the others already at their best candidate), the floor holds (half-B mean 0.73 against 0.64); not a candidate by the letter. In substance a free improvement of the recipe that cannot remove the variance: on the weak seeds every path point reads 0.0 and only the final snapshot completes routes (a small competent region), on the strong seeds the whole segment is competent. Cross-host evaluator determinism one episode in 48. Next: the registered branches (robustness training or closure); preferred: a DART-form noise-injected teacher corpus as the robustness form |
| Confirmatory | GPU, frozen | Q3 | only if U1 (or a follow-up unit) reads a recipe whose seeds agree (K3 narrows with K2 within or helps): the pretraining question re-posed on that recipe with fresh seeds and a sealed final set; designed and frozen before any run; budget decision first |

Units may be added, split or dropped; the table is revised with the reason.

## 4. Readings and rules

U1 inherits the P004 pilot readings (the training ledger with the logged dev loss every 250 updates, the selected snapshot, the developer evaluation under the full intervention on the conflict and retained treatments, the first-command probe) and adds the averaged snapshot's evaluation. Thresholds: route points 15, sign agreement three of five, no-trough dev loss 0.1, spread halving 0.5.

## 5. Budget and placement

The exploratory cap of P005 is 200 compute units (authorized 2026-10-21): U1 about 15 (ten runs plus twenty evaluations in one session; executed 2026-10-22 at about 33 over two sessions, each run taking about 19 min with its probe, two evaluations and the store upload), U2 about 10 (one session; the retrain and the readings), two or three single-change follow-ups of about 10 each, and a pretraining pilot of about 60 if a recipe emerges; a confirmatory stage is a separate decision. GPU work on the provider's G4 runtimes through the store-resilient pipeline; CPU readings locally or on CPU runtimes.

## 6. Publication intent

A recipe whose seeds agree, with the measurement rules above, is the methodological result P002 to P004 lacked; the Q3 reading on it is the scientific one. Developer readings only until a freeze.
