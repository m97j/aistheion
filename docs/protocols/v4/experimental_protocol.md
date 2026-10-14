# Protocol P004: a reserved cue channel at the visual pool

Identifier `aistheion-p004`. Revision draft-2026-10-14.1. Status: **open, exploratory** (nothing frozen). Scope page: [README](README.md). Executed units and outcomes: [P004 units](../../training/p004_units.md).

## 1. Question

P003 ([closure](../v3/CLOSURE.md)) located the cue loss of the pretrained encoder in the pooled feature and read, after its outcomes, that the loss happens at the pool's projection: the cue-panel patch tokens carry the cue on every seed, the single learned-query pool keeps it on a seed-dependent subset. The route deficit of the pretrained policy against scratch sits on the seeds that lose the cue.

**Q1 (lottery).** If eight of the 64 pooled dimensions are written only by the cue-panel tokens (the projected mean of the sixteen panel tokens), does the pooled feature keep the cue on every seed through 16,000 pretraining updates under the P003 objective (P16 plus the block-centroid targets)?

**Q2 (capacity).** Does the shared pool, narrowed to 56 dimensions, keep the block code the block demand restored (pooled block-centroid error within 1.5 times the P003 B arm's)?

**Q3 (deficit).** On the seeds that lost the cue under the P003 B arm (1214, 1215), does the pretrained policy with the reserved channel reach the P002 scratch level on conflict route completion, and does it exceed B by the registered margin?

Positive, null and negative answers are all legitimate outcomes. A removed lottery with a persisting deficit locates the deficit downstream of the pool and closes the pooling line; a persisting lottery with the reserved slice itself drifting redirects the question to the slice's own projection.

## 2. What P004 inherits and may change

Inherited unchanged unless a unit changes it with a reason: the task family, the index-symbol cue, the split and failure rules, the merged training corpus and the P001 developer set, the memory-separating contract (hybrid backbone, cue register, attention window 6), the P003 objective of the B arm (P16 plus the block-centroid targets), the freeze-v3 training recipe with the dev-loss checkpoint rule, the 16,000-update stage-1 exposure, the resumable session form of the P003 confirmatory stage (resume points every 2,000 updates, ledger slices, pruning), the content-bound receipts and evaluators, the P002 and P003 records of the same seeds as controls.

Free to change, when a unit's evidence asks for it: the reserved width and region (fixed at eight dimensions over the 64-row panel for the first unit; no sweep inside a unit), the form of the reserved channel (the region mean, or a learned query restricted to the region), the objective (if the reserved slice carries the cue but the policy ignores it, a demand on the slice is the next candidate), the model scale within the 1B unique-parameter cap.

## 3. Exploratory units (planned; each registered before its outcome)

| Unit | Kind | Question it serves | Readings declared at registration |
|---|---|---|---|
| U1 reserved channel: pre-read and pilot | CPU pre-read (random initializations of the reserved and the B configurations, seeds 1214 to 1216, the registered pool probe with the new slice readings, no training), then GPU (arm R = the P003 B arm with `pool_reserved_width=8` over `[0,64,0,64]`, seeds 1214 and 1215 (cue lost under B) and 1216 (retaining control), one resumable G4 session per seed) | Q1, Q2, Q3 | K0 the reserved slice carries the cue at initialization (slice separation at or above 1.0 on three of three; a failed K0 stops the GPU part); K1 lottery removed (pooled separation at or above 1.0 at 16,000 on three of three and the slice at or above 1.0 at every retained snapshot); K2 block code kept (at most 1.5 times B's error on two of three); K3 R minus the P002 scratch on conflict route completion by the P002 rule; K4 R minus B at or above 15 points on both cue-losing seeds; the next rule in the registration |
| Confirmatory | GPU, frozen | Q3 | only if U1 reads a claim candidate (K1 removed, K2 kept, K3 within or helps): five seeds against the P003 B and the P002 scratch checkpoints of the same seeds, a new sealed final set; designed and frozen before any run; budget decision first |

Units may be added, split or dropped; the table is revised with the reason. U1's pre-read (2026-10-14, [record](../../results/p004_u1_pre_read_20261014.json)) read K0 `not_constructed`: at initialization the reserved slice separates the developer pairs at 0.04 / 0.15 / 0.11 against 0.97 to 1.04 for the panel tokens, because the region mean cancels the symbol's patch differences and the running standardization scales the slice by the panel's presence swing; the registered rule stops the GPU pilot. The gate's threshold (1.0) was taken from trained encoders and no initialization reaches it (the B pool reads 0.5 to 0.85 at initialization), so a follow-up unit needs a gate read on a short training smoke (does the objective write the cue into the slice) and possibly a learned panel query in place of the region mean; both need a new registration.

## 4. Readings and rules

U1 inherits the P003 probes (the pool probe over the stage-1 snapshots and the selected checkpoint, now with the separation of the shared and the reserved slices; the cue-availability probes; the first command; the developer evaluation under the full intervention and the conflict treatment) and the P002 endpoints and failure table. The reference points are the records of the same seeds: the P003 B arm (matrix record), the P002 scratch and P16 arms. Thresholds: cue separation retained at 1.0 (the P002 and P003 threshold), block-error ratio 1.5 (the P003 U3 threshold), route points 15 with two-thirds sign agreement, arrival at ten contacts.

## 5. Budget and placement

Compute units are shared with another project; about 1,280 of the account's units have gone to P001 to P003. The CPU pre-read uses a CPU runtime of the provider (no units). The GPU pilot is three resumable G4 sessions of about 2.4 GPU hours each (about 64 units at 8.9 per hour, plus about 10 units per continuation attempt if a runtime vanishes). The exploratory cap of P004 was set on 2026-10-14 at 150 compute units (after the U1 pre-read); no GPU runs before a unit's gate passes.

## 6. Publication intent

The P002 and P003 intent stands: a paper only on a coherent claim about the alignment between predictive objectives and memory-dependent control that holds across at least two task structures and is explained mechanistically. P004 is the removal half of the mechanism: if the reserved channel removes the lottery and the deficit, the second task structure runs under the reserved pool and the claim becomes a positive one (a named bottleneck, its mechanism and its repair). If it removes the lottery but not the deficit, the mechanism of the deficit moves downstream, and the second task structure still runs under the reserved pool, with the P002 negative claim as the result of record.
