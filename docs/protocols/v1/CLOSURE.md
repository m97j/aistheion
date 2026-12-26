# Closure record: protocol P001 (`sensorimotor-v1`)

Closed 2026-10-04. Protocol document: [experimental_protocol.md](experimental_protocol.md) (draft-2026-09-11.8); freeze [version 3](freeze/sensorimotor-v1_freeze_20261001_v3.yaml) (identity `09ae1adb...`); report of record [sensorimotor_v1_main_stage_report.md](../../results/sensorimotor_v1_main_stage_report.md); result [final_access_20261004.json](../../results/final_access_20261004.json); replication pointers [replication_package_20261004.json](../../results/replication_package_20261004.json); development account [project_record.md](../../project_record.md).

## Objective

Under the same permitted observation / action history and accounted exposure, does action-conditioned predictive representation learning interact with a persistent hybrid belief to improve closed-loop control under partial observation? Confirmatory design: the four-arm matrix (predictive pretraining P x persistent memory M), three training seeds, a tuned reactive control.

## Frozen hypothesis and readings

Score S = required-target first-choice rate under the full-history intervention, macro over the two treatments of the index-symbol cue first-choice family. Readings: predictive effects S10 - S00 and S11 - S01, memory effects S01 - S00 and S11 - S10, interaction I; threshold = max(5 points, 2 x the developer seed spread of the best arm), frozen at 24.6 points before final access; decision rule `interaction_detected` / `main_effects_only` / `no_effect_beyond_threshold`.

## Planned versus actual procedure

Planned: task freeze -> adapter selection -> profiling -> freeze -> matrix -> final access. Actual: the same chain with three additional loops recorded in the [entry plan](../../training/main_stage_entry_plan.md): (1) the first-choice task was not learnable until the cue became a family-invariant index symbol (task amendment A3) and the reveal control had to be learned rather than evaluator-side; (2) the first matrix (freeze v2) was admitted but unreadable (threshold 51.9 points from a seed spread of 0.26), so five diagnostic units led to freeze v3 (three restart cycles, developer-loss checkpoint rule) and a rerun; (3) final access needed three pre-outcome amendments (collector contract comparison, explicit foreign-corpus evaluation, content-bound snapshot fetch after the store's history squash) and one post-outcome addendum (host standby released the evaluation sessions after every report had reached the store).

## Deviations

All recorded in the unit records before the affected outcomes, except the post-outcome addendum of the final access and the report-field correction (foreign-corpus record placement), both logged in [final_access_20261004.json](../../results/final_access_20261004.json). No predeclared reading was changed after an outcome. The final set carries the train split label by the frozen manifest builder's constraint; nothing trained on it. Experiment tracking was disabled by design; the per-step training ledgers are the training record (archived in the private store).

## Artifacts

- Developer corpus: 198 families, 792 episodes (family manifest `ee00794a...`, episode manifest file `aecb1197...`); final corpus: 36 of 48 families passed, 144 episodes (episode manifest `9cd050fd...`), constructed identically by three independent sessions.
- Checkpoints: 15 (12 selected + 3 reactive) of the version-3 matrix, bound by snapshot-manifest and config hashes; the version-2 matrix finals and the pilot cycle ends retained in the private store.
- Reports: 15 final evaluation reports and every developer report; training ledgers of every GPU line.
- Code: the repository at the initial commit of 2026-10-04; the frozen source bundle manifest `5529e567...`; evaluator `f579e91e...`.

## Results

Final means A00 0.921, A10 0.512, A01 0.692, A11 0.345, reactive 0.000. Predictive contrasts -41.0 and -34.7 points (beyond threshold, developer sign), memory contrasts -22.9 and -16.7 (within), interaction +6.2 (within). Decision `main_effects_only`.

## Interpretation and failure analysis

Within this freeze, predictive pretraining under the latent-prediction objective lowers the first-choice rate on both memory forms; the persistent hybrid belief does not improve over attention history; no interaction. In the protocol's failure table: a prediction failure (inspect alignment and objective before scaling) and a null memory effect against the tuned control. Seed 1212 collapses both pretrained arms to 0.00 in every matrix; all other failures are deadlines, not wrong choices. The task family separates a cue-reading policy from the reactive control (0.00) but did not separate the two memory forms by design.

## Decision

**Protocol passed as a valid, bounded negative result; not a release milestone.** The protocol answered its question for this task family and model, validated the end-to-end machinery (task generator, failure rules, freeze chain, content-bound receipts, CPU-runtime evaluation) and produced no artifact that outside users would run (a 13.0M model on one synthetic task; the corpus is a developer fixture). A public release (`Aistheion v1`) waits for a positive, reproducible mechanism finding or a task / benchmark suite of external use ([lifecycle](../LIFECYCLE.md)).

## Next protocol

`P002` ([scope](../v2/README.md)): first a pre-registered CPU diagnostic on the existing checkpoints of why the latent-prediction objective hurts the first choice (what the pretrained encoder and belief carry at the decision versus the scratch arms), then a task or evaluation redesign that can separate the two memory forms by design, with the minimal effect size frozen from developer variance.

Correction (2026-10-05): earlier wording on this page called the P001 pretraining objective a pixel objective; the registered objective is latent prediction (`latent_sigreg`: action-conditioned next-embedding prediction with SIGReg, no pixel or proprioception target), and the configuration group named `pixel` governs only the behavior-cloning stage. The records were never affected.

Correction (2026-12-27): the interpretation above (left as written) says that seed 1212 collapses both pretrained arms to 0.00 in every matrix and that all other failures are deadlines, not wrong choices. In the version-2 matrix the A10 arm reads 0.07 on seed 1212 ([matrix_20261001.json](../../results/matrix_20261001.json)); it reads 0.00 in the version-3 matrix and on the final set. The result of record lists wrong first choices on the final set for A11 on seeds 1213 (40 of 144 episodes) and 1212 (39) and for A01 on seed 1211 (1); every other non-success is a deadline ([final_access_20261004.json](../../results/final_access_20261004.json), `F_by_run`). The readings, the contrasts and the decision are unchanged.
