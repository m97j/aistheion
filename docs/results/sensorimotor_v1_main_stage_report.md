# Sensorimotor-v1 main stage: report of record

Evidence date: 2026-10-04. Protocol [sensorimotor-v1, draft-2026-09-11.8](../protocols/v1/experimental_protocol.md); freeze [version 3](../protocols/v1/freeze/sensorimotor-v1_freeze_20261001_v3.yaml) (identity `09ae1adbfaedf5ae47b0485db50f87330b4e2e900be5c44fb8a6951772309845`). Result of record: [final_access_20261004.json](final_access_20261004.json). Replication pointers: [replication_package_20261004.json](replication_package_20261004.json). This page narrates the main stage from the frozen task to the final access; every number below is copied from a public record named in place, and nothing here relabels a record.

## 1. Question and design

The protocol's primary question asks when action-conditioned predictive representation learning (P) interacts with a persistent hybrid belief (M) to improve closed-loop control under partial observation, under the same permitted history and accounted exposure. The confirmatory design is the four-arm matrix of section 7:

| Arm | Memory | Learning |
|---|---|---|
| A00 | attention history | scratch behavior cloning |
| A10 | attention history | predictive pretraining, then matched behavior cloning |
| A01 | hybrid persistent belief, same allowed history | scratch behavior cloning |
| A11 | hybrid persistent belief | predictive pretraining, then matched behavior cloning |

Readings: predictive effects `S10 - S00` and `S11 - S01`, memory effects `S01 - S00` and `S11 - S10`, interaction `I = S11 - S10 - S01 + S00`, each per training seed and on the arm means. A tuned reactive control (history of one observation, no cue) reads the task's shortcut rule.

**Task.** The index-symbol cue first-choice family ([task contract and corpus](../data/po_cue_first_choice_corpus.md); records [po_cue_first_choice_corpus_20260928.json](po_cue_first_choice_corpus_20260928.json) and [po_cue_index_symbol_corpus_20260930.json](po_cue_index_symbol_corpus_20260930.json)): a pushing scene whose cue panel names which of two known routes is required; the cue is gone by the decision tick (18) on both treatments; the conflict treatment shows a different cue first and requires the last cue to win. Score S = the required-target first-choice rate under the full-history intervention, macro-averaged over the two treatments (retained, conflict), on paired episodes with identical native initializations across arms; chance 0.50. Developer corpus: 198 families, 792 episodes, 600 train / 192 developer (48 developer components x 2 treatments x 2 sides). The 48 final-reserved centers (root 360928) stayed physically ungenerated until final access.

**Model and exposure (freeze v3).** 13.0M unique parameters (13,016,110 attention arms, 13,016,694 hybrid arms), fp32, discretized policy head (21 bins), standardized cue register, latent-prediction objective (action-conditioned next-embedding prediction with SIGReg regularization; no pixel or proprioception target; the untrained pixel head is retained) in the P = 1 stage. Seeds 1211 / 1212 / 1213. Exposure per run 7,000 updates x 8 windows of 224 observations: P = 1 arms 4,000 predictive updates then three behavior-cloning cycles of 1,000 updates (A at peak learning rate 1e-3, B and C at 3e-4, the optimizer reset and the cosine schedule restarted at every boundary); P = 0 arms behavior cloning throughout with the same boundaries and the same window sampling. Each run's checkpoint is the cycle end with the lowest logged developer behavior-cloning loss (no first-choice rate is read for that choice).

**Threshold and final access.** The practical effect threshold is frozen before final access as the larger of 5 percentage points and twice the developer seed spread of the best-reading arm; every arm x seed checkpoint is evaluated once on the final set, with no tuning afterwards.

## 2. The road to the matrix

The [entry plan](../training/main_stage_entry_plan.md) lists every executable unit with its record. In brief:

| Step | Date | Record | Outcome |
|---|---|---|---|
| Task contract freeze and developer corpus | 2026-09-28 | [po_cue_first_choice_corpus_20260928.json](po_cue_first_choice_corpus_20260928.json) | 198 / 240 families collected; failure rules registered |
| Behavior-cloning adapter selection, exposure step, decision-tick weight | 2026-09-28 to 09-29 | [po_bc_adapter_selection_20260928.json](po_bc_adapter_selection_20260928.json), [po_bc_exposure_step_20260929.json](po_bc_exposure_step_20260929.json), [po_bc_decision_tick_weight_20260929.json](po_bc_decision_tick_weight_20260929.json) | `not_learnable` three times: the first free command hedged between the two routes |
| Cue availability probe | 2026-09-30 | [cue_availability_probe_20260930.json](cue_availability_probe_20260930.json) | `vision_path_blind`: the pooled visual feature was near-constant across cues and scenes |
| Visual-path changes (fold, running standardization), retention terms, cue register | 2026-09-30 | [po_bc_vision_fold_20260930.json](po_bc_vision_fold_20260930.json), [po_bc_vision_running_20260930.json](po_bc_vision_running_20260930.json) | the cue reached the decision but no cue-conditioned choice was learned; the model line stopped |
| Task amendment A3: the family-invariant index-symbol cue | 2026-09-30 | [po_cue_index_symbol_corpus_20260930.json](po_cue_index_symbol_corpus_20260930.json) | corpus regenerated on the same families and split; both CPU gates passed |
| Adapter selection on the amended corpus; reveal form; learned reveal control | 2026-10-01 | [po_bc_adapter_selection_sym_20261001.json](po_bc_adapter_selection_sym_20261001.json), [po_bc_reveal_form_20261001.json](po_bc_reveal_form_20261001.json), [po_bc_reveal_control_20261001.json](po_bc_reveal_control_20261001.json) | discretized head, lr 1e-3, register: full-history rate 0.81; reactive 0.00; the learned reveal control 0.99; `adapter_selected_viable` |
| Profiling (section 9, items 1 to 5) and precision | 2026-10-01 | [profiling_20261001.json](profiling_20261001.json), [precision_agreement_20261001.json](precision_agreement_20261001.json) | recovery exact; a bf16 gradient blow-up located in the learned-query pool; the matrix runs in fp32 |
| Freeze v1, v2 | 2026-10-01 | [freeze_20261001.json](freeze_20261001.json), [freeze_20261001_v2.json](freeze_20261001_v2.json) | v2 (FE1) fixes the reactive control's operational form before any matrix run |
| Matrix under freeze v2 | 2026-10-01 to 10-02 | [matrix_20261001.json](matrix_20261001.json) | `matrix_admitted`; seed spread 0.26 made the threshold 51.9 points |
| Snapshot stability, warm restart, dense developer loss, lower learning rate, second cycle | 2026-10-02 to 10-03 | [snapshot_stability_20261002.json](snapshot_stability_20261002.json), [warm_restart_20261002.json](warm_restart_20261002.json), [dense_dev_loss_selection_20261002.json](dense_dev_loss_selection_20261002.json), [stage2_learning_rate_20261002.json](stage2_learning_rate_20261002.json), [stage2_second_cycle_20261003.json](stage2_second_cycle_20261003.json) | the closed-loop rate tracks the logged developer loss; restart cycles at 3e-4 rescue near seeds; the dev-loss argmin selects the best snapshot |
| Freeze v3 and the matrix rerun | 2026-10-03 to 10-04 | [freeze_20261001_v3.json](freeze_20261001_v3.json), [matrix_v3_20261003.json](matrix_v3_20261003.json) | `matrix_admitted`; seed spread 0.12; threshold 24.6 points |
| Final access | 2026-10-04 | [final_access_20261004.json](final_access_20261004.json) | `main_effects_only` |

### Why three freeze versions

Version 1 (identity `6716f59d...`) resolved every section 9 field on 2026-10-01. Version 2 (`8c4f8126...`, same day, FE1) changed only the reactive control's operational form (no temporal layers instead of a one-observation context) and the source hash, before any matrix run. Version 3 (`09ae1adb...`, 2026-10-03, FE2) changed the stage-2 recipe after the version-2 matrix and five diagnostic units: a single 1,000-update cycle at 1e-3 left arrival at a usable checkpoint to seed chance (between-seed spread 0.26, every contrast unreadable, threshold 51.9 points), while the diagnostics showed that the closed-loop rate is monotone in the logged developer loss (six run ends, Spearman -1.0), that restart cycles at 3e-4 rescue runs whose loss is near the arrival band, and that the logged developer loss selects the best snapshot (4 of 4). Version 3 therefore uses three cycles as a sampler and the loss as the checkpoint rule. Arms, model, corpus, seeds, precision, metric and final-access policy are unchanged; the version-2 matrix record stands as recorded.

## 3. Developer matrices

Developer S on the 192 developer episodes (seed 1211 / 1212 / 1213; mean, population sd):

| Arm | v2 matrix (single cycle) | v3 matrix (three cycles, loss-selected checkpoint) |
|---|---|---|
| A00 | 0.943 / 0.313 / 0.698 (0.651, 0.259) | 0.938 / 0.714 / 1.000 (0.884, 0.123) |
| A10 | 0.000 / 0.073 / 0.516 (0.196, 0.228) | 0.875 / 0.000 / 0.552 (0.476, 0.361) |
| A01 | 0.891 / 0.000 / 0.000 (0.297, 0.420) | 0.469 / 0.844 / 0.927 (0.747, 0.199) |
| A11 | 0.182 / 0.000 / 0.000 (0.061, 0.086) | 0.828 / 0.000 / 0.255 (0.361, 0.346) |
| reactive | 0 / 0 / 0 | 0 / 0 / 0 |

Contrasts on the means (percentage points): v2 predictive -45.5 and -23.6, memory -35.4 and -13.5, interaction +21.9 against a threshold of 51.9; v3 predictive -40.8 and -38.6, memory -13.7 and -11.5, interaction +2.3 against 24.6. Under v3 every best seed passes the developer rules (viable at 0.81 to 1.00 on the retained treatment, current-only 0.00, reset-at-decision at most 0.05). Compute: v2 7.06 session hours (62.9 compute units), v3 9.42 hours (83.8 units).

## 4. Final access

The 48 final-reserved centers were constructed, validated twice (the second in a fresh process) and collected with the registered generator on three CPU runtimes independently; the three constructions produced identical family and episode manifests. 36 families passed the registered construction rules (12 failed with "candidate initial state changed during native reset"), giving 144 episodes (2 treatments x 2 sides). Every selected checkpoint of the v3 matrix and the three reactive controls were evaluated once on that corpus (`--split train --allow-foreign-corpus`; the final components carry the train label by the frozen manifest builder's constraint and nothing trained on them).

Final F (seed 1211 / 1212 / 1213; mean, sd), with the developer mean alongside:

| Arm | 1211 | 1212 | 1213 | final mean (sd) | developer mean |
|---|---:|---:|---:|---:|---:|
| A00 | 0.958 | 0.806 | 1.000 | 0.921 (0.084) | 0.884 |
| A10 | 0.938 | 0.000 | 0.597 | 0.512 (0.388) | 0.476 |
| A01 | 0.417 | 0.764 | 0.896 | 0.692 (0.202) | 0.747 |
| A11 | 0.757 | 0.000 | 0.278 | 0.345 (0.313) | 0.361 |
| reactive | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

| Contrast | per seed (1211 / 1212 / 1213) | on the means | beyond 24.6 points | sign on two seeds | developer |
|---|---|---:|---|---|---:|
| predictive S10 - S00 | -0.021 / -0.806 / -0.403 | -41.0 pp | yes | yes | -40.8 |
| predictive S11 - S01 | +0.340 / -0.764 / -0.618 | -34.7 pp | yes | yes | -38.6 |
| memory S01 - S00 | -0.542 / -0.042 / -0.104 | -22.9 pp | no | yes | -13.7 |
| memory S11 - S10 | -0.181 / 0.000 / -0.319 | -16.7 pp | no | yes | -11.5 |
| interaction I | +0.361 / +0.042 / -0.215 | +6.2 pp | no | yes | +2.3 |

Decision by the predeclared rule: **`main_effects_only`**. Every contrast carries the developer sign. Failures are deadlines except for A01 seed 1211 (1 wrong first choice), A11 seed 1212 (39) and A11 seed 1213 (40). The reactive controls read 0.00 on the final set (no shortcut).

**Reading.** Within this freeze, predictive pretraining under the latent-prediction objective lowers the first-choice rate by 35 to 41 points on both memory forms; the persistent hybrid belief does not improve over the attention history (the memory contrasts are negative and within the threshold, with the seed spread of the pretrained arms dominating); the interaction is within the threshold. In the protocol's failure table this is a prediction failure ("worse than persistence or action-insensitive prediction; inspect alignment / objective before scaling") together with a null memory effect against the tuned control within the tested conditions. The matrix is admitted as a developer and final result; it does not support a predictive-learning or persistent-memory benefit for this task family and model.

## 5. Amendments, errata and interruptions on the way to the result

All registered before the affected outcomes unless marked as post-outcome; none changes a predeclared reading.

- Task amendment A3 (index-symbol cue, 2026-09-30) and the reveal control's amended form A4 and learned form (2026-10-01): recorded in the corpus and adapter-selection records above.
- Freeze FE1 (v2) and FE2 (v3): section 2.
- Final access, pre-outcome amendments: the collector's contract comparison refused every new collection (fixed in public code with a regression test); the evaluator refused a corpus the checkpoint was not trained on, so the registered final set needed an explicit `--allow-foreign-corpus` request (it skips only the training-corpus identity check, keeps the checkpoint's training moments, records both dataset hashes and still refuses a test split); the checkpoint store's history was squashed under the storage policy, so snapshots are fetched at the head and bound by content (receipt manifest hash plus payload hashes) instead of by commit id.
- Final access, post-outcome addendum: the host entered standby for 82 minutes during the evaluation sessions; the sessions' idle guards released them on resume while the per-target loop was still running, after every full report had been uploaded to the store. The readings are taken from those 15 reports, bound by content (final corpus hashes, foreign-corpus record, checkpoint config hash against the registration and the snapshot manifest, evaluator hash). The guard now excludes suspension gaps from idle time and releases only on a successful heartbeat read. The evaluator's report placed the foreign-corpus record inside the episode bindings and reported its normalization flag as recomputed; the code now surfaces the record at the top level and sets the flag from it (the reports of record carry the earlier form).
- Earlier interruptions recorded in the diagnostic records: a training host session vanished before collection (the ledger reconstructed from the store's checkpoints), and a local disk filled during the v2 matrix evaluations.

## 6. Boundaries

- One task family (translated upright-T pushes with a cue panel), one simulator backend, one 13.0M configuration, three training seeds per arm, 36 final families: a bounded claim with descriptive seed uncertainty; no cross-domain or real-robot statement.
- The developer-tuned policy adapter (discretized head, lr 1e-3, register) was selected on scratch attention arms; the pretrained arms inherit it unchanged by design (section 7). The pixel predictive objective is the one frozen; other objectives are untested here.
- Seed 1212 collapses both pretrained arms to 0.00 under v2 and v3 and on the final set; the v3 recipe rescued the scratch arms' weak seeds but not these.
- The final components carry the train split label by the frozen manifest builder's constraint; they were generated, validated and scored only at final access and nothing trained on them.
- The equal-exposure estimand holds (every arm 56,000 windows); parameter, FLOP and wall-time matching were not simultaneous (the predictive step costs 0.172 s against 0.145 s).
- Compute at the provider's rate: about 275 of the protocol's 1,500 compute units through final access; final construction and evaluation ran on CPU runtimes.

## 7. Replication

[replication_package_20261004.json](replication_package_20261004.json) lists, with content hashes, the final corpus archive and its construction / validation reports, the 15 evaluated snapshots (manifest and config hashes), the 15 final evaluation reports, the developer corpus identity, the source bundle and evaluator hashes, the evaluation command and the reading formulas with the expected per-run values. Artifacts live on a private checkpoint store (access on request); every download is to be bound by content, not by commit id.

Correction (2026-10-05): earlier wording on this page called the P001 pretraining objective a pixel objective; the registered objective is latent prediction (`latent_sigreg`: action-conditioned next-embedding prediction with SIGReg, no pixel or proprioception target), and the configuration group named `pixel` governs only the behavior-cloning stage. The records were never affected.
