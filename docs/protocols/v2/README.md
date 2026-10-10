# Protocol P002 (`aistheion-p002`, closed 2026-10-10)

Closure record: [CLOSURE.md](CLOSURE.md). Living protocol: [experimental_protocol.md](experimental_protocol.md); confirmatory design: [confirmatory_design.md](confirmatory_design.md). The scoping text below is kept as written at the opening of P002.

P002 is the first protocol registered under the Aistheion name and the second research cycle after P001 (protocol v1, [closure](../v1/CLOSURE.md)). Nothing is frozen here; this page records what P001 hands over and what a P002 registration must settle before its first run. Protocol numbers are independent of release numbers ([lifecycle](../LIFECYCLE.md)); P002 does not imply a release.

## What v1 settled

- A partially observed task family with a frozen generator, a connected-component split rule and registered failure rules ([task contract](../../data/po_cue_first_choice_corpus.md)); a family-invariant index-symbol cue was needed before any policy learned the first choice.
- A behavior-cloning adapter (discretized head, cue register) that learns the task from 600 scripted episodes, and a tuned reactive control that reads the shortcut rule at 0.00.
- A training recipe whose checkpoint is selected by the logged developer loss over three restart cycles; the closed-loop rate tracks that loss.
- The main result: under the latent-prediction objective, pretraining lowers the first-choice rate by 35 to 41 percentage points on both memory forms; the persistent hybrid belief does not improve over attention history; no interaction ([report](../../results/sensorimotor_v1_main_stage_report.md)).

## What a v2 registration must settle first

1. **The predictive objective's alignment.** The v1 reading is a prediction failure in the protocol's own failure table: inspect alignment and objective before scaling. A pre-registered diagnostic should measure, on existing checkpoints and on CPU, what the pretrained encoder and belief carry at the decision (cue separation, policy-head bias) relative to the scratch arms before any new objective is trained.
2. **The task's sensitivity to memory.** Both memory contrasts were negative and seed-dominated; a v2 task or evaluation must be able to separate a working belief from a working attention history by design (longer gaps, more cue conflicts, action-coverage conditions), with the minimal effect size frozen from developer variance.
3. **Seed arrival.** One training seed collapsed both pretrained arms to 0.00 in every v1 matrix; v2 must register how a non-arriving seed is treated (a reported outcome, never a rerun) and whether the seed count rises.
4. **Names and identities.** Data schema ids for new corpora take the `aistheion.<name>.v<n>` form; v1 corpora keep theirs. The protocol identifier is `aistheion-p002`; its documents live under `docs/protocols/v2/` for continuity with the v1 directory.

A v2 draft follows the v1 structure (question, evidence levels, anchors, data and splits, action and evaluation contract, architecture and learning contract, design, metrics and failure criteria, scale and freeze, interfaces) and is written before any registered run.

Correction (2026-10-05): earlier wording on this page called the P001 pretraining objective a pixel objective; the registered objective is latent prediction (`latent_sigreg`: action-conditioned next-embedding prediction with SIGReg, no pixel or proprioception target), and the configuration group named `pixel` governs only the behavior-cloning stage. The records were never affected.
