# Protocol v1 revision record

The protocol remains a draft. Revision changes do not retroactively change the
source identity or acceptance criteria of completed engineering runs.

Run manifests retain the exact protocol/source identity used for their execution.
The entries below summarize draft evolution; they do not authorize retroactive
relabeling of results or a new scientific campaign.

## draft-2026-09-11.8

Clarify that a nonblocking PraxWorld dependency does not mean environment
production or verification is unnecessary. Admit public and physically generated
experience into v1 through explicit capability, provenance and cost gates; retain
the existing pinned adapter and intended separate reusable-producer ownership.
Keep state-forced re-rendering distinct from action-transition fidelity and an
executed task scorer distinct from completed post-training. No sibling adoption,
main task distribution, mixture or campaign is frozen. The four-arm RQ is unchanged.

## draft-2026-09-11.7

Record executed CUDA history/precision/recovery qualification, a failed substantive
public-data predictive pilot, and the train-only cue-and-clock shortcut. Keep all
outcomes and source identities separate. Register one exploratory loss-only
variance-floor amendment after contraction; do not relabel it as a source-faithful
LeWM reproduction or a new algorithm. Require task repair and useful predictive
learning before the main matrix. PraxWorld is not a prerequisite. The primary RQ,
four arms, parameter cap and shared-budget boundary remain unchanged.

## Freeze 2026-10-01 (developer matrix)

Main-stage result (2026-10-04): the four-arm matrix under version 3 and its final access are narrated in the [report of record](../../results/sensorimotor_v1_main_stage_report.md) (result [final_access_20261004.json](../../results/final_access_20261004.json), key `main_effects_only`; replication pointers [replication_package_20261004.json](../../results/replication_package_20261004.json)). The protocol text stays draft-2026-09-11.8; the report changes no record.

Version 3 (2026-10-03, after the version-2 matrix and five diagnostic units): [freeze/sensorimotor-v1_freeze_20261001_v3.yaml](freeze/sensorimotor-v1_freeze_20261001_v3.yaml) (identity `09ae1adbfaedf5ae47b0485db50f87330b4e2e900be5c44fb8a6951772309845`; record [freeze_20261001_v3.json](../../results/freeze_20261001_v3.json)) supersedes version 2 on the stage-2 recipe (FE2): stage 2 becomes three cycles of 1,000 updates with the optimizer reset (A at lr 1e-3, B and C at 3e-4) and the run's checkpoint is the cycle end with the lowest logged developer BC loss; the source snapshot adds the offline developer-loss script. The version-2 matrix stands as a record ([matrix_20261001.json](../../results/matrix_20261001.json)) and its final-access record is withdrawn; version 3 reruns the twelve arm x seed runs and the three reactive controls. Every other field is unchanged.

Version 2 (same day, before any matrix run): [freeze/sensorimotor-v1_freeze_20261001_v2.yaml](freeze/sensorimotor-v1_freeze_20261001_v2.yaml) (identity `8c4f81267e0f273c2ff6b910cb26fa8c4c6e301d60c1b98081382e9fa1ca5d0a`; record [freeze_20261001_v2.json](../../results/freeze_20261001_v2.json)) supersedes version 1 on the reactive control's form (FE1: the register off and temporal_layers 0 instead of context_length=1 windows, which needed a relaxed configuration validation) and carries the new source snapshot hash; no run is affected; every other field is unchanged.

The section 9 fields are resolved for the developer matrix in [freeze/sensorimotor-v1_freeze_20261001.yaml](freeze/sensorimotor-v1_freeze_20261001.yaml) (identity `6716f59db0734f06e6cd2d4d8278c992748690e8f63e47455e5ec1ad24d49aad`; record [freeze_20261001.json](../../results/freeze_20261001.json)). The protocol text stays draft-2026-09-11.8; the freeze fixes the task (the index-symbol cue first-choice corpus), the adapter (discretized head, lr 1e-3, running standardization, the standardized cue register), the arms (attention / hybrid x scratch / predictive pretraining), the exposures (N_pre 4,000, N_adapt 1,000), the seeds (1211, 1212, 1213), the precision (fp32, by the registered rule after the bf16 pool-gradient finding and the `fp32_pool_path` agreement run), the primary metric and its provisional 5-point threshold with the final-access rule, the ledger and the budget reservation (300 of the protocol's 1,500 compute units at 8.9 per session hour), and the final-access policy. Outcome-changing edits after this point need a reason, the affected-run list and a new identity.

## draft-2026-09-11.6

Make the public-data/PraxWorld dependency boundary explicit and document the
implemented reset-origin training/evaluation contract. Rectangular cue images,
prefix/padding masks, independent action/proprio normalization, component-wise
developer MSE aggregation and step-zero snapshots support registered learning
pilots. The primary four-arm question is unchanged. No broad multimodal mixture,
main task distribution, strong-baseline result or shared-budget campaign is frozen
by this amendment. See [episode learning](../../training/episode_history.md) and
[public-data execution](../../data/public_pretraining_path.md).

## draft-2026-09-11.5

Add bounded native manipulation witnesses and an explicit common-neutral reset
mode for the PO producer. The original reset renders a requested goal through a
physics step, so a goal-dependent reset can contaminate hidden body dynamics.
The new mode separates common physical initialization from assignment-only task
goal selection. Historical diagnostic and author-evaluator behavior is preserved.

Actual developer runs verify block movement, correct/wrong exclusive first-choice
endings, same-tick deadline precedence and paired/fresh-process replay. Physical
family manifests split connected aliases before cue expansion and bind future
episode records and train-only statistics selection. These engineering gates do
not freeze the scientific PO distribution, establish learned memory or replace
substantive scratch learning and matched strong controls. The primary RQ and four
scratch arms are unchanged. See [manipulation evidence](../../evaluation/po_manipulation.md).

## draft-2026-09-10.4

Clarify the LeWM reference and training gates without changing the primary
predictive-learning by persistent-memory interaction or its four scratch arms.

- Use an immutable official checkpoint for the published-checkpoint evaluation
  reference when loading and evaluator fidelity can be verified.
- Retain training implementation fidelity, substantive scratch learning
  competence, and matched-condition retraining as distinct required gates.
- Make full or convergence-reaching author-training reproduction conditional on
  an explicit training/compute claim, recipe study, seed-variance requirement,
  unavailable compatible weights, or a material discrepancy requiring retraining.
- Split the freeze record into checkpoint evaluation, scratch competence,
  matched-control training, and the author-training reproduction decision.

The preceding revision already stated that its source schedule did not authorize
100 epochs. Its ambiguous "first scientific reproduction ... before adaptation"
wording combined different acceptance conditions. This amendment clarifies the
dependency and allocation decision; it does not discard training reproduction
evidence or qualify short warmup runs as strong baselines. Official-checkpoint
performance cannot establish the causal effect of the research architecture.

The checkpoint loader/evaluator and any new PO transcript checks retain their
own execution records. Neither changes the confirmed status of the scientific
task, model quality, shared compute freeze, or full-pipeline implementation.

## draft-2026-09-10.3

Recorded bounded original trainer/evaluator execution and recoverable wrapper
checks. The scientific campaign, PO validity and useful scratch learning were
still open. These execution records remain separately identified in the
[baseline fidelity document](../../baselines/lewm.md).

## Earlier drafts

`draft-2026-09-10.1` established the public versioned protocol, primary four-arm
interaction, data/information contracts, stage gates and shared-budget freeze
requirements. `draft-2026-09-10.2` recorded subsequent bounded source/data and
GPU evidence while preserving the unfrozen scientific campaign. Neither draft
established a trained strong baseline or validated PO task. Historical run
records keep their own identities instead of inheriting revision .4.
