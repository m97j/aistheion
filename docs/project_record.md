# Project record

A dated account of what was done in this repository from its first executable version to the close of protocol v1, written for readers of the public documents. Every phase points to the records that carry its evidence; the records, not this page, are the source of any number. Working notes, machine paths and raw run logs stay in the private workspace, as do the unit documents and records of the development line before the main stage (2026-09-11 to 2026-09-28) that no protocol claim rests on; this page names them without links. Protocols P002 to P006 are recorded in their closure records ([protocol index](protocols/README.md)); the [technical report](technical_report.md) gives the consolidated account of P001 to P006.

## 1. Scaffold, anchors and public data (2026-09-10 to 2026-09-11)

- The repository was set up as one family of scratch sensorimotor models with versioned protocols ([protocols](protocols/README.md)); the v1 question (predictive learning x persistent belief under partial observation) and its four-arm design were written as draft-2026-09-10.1 and revised through .4 ([revision record](protocols/v1/revisions.md)).
- A published world-model baseline was taken as the fidelity anchor: its checkpoint loader and evaluator were executed and recorded separately from any training claim ([baseline fidelity](baselines/lewm.md), [checkpoint](baselines/lewm_checkpoint.md), [upstream trainer](baselines/lewm_upstream_trainer.md); [lewm_reference_20260910.json](results/lewm_reference_20260910.json)).
- Public PushT demonstrations were imported into the repository's episode format with provenance fingerprints ([data](data.md), [public pretraining path](data/public_pretraining_path.md)); the GPU runtime, checkpoint receipts, precision and resume behaviour were qualified on the provider's hardware ([GPU validation](gpu_validation.md), [checkpointing](checkpointing.md)).
- The partially observed task producer and its action / evaluation contract were implemented and audited ([PO contract](evaluation/po_contract.md), [manipulation witnesses](evaluation/po_manipulation.md), [shortcuts](evaluation/po_shortcuts.md)); a train-only cue-and-clock shortcut was found and the task repair was made a gate before any main matrix (revision .7).

## 2. Predictive pretraining pilots and representation diagnostics (2026-09-11 to 2026-09-16)

- The first substantive predictive pilot on public data failed learning competence (representation contraction); one exploratory variance-floor amendment was registered and restored variance without qualifying useful dynamics ([public learning pilots](training/public_learning_pilots.md); the `public_learning_*` records of 2026-09-11 to 09-13).
- A line of single-treatment pilots and fixed diagnostics then asked what the latent carried and whether it supported control: latent information and readout probes, render-and-locate decodability, block and contact dynamics, candidate-response and common-descent tests, matched-history controls (single-treatment pilots, [latent control](latent_control.md), latent information diagnostics; records of 2026-09-12 to 09-15).
- A learning-gate review consolidated the evidence and proposed one bounded matched comparison instead of further step-size searches (learning gate review, 2026-09-14); the task-admission design and the early-interception contract defined how a task family would be admitted (task admission, early interception, 2026-09-14 to 09-16).

## 3. Block goals, factored latents and the planner (2026-09-17 to 2026-09-28)

- Block-centroid heads made the block path action-conditioned for the first time; a counterfactual action-contrast term was tried at three strengths and found inert, divergent or degrading (native block replay; `public_learning_blockpos`, `blockpar`, `accontrast*`, `accsphere` records).
- A factored latent partition with equal weighting became the base recipe; add-ons cost the planner and a via-head variant was unsatisfiable yet best on the agent side; a seed replicate showed the planner reading replicates while readouts swing with the seed (`public_learning_partition*`, `block_via_head*` records, 2026-09-23 to 09-28).
- Planning on the belief-path heads met the position-goal usefulness criterion ([head_space_planner_20260928.json](results/head_space_planner_20260928.json)); the block goal proved planner-bound and reach-limited, and the chained block-goal evaluation met the developer criterion by the letter with a one-unit effect (block_reach_20260928.json, chained_block_goal_20260928.json), which fixed the lesson that confirmatory criteria need a minimal effect size.

## 4. The task freeze and the policy adapter (2026-09-28 to 2026-10-01)

- The cue first-choice family was frozen with its generator, split rule and failure rules; the developer corpus was collected ([task contract](data/po_cue_first_choice_corpus.md), [po_cue_first_choice_corpus_20260928.json](results/po_cue_first_choice_corpus_20260928.json)).
- Three behavior-cloning units found the first choice not learnable (the first free command hedged between the routes); a probe located the cause on the visual path (a pooled feature near-constant across cues); two visual-path changes and three CPU pre-reads of retention terms and a cue register did not produce a cue-conditioned choice ([entry plan](training/main_stage_entry_plan.md) rows of 2026-09-28 to 09-30).
- Task amendment A3 made the cue a family-invariant index symbol; the corpus was regenerated on the same families and split and the first choice became learnable ([po_cue_index_symbol_corpus_20260930.json](results/po_cue_index_symbol_corpus_20260930.json)). The adapter selection, the reveal control's amended form and a learned reveal control admitted the adapter under the developer rules ([po_bc_adapter_selection_sym_20261001.json](results/po_bc_adapter_selection_sym_20261001.json), [po_bc_reveal_control_20261001.json](results/po_bc_reveal_control_20261001.json)).
- Real-host profiling and a precision study fixed fp32 for the matrix after a bf16 gradient blow-up was located in the learned-query pool ([profiling_20261001.json](results/profiling_20261001.json), [precision_agreement_20261001.json](results/precision_agreement_20261001.json)); the freeze artifact resolved every section 9 field ([freeze_20261001.json](results/freeze_20261001.json), [unique_job_ledger_20261001.json](results/unique_job_ledger_20261001.json)).

## 5. The matrices and the final access (2026-10-01 to 2026-10-04)

- The four-arm matrix under freeze v2 was admitted but unreadable: a between-seed spread of 0.26 put the threshold at 51.9 points ([matrix_20261001.json](results/matrix_20261001.json)).
- Five diagnostic units established that the closed-loop rate tracks the logged developer loss, that restart cycles at a lower learning rate rescue near seeds, and that the loss selects the best snapshot ([snapshot_stability_20261002.json](results/snapshot_stability_20261002.json) to [stage2_second_cycle_20261003.json](results/stage2_second_cycle_20261003.json)); freeze v3 adopted three cycles with the loss as the checkpoint rule ([freeze_20261001_v3.json](results/freeze_20261001_v3.json)).
- The matrix rerun under v3 was admitted with a spread of 0.12 and a threshold of 24.6 points ([matrix_v3_20261003.json](results/matrix_v3_20261003.json)); the final access on the final-reserved centers read `main_effects_only` ([final_access_20261004.json](results/final_access_20261004.json)). The [main-stage report](results/sensorimotor_v1_main_stage_report.md) narrates the design, the chain, the result, its amendments and boundaries; the [replication package](results/replication_package_20261004.json) lists the artifacts by hash.

## 6. Housekeeping at the close of v1 (2026-10-04)

- The private checkpoint store was reduced to the artifacts that public records name by path, and its history squashed; receipts are bound by content (manifest hashes), not by store commits.
- The machinery took the project's final name (package `aistheion`, model class `AistheionModel`, remote paths); v1 identifiers, frozen artifacts, records and data schema ids keep their recorded names.
- Account identifiers and private workspace paths were removed from the public records where they had leaked, with the hashes before and after each edit listed in [public_record_redactions_20261004.json](results/public_record_redactions_20261004.json); a working note was withdrawn from the public scope.
- Compute at the provider's rate through the final access: about 275 of the 1,500 compute units assigned to protocol v1; final construction and evaluation ran on CPU runtimes.

## What the record does not contain

No trained foundation model, no tuned published baseline, no language or post-training pipeline, no cross-domain or real-robot claim. Every positive developer reading above is bounded by its record's boundaries section; the one confirmatory result is the v1 matrix and its final access.
