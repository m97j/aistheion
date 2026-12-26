# Documentation index

A map of the documents in this directory, grouped by purpose. The [technical report](technical_report.md) gives the consolidated account of protocols P001 to P006; the closure records and unit records are the record and govern where any summary differs.

## Start here

| Document | Contents |
|---|---|
| [technical_report.md](technical_report.md) | Predictive pretraining, memory and run-level variance in a partially observed pushing task |
| [protocols/README.md](protocols/README.md) | Experimental protocols |
| [roadmap.md](roadmap.md) | Aistheion Research Roadmap |
| [project_record.md](project_record.md) | Project record |
| [results/sensorimotor_v1_main_stage_report.md](results/sensorimotor_v1_main_stage_report.md) | Sensorimotor-v1 main stage: report of record |

## Protocols

Each protocol has a scope page, a protocol document and a closure record; P002 and P003 also have a confirmatory design and a freeze. The [protocol index](protocols/README.md) lists status, question and result. Freeze artifacts live beside their protocols (`protocols/v1/freeze/`, `protocols/v2/freeze/`, `protocols/v3/freeze/`).

| Document | Contents |
|---|---|
| [protocols/LIFECYCLE.md](protocols/LIFECYCLE.md) | Protocol and release lifecycle |
| [protocols/v1/CLOSURE.md](protocols/v1/CLOSURE.md) | Closure record: protocol P001 (`sensorimotor-v1`) |
| [protocols/v1/experimental_protocol.md](protocols/v1/experimental_protocol.md) | Experimental protocol v1 |
| [protocols/v1/revisions.md](protocols/v1/revisions.md) | Protocol v1 revision record |
| [protocols/v2/CLOSURE.md](protocols/v2/CLOSURE.md) | Closure record: protocol P002 (`aistheion-p002`) |
| [protocols/v2/README.md](protocols/v2/README.md) | Protocol P002 (`aistheion-p002`, closed 2026-10-10) |
| [protocols/v2/confirmatory_design.md](protocols/v2/confirmatory_design.md) | P002 confirmatory stage: design for the freeze |
| [protocols/v2/experimental_protocol.md](protocols/v2/experimental_protocol.md) | Experimental protocol P002 (`aistheion-p002`), living draft |
| [protocols/v3/CLOSURE.md](protocols/v3/CLOSURE.md) | Closure record: protocol P003 (`aistheion-p003`) |
| [protocols/v3/README.md](protocols/v3/README.md) | Protocol P003 (`aistheion-p003`, opened 2026-10-10, closed 2026-10-14) |
| [protocols/v3/confirmatory_design.md](protocols/v3/confirmatory_design.md) | P003 confirmatory stage: design for the freeze |
| [protocols/v3/experimental_protocol.md](protocols/v3/experimental_protocol.md) | Protocol P003: the visual pooling bottleneck under predictive pretraining |
| [protocols/v4/CLOSURE.md](protocols/v4/CLOSURE.md) | Closure record: protocol P004 (`aistheion-p004`) |
| [protocols/v4/README.md](protocols/v4/README.md) | Protocol P004 (`aistheion-p004`, opened 2026-10-14, closed 2026-10-21) |
| [protocols/v4/experimental_protocol.md](protocols/v4/experimental_protocol.md) | Protocol P004: a reserved cue channel at the visual pool |
| [protocols/v5/CLOSURE.md](protocols/v5/CLOSURE.md) | Closure record: protocol P005 (`aistheion-p005`) |
| [protocols/v5/README.md](protocols/v5/README.md) | Protocol P005 (`aistheion-p005`, opened 2026-10-21, closed 2026-10-29) |
| [protocols/v5/experimental_protocol.md](protocols/v5/experimental_protocol.md) | Protocol P005: the run-level variance of scratch behavior cloning |
| [protocols/v6/CLOSURE.md](protocols/v6/CLOSURE.md) | Closure record: protocol P006 (`aistheion-p006`) |
| [protocols/v6/README.md](protocols/v6/README.md) | Protocol P006 (`aistheion-p006`, opened 2026-11-07, closed 2026-12-15) |
| [protocols/v6/experimental_protocol.md](protocols/v6/experimental_protocol.md) | Protocol P006: capacity and the run-level variance of the recipe of record |

## Unit records

Every executed protocol unit has one JSON record under [`results/`](results/) with its registration, bindings, readings and verification. The pages below list the units of P002 to P006 with links to their records; P001's main stage is linked from the [project record](project_record.md) and the [main-stage report](results/sensorimotor_v1_main_stage_report.md).

| Document | Contents |
|---|---|
| [training/p002_units.md](training/p002_units.md) | Protocol P002: executed units |
| [training/p003_units.md](training/p003_units.md) | Protocol P003: executed units |
| [training/p004_units.md](training/p004_units.md) | Protocol P004: executed units |
| [training/p005_units.md](training/p005_units.md) | Protocol P005: executed units |
| [training/p006_units.md](training/p006_units.md) | Protocol P006: executed units |

## Task, environment and data

| Document | Contents |
|---|---|
| [data.md](data.md) | Data provenance and temporal contract |
| [data/po_cue_first_choice_corpus.md](data/po_cue_first_choice_corpus.md) | Cue first-choice task contract and developer corpus |
| [data/po_families.md](data/po_families.md) | Developer physical-family split manifest |
| [data/public_pretraining_path.md](data/public_pretraining_path.md) | Public data and the independent execution path |
| [evaluation/pusht.md](evaluation/pusht.md) | Pinned PushT execution contract |
| [evaluation/po_contract.md](evaluation/po_contract.md) | Partial-observation task proposal and executable shortcut audit |
| [evaluation/po_manipulation.md](evaluation/po_manipulation.md) | Native manipulation witnesses for the PO task |
| [evaluation/po_shortcuts.md](evaluation/po_shortcuts.md) | Cue-and-clock shortcut control |

## Model, objectives and training

| Document | Contents |
|---|---|
| [architecture.md](architecture.md) | Architecture and implementation status |
| [predictive_objective.md](predictive_objective.md) | Action-conditioned latent pretraining |
| [training.md](training.md) | Training and configuration |
| [checkpointing.md](checkpointing.md) | Checkpoints and experiment tracking |
| [scratch_pipeline_scope.md](scratch_pipeline_scope.md) | Scratch training and pipeline scope |
| [latent_control.md](latent_control.md) | Latent-goal model predictive control |

## P001 main-stage line

The learning line that led to the P001 main stage and its plans.

| Document | Contents |
|---|---|
| [training/public_learning_pilots.md](training/public_learning_pilots.md) | Public-data scratch learning pilots |
| [training/episode_history.md](training/episode_history.md) | Reset-origin learning and developer control |
| [training/main_stage_entry_plan.md](training/main_stage_entry_plan.md) | Main-stage entry plan (draft) |
| [training/main_stage_matrix_plan.md](training/main_stage_matrix_plan.md) | Main-stage matrix plan (registered design for the next unit) |

## P001 development units cited by the records

Development units before the main stage whose documents the public records cite; their records are under `results/`. The other documents and records of that development line are kept in the private workspace; the [project record](project_record.md) summarizes them.

| Document | Contents |
|---|---|
| [training/anchored_h4_dynamics.md](training/anchored_h4_dynamics.md) | Anchored H4 dynamics linkage |
| [training/candidate_response.md](training/candidate_response.md) | Candidate-response and action-selection diagnosis |
| [training/displacement_h4_dynamics.md](training/displacement_h4_dynamics.md) | Displacement-aligned H4 dynamics |
| [training/endpoint_balance.md](training/endpoint_balance.md) | T66: endpoint-balanced H4 learning |
| [training/paired_data_utility.md](training/paired_data_utility.md) | Paired-data utility with a frozen representation |

## Baselines

| Document | Contents |
|---|---|
| [baselines/lewm.md](baselines/lewm.md) | LeWorldModel baseline fidelity |
| [baselines/lewm_checkpoint.md](baselines/lewm_checkpoint.md) | Official LeWM checkpoint evaluation |
| [baselines/lewm_training.md](baselines/lewm_training.md) | Recoverable LeWM training adapter |
| [baselines/lewm_upstream_trainer.md](baselines/lewm_upstream_trainer.md) | Bounded LeWM Lightning trainer execution |

## Remote execution and compute

| Document | Contents |
|---|---|
| [remote_execution.md](remote_execution.md) | Remote source transport and metadata collection |
| [windows_colab.md](windows_colab.md) | Windows client for remote experiments |
| [gpu_validation.md](gpu_validation.md) | GPU engineering validation |
| [gpu_capacity.md](gpu_capacity.md) | Measured single-GPU capacity |
| [scale_profiling.md](scale_profiling.md) | CUDA scale feasibility probes |

## Record integrity and licensing

The public redaction records are [public_record_redactions_20261004.json](results/public_record_redactions_20261004.json) and [public_record_redactions_20261208.json](results/public_record_redactions_20261208.json).

| Document | Contents |
|---|---|
| [record_integrity.md](record_integrity.md) | Record integrity |
| [LICENSE.md](LICENSE.md) | License of the documentation |

## Scope and boundaries

| Document | Contents |
|---|---|
| [integration/environment_boundary.md](integration/environment_boundary.md) | Model learning and executable environments |
| [research_protocol.md](research_protocol.md) | Research protocol |
