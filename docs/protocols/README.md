# Experimental protocols

Public scientific contracts for the Aistheion scratch model family. Model code, checkpoints and experimental protocols have separate version identities. A protocol identifier names a study question and its frozen contracts; it is independent of the package version.

| Protocol | Status | Question | Result |
|---|---|---|---|
| [v1](v1/experimental_protocol.md) (`sensorimotor-v1`, draft-2026-09-11.8; freeze [v3](v1/freeze/sensorimotor-v1_freeze_20261001_v3.yaml)) | Closed 2026-10-04 | Predictive learning x persistent belief and closed-loop control under partial observation | `main_effects_only`: [report](../results/sensorimotor_v1_main_stage_report.md), [record](../results/final_access_20261004.json) |
| [P002](v2/README.md) | `aistheion-p002`, closed 2026-10-10 ([closure](v2/CLOSURE.md)) | Claim confirmed on a sealed final set: P16 pretraining does not improve the cue-conditioned first choice over scratch cloning at matched exposure (primary key `within`) and costs arrival and route completion; memory emerges from cloning given data | none (not a release milestone) |
| [P003](v3/README.md) | `aistheion-p003`, open since 2026-10-10 ([protocol](v3/experimental_protocol.md)) | Is the single-query visual pool the locus of the seed-bimodal cue retention and of the route deficit under predictive pretraining, and does a pooling change reverse the pretraining effect | none yet |

Protocols are numbered `P001`, `P002`, ... (v1 = `P001`); public releases (`Aistheion v1`, ...) are milestones of accumulated protocols and are numbered independently; every protocol ends with a closure record ([lifecycle](LIFECYCLE.md); [P001 closure](v1/CLOSURE.md)). No release has been cut yet.

Protocol v1 was conducted under the project's earlier working name; its identifier, frozen artifacts and records keep that name because they are hashed or cited by hash. The [revision record](v1/revisions.md) lists every draft revision, the three freeze versions and the main-stage result.

One repository supports successive protocols and model variants. During development, increment the draft revision and retain a source snapshot with every run. Once frozen, preserve the artifact and its hash; consequential changes require a new amendment or version with a reason and the list of affected runs. A draft protocol is not evidence of completed training or authority to spend resources or publish results; each concrete run has its own evidence gates and resource contract.

Public methods, data contracts and selected results belong in `docs/`; private planning, machine paths, raw run records and working notes remain outside the public scope. The former [research protocol entry point](../research_protocol.md) remains a compatibility link.
