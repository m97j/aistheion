# Aistheion

Small perception, prediction and action models trained from scratch, studied under an executable research protocol. Every unit is registered before its outcome, every record cites its sources by content hash, and every protocol ends with a closure record, bounded negative results included.

**Status (2026-12-27).** Six protocols (P001 to P006) are closed. All ran on one partially observed pushing task, and no release has been cut ([lifecycle](docs/protocols/LIFECYCLE.md)).

Where to start:
- the [technical report](docs/technical_report.md), the consolidated account;
- the [protocol index](docs/protocols/README.md), which links every closure record;
- the [roadmap](docs/roadmap.md), the sequence after P006;
- the [documentation index](docs/README.md), which maps every document.

## Findings of record

The task: a transient visual cue names which of two block targets the agent must enter first. The cue disappears before the decision. The closure records govern every line below.

| Protocol | Outcome of record |
|---|---|
| P001 ([closure](docs/protocols/v1/CLOSURE.md)) | A bounded negative result (`main_effects_only`). Latent-prediction pretraining lowered the first-choice rate by 34.7 to 41.0 points on both memory forms; the persistent hybrid belief did not improve over attention history; there was no interaction |
| P002 ([closure](docs/protocols/v2/CLOSURE.md)) | Claim confirmed on a sealed final set. Cue-preserving next-frame pretraining does not improve the cue-conditioned first choice over scratch behavior cloning at matched exposure (`within`), and it costs arrival and route completion |
| P003 ([closure](docs/protocols/v3/CLOSURE.md)) | Confirmatory claim refuted (`hurts`). Explicit block-centroid targets repair the pretrained policy but do not reach the scratch level. The visual pool is a near-uniform mean pool with a capacity contest between the cue, the block code and rendering |
| P004 ([closure](docs/protocols/v4/CLOSURE.md)) | No claim. A reserved cue channel keeps the cue but not the routes. The teacher's sparse routes and the step size are excluded as causes, which leaves run-level variance of scratch behavior cloning |
| P005 ([closure](docs/protocols/v5/CLOSURE.md)) | No claim. The variance is closed-loop sensitivity on a connected loss landscape, not basin selection. Recipe of record: the T117 scratch recipe with developer-loss snapshots and closed-loop developer selection |
| P006 ([closure](docs/protocols/v6/CLOSURE.md)) | No claim. No capacity conclusion at widths 64 to 512. Temporal ensembling of a chunked action head replicated on five new seeds: +0.43 route completion on identical weights at the final snapshot, five of five positive. Training-induced alignment between runs falls with width |

## What exists

- A 13.0M-parameter scratch model. It has a patch-transformer vision encoder, learned-query pooling, an attention or hybrid temporal belief, an action-conditioned latent predictor trained with a SIGReg-regularized latent-prediction objective, and a discretized policy head with a cue register.
  - 12.58M of the parameters belong to a linear next-frame pixel head. Behavior cloning never executes it, and among the protocols' training stages only the pixel-space pretraining objectives of P002 to P004 train it.
  - The policy path at width 64 holds 0.35M parameters.
- A partially observed pushing task family on the pinned PushT simulator, with a frozen generator, split rule and failure rules.
- Training, evaluation, profiling and remote-execution tooling, with content-bound checkpoint receipts.
- 132 test modules.

What does not exist: a trained foundation model, a tuned published baseline, language or post-training pipelines ([scope](docs/scratch_pipeline_scope.md)).

## Names

Aistheion is the project and model-family name. Protocol v1 (2026-09-10 to 2026-10-04) ran under the project's earlier working name. Its identifiers are kept as written because they are hashed or cited by hash: `sensorimotor-v1`, the frozen artifacts, the result records, and the data schema ids such as `sensorimotor.episode.v1`. The Python package, the model class, the remote-execution paths and the current documents use the final name.

## Layout

| Path | Contents |
|---|---|
| `src/aistheion/` | the package: `models/` (the model, objectives, policy heads), `environments/` (the pushing simulator adapter, the partially observed task generator, validators, policy evaluation), `data.py` and `po_manifest.py` (episode and family manifests), `training/`, `diagnostics/`, `remote/` (bundles, checkpoint receipts, runtime clients), `baselines/` |
| `scripts/` | command-line entry points: data intake and corpus construction, training, developer and final evaluation, profiling, remote sessions, idle guard, registration helpers |
| `configs/` | resolved configurations of registered evaluations and training stages |
| `tests/` | pytest suite (`pytest -q`) |
| `docs/technical_report.md` | the consolidated account of P001 to P006 |
| `docs/roadmap.md` | research directions and the sequence of protocols |
| `docs/protocols/` | the experimental protocols, revision record and freeze artifacts |
| `docs/results/` | one JSON record per executed unit (readings, bindings, verification), the main-stage report and the replication package |
| `docs/training/`, `docs/evaluation/`, `docs/data/` | the training line, the evaluation contracts and the data and task contracts behind the records |
| `docs/architecture.md`, `docs/data.md`, `docs/training.md`, `docs/remote_execution.md`, `docs/windows_colab.md` | how the machinery works and how to run it |

## Running

```bash
pip install -e .[test,train]
pytest -q
```

Data and run outputs live outside version control, in the ignored working directory `work/`. The data path documents start from two places: a public PushT intake ([data](docs/data.md)) and the partially observed task corpus ([task contract](docs/data/po_cue_first_choice_corpus.md)). Training and evaluation entry points are described in [training](docs/training.md). Remote sessions and checkpoint receipts are described in [remote execution](docs/remote_execution.md).

## Conventions

- **Registration.** A registration is written before any outcome and never edited afterwards; it states the design, the readings and the decision rule. "Registered" means recorded in the project's own records before outcomes, not filed with an external registry.
- **Amendments and errata.**
  - Pre-outcome changes are amendments, recorded in the unit's result JSON.
  - Post-outcome corrections are errata, recorded in the unit's result JSON.
  - Once a record is sealed, a correction goes in a dated note beside it or in a later record, and the sealed record is left unchanged.
- **Content hashes.** Every record cites its sources by content hash. Checkpoints are bound by their manifest hashes, not by store commits.
- **Developer and final evaluation.** The two are separate. Final-reserved families are generated only at final access and scored once.
- **Public documents.** They carry methods, contracts and results. Machine paths, raw run records and working notes stay in the private workspace.
- **Byte-for-byte storage.**
  - Files are stored byte for byte, and every hash a record gives for a file is over that file's exact bytes.
  - Other recorded hashes are over the content their records name: the hash a data manifest carries, and command and label hashes.
  - Some edits were made to recorded files outside the visible history. Except for file versions older than the history itself, public redaction records cover those edits and reconcile earlier citations of a hash ([record integrity](docs/record_integrity.md)).

Correction (2026-10-05): earlier wording on this page called the P001 pretraining objective a pixel objective. The registered objective is latent prediction (`latent_sigreg`: action-conditioned next-embedding prediction with SIGReg, no pixel or proprioception target). The configuration group named `pixel` governs only the behavior-cloning stage. The records were never affected.

## License

Everything outside `docs/` (code, configurations and this README): MIT ([LICENSE](LICENSE)). Documentation, figures and result records under `docs/`: CC BY 4.0 ([docs/LICENSE.md](docs/LICENSE.md)). Third-party packages, data sets and models keep their own licenses.
