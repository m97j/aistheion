# Aistheion

Scratch models for perception, world prediction and action, with an executable research protocol around them.

Aistheion is the project and model-family name. Protocol v1 (2026-09-10 to 2026-10-04) ran under the project's earlier working name; its identifiers (`sensorimotor-v1`, the frozen artifacts, the result records and the data schema ids such as `sensorimotor.episode.v1`) are kept as written because they are hashed or cited by hash. The Python package, the model class, the remote-execution paths and the current documents use the final name.

## Status (2026-12-15)

Protocol P002 is closed with its claim confirmed on a sealed final set (`within` on the primary endpoint, the pretrained arm behind on arrival and route completion; [closure](docs/protocols/v2/CLOSURE.md)). Protocol v1 is closed with a result of record: the four-arm matrix (predictive pretraining x persistent belief) under freeze version 3 and its final access read `main_effects_only` on the frozen task family. Predictive pretraining on the latent-prediction objective lowered the first-choice rate by 35 to 41 percentage points on both memory forms; the persistent hybrid belief did not improve over attention history; no interaction. See the [main-stage report](docs/results/sensorimotor_v1_main_stage_report.md), the [result record](docs/results/final_access_20261004.json) and the [replication package](docs/results/replication_package_20261004.json). The [project record](docs/project_record.md) narrates P001's development from the first pilots to the main-stage report, and the [P001 closure record](docs/protocols/v1/CLOSURE.md) states the decision: a valid, bounded negative result that validates the machinery, not a release milestone. Protocols and public releases are numbered independently ([lifecycle](docs/protocols/LIFECYCLE.md)); no release has been cut. Protocols P003 to P006 are closed as well ([P006 closure](docs/protocols/v6/CLOSURE.md)): P006's units U1 to U3 are recorded (U2's convergence readings included), U4 was registered before outcomes and not run, no capacity conclusion is drawn, and the temporal-ensemble mechanism replicated on five new seeds. The [protocol index](docs/protocols/README.md) lists each protocol with its status and links every closure record; the [roadmap](docs/roadmap.md) gives each protocol's question, its outcome of record and the sequence after P006.

What exists: a 13.0M-parameter scratch model (vision encoder, learned-query pooling, attention or hybrid temporal belief, action-conditioned latent predictor trained with a SIGReg-regularized latent-prediction objective, discretized policy head with a cue register; 12.58M of the parameters belong to a linear next-frame pixel head that behavior cloning never executes and that, among the protocols' training stages, only the pixel-space pretraining objectives of P002 to P004 train; the policy path at width 64 holds 0.35M); a partially observed pushing task family with a frozen generator, split rule and failure rules; training, evaluation, profiling and remote-execution tooling with content-bound checkpoint receipts; 132 test modules. What does not exist: a trained foundation model, a tuned published baseline, language or post-training pipelines ([scope](docs/scratch_pipeline_scope.md)).

## Layout

| Path | Contents |
|---|---|
| `src/aistheion/` | the package: `models/` (the model, objectives, policy heads), `environments/` (the pushing simulator adapter, the partially observed task generator, validators, policy evaluation), `data.py` and `po_manifest.py` (episode and family manifests), `training/`, `diagnostics/`, `remote/` (bundles, checkpoint receipts, runtime clients), `baselines/` |
| `scripts/` | command-line entry points: data intake and corpus construction, training, developer and final evaluation, profiling, remote sessions, idle guard, registration helpers |
| `configs/` | resolved configurations of registered evaluations and training stages |
| `tests/` | pytest suite (`pytest -q`) |
| `docs/roadmap.md` | research directions and the sequence of protocols |
| `docs/protocols/` | the experimental protocols, revision record and freeze artifacts |
| `docs/results/` | one JSON record per executed unit (readings, bindings, verification), the main-stage report and the replication package |
| `docs/training/`, `docs/evaluation/`, `docs/data/` | the training line, the evaluation contracts and the data / task contracts behind the records |
| `docs/architecture.md`, `docs/data.md`, `docs/training.md`, `docs/remote_execution.md`, `docs/windows_colab.md` | how the machinery works and how to run it |

## Running

```bash
pip install -e .[test,train]
pytest -q
```

Data lives outside the repository (the documented local workspace is `work/`, which is ignored). The data path documents start from a public PushT intake ([data](docs/data.md)) and the partially observed task corpus ([task contract](docs/data/po_cue_first_choice_corpus.md)). Training and evaluation entry points are described in [training](docs/training.md); remote sessions and checkpoint receipts in [remote execution](docs/remote_execution.md).

## Conventions

- A registration (design, readings, decision rule) is written before any outcome and never edited afterwards; pre-outcome changes are amendments, recorded in the unit's result JSON; post-outcome corrections are errata, recorded in the unit's result JSON or, once a record is sealed, as dated correction notes beside it or in a later record, the sealed record left unchanged.
- Every record cites its sources by content hash; checkpoints are bound by their manifest hashes, not by store commits.
- Developer and final evaluations are separate; final-reserved families are generated only at final access and scored once.
- Public documents carry methods, contracts and results; machine paths, raw run records and working notes stay in the private workspace.
- Files are stored byte-for-byte; every hash a record gives for a file is over that file's exact bytes, and other recorded hashes (the hash a data manifest carries, command and label hashes) are over the content their records name; edits to recorded files made outside the visible history, other than file versions older than the history itself, are covered by public redaction records that reconcile earlier citations of a hash ([record integrity](docs/record_integrity.md)).

Correction (2026-10-05): earlier wording on this page called the P001 pretraining objective a pixel objective; the registered objective is latent prediction (`latent_sigreg`: action-conditioned next-embedding prediction with SIGReg, no pixel or proprioception target), and the configuration group named `pixel` governs only the behavior-cloning stage. The records were never affected.

## License

Everything outside `docs/` (code, configurations and this README): MIT ([LICENSE](LICENSE)). Documentation, figures and result records under `docs/`: CC BY 4.0 ([docs/LICENSE.md](docs/LICENSE.md)). Third-party packages, data sets and models keep their own licenses.
