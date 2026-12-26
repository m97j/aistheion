# Protocol and release lifecycle

Adopted 2026-10-04, after the close of protocol v1. The rule separates three things that the project had so far tied together: how research is executed and recorded (protocols), how artifacts are published (releases), and when a scientific claim is written up (papers).

## Three axes, numbered independently

| Axis | Unit | Identifier | Cadence |
|---|---|---|---|
| Research execution | protocol | `P001`, `P002`, ... (v1 = `P001`, recorded identifier `sensorimotor-v1`) | one per research cycle; frequent |
| Public release | milestone | `Aistheion v1`, `v2`, ... | when accumulated protocols form a coherent, stable artifact worth handing to outside readers |
| Scientific publication | paper / preprint | by claim | only when a coherent, novel claim is supported, usually by several protocols |

Protocol numbers never imply a release and release numbers never imply a protocol. A release manifest lists the protocols it consolidates (`included_protocols`), the models, datasets and evaluations it ships, and what it supersedes. Model, dataset and benchmark versions are their own namespaces, bound together by the release manifest.

## What every protocol produces

1. **Protocol document** before any registered run: question, hypotheses, data and task contracts, design, readings and decision rules, budget, gates. Exploratory work inside the protocol iterates freely but is recorded (unit records with registration, readings, errata).
2. **Freeze** before the confirmatory stage only: the frozen artifact fixes task, model, exposure, seeds, metric, threshold rule and final-access policy under an immutable identity (the v1 freeze chain is the model).
3. **Closure record** at the end (`docs/protocols/<id>/CLOSURE.md`): objective, frozen hypothesis, planned versus actual procedure, deviations, artifacts with hashes, results, interpretation, failure analysis, decision (pass / fail / inconclusive), and the next protocol. One to three pages; the detailed records stay in `docs/results/`.

A closure record is not a technical report. It is the audit and provenance record that later reports aggregate.

## What a release produces

A release is cut when the accumulated protocols give at least one of: a reproducible positive mechanism finding of external interest, a task family / benchmark with baselines that others can use, or a trained artifact worth using. It ships, together and under one version:

- technical report (the consolidated account; the v1 main-stage report is a protocol-level precursor),
- model card(s) and dataset card(s) for every published weight set and corpus,
- release notes against the previous release,
- reproduction package (code tag, configs, hashes, commands, expected values),
- the public artifacts themselves on the public stores; internal checkpoints stay in the private store.

Public artifacts are append-only: a superseded release is marked superseded or deprecated, never rewritten under the same version.

## What a paper requires

A coherent claim with a mechanism or phenomenon of general interest, supported across protocols, with the confirmatory stage preregistered (frozen) and a sealed final set. Negative results are legitimate papers only when the design excludes the easy explanations and the claim is bounded honestly.

## Reporting levels, in one line

Every run is logged; every protocol gets a protocol document and a closure record; every milestone gets a technical report and an artifact release; every novel coherent claim gets a paper.

## Application to the current state

- `P001` (protocol v1) is closed with [its closure record](v1/CLOSURE.md); its protocol-level report of record is [sensorimotor_v1_main_stage_report.md](../results/sensorimotor_v1_main_stage_report.md).
- No release has been cut. The repository, its records and the private store are the protocol archive; `Aistheion v1` will be the first milestone release, cut when the criteria above are met. The [technical report](../technical_report.md) of 2026-12-27 is the consolidated account of P001 to P006 within the protocol archive, not a release's technical report.
- `P002` ([closure](v2/CLOSURE.md)), `P003` ([closure](v3/CLOSURE.md)), `P004` ([closure](v4/CLOSURE.md), no claim), `P005` ([closure](v5/CLOSURE.md), no claim) and `P006` ([closure](v6/CLOSURE.md), no claim; ensemble mechanism replicated) are closed.
