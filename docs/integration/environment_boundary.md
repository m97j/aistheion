# Model learning and executable environments

Decision date: 2026-09-11. Status: **model-side integration policy; no sibling implementation or contract adoption implied**.

Protocol v1 may combine public data with physically executed simulation data,
closed-loop evaluation and a later qualified policy-improvement stage. It is not
restricted to public offline datasets. A separate environment project is useful
for reusable task distributions, collection and verification; completing a broad
framework is not a prerequisite for the current model diagnostics.

## What exists today

The repository uses the existing `stable-worldmodel==0.0.6` PushT environment
and its Pymunk physics. The [pinned adapter](../evaluation/pusht.md) implements
actor/evaluator separation, action timing, reset, termination and trace handling.
Additional local code provides timed visual cues, exclusive first-choice scoring,
physical witnesses, episode collection and learned-policy/shortcut evaluation.
This is a narrow, physically executed two-dimensional diagnostic environment
path. It is not a newly developed physics engine, general robotics simulator,
completed environment platform or universal verifier.

The [learning pilots](../training/public_learning_pilots.md) used public PushT
episodes. The separate [PO collector](../data/po_families.md) already generated
new trajectories by executing actions in the native engine. Public learning and
simulation-based evaluation therefore coexist in the current workflow. Their
action/proprioception contracts differ and do not establish model transfer just
because both are called PushT.

The current first-choice scorer is an executable task evaluator. Its existence
does not mean RL or other policy-improvement post-training has been implemented.
The [pipeline scope](../scratch_pipeline_scope.md) retains that distinction.

## Why public and generated experience have different roles

Public data can provide appearance, task, behavior and embodiment coverage that
one small simulator setup cannot cheaply reproduce. Open X-Embodiment combines
data from multiple robots and institutions; it is evidence that useful public
robot data exists, not that every subset has interchangeable controls, licensing
or labels. [Original paper](https://arxiv.org/abs/2310.08864)

Simulation supplies targeted experience: repeatable initial conditions,
controlled observation gaps, action coverage, failures, interventions and
on-policy rollouts. Its useful contribution is specified coverage and
controllability. Generating millions of frames from two scripted routes does
not provide equivalent diversity or cure an objective defect. The measured
representation contraction in the first pilot is not evidence that public data
as a category is inadequate.

Before mixing data, audit executed versus requested/relabelled actions, control
units and timing, view synchronization, terminal observations, collection-policy
privilege and family-level leakage. Choose mixture weights from the research
question and measured coverage; do not automatically concatenate every candidate.
Simulator-rendered instruction templates also do not replace the language data
needed for broad VLM/MLLM competence.

## Ownership and repository boundary

The intended division is:

| Owner | Responsibility |
|---|---|
| This model repository | Tokenization, perception, fusion, belief, learned dynamics, generation/action heads, objectives, training, checkpoints and model-side evaluation analysis |
| PraxWorld, once implemented and adopted | Reusable native/learned backend adapters, task distributions, sensing/control/reset semantics, experience production, execution traces and versioned environment verifiers |
| Separate pretrained-base research | Its own post-training methods, models and experiments; may consume the same accepted environment interface |

A common verifier can serve different model studies without making their
objectives or results the same experiment. Charge shared producer artifacts once,
then record each consumer's data exposure and evaluation access separately.

Preserve the tested local PushT reference adapter and historical source-bound
fixtures. Do not move them into an empty sibling merely to change a folder name.
When a reusable producer is ready, consume a pinned package or versioned dataset/
trace artifact through the model-side interface, with parity tests and provenance.
New reusable environment development should have one canonical owner; avoid two
independently diverging copies. A serialized contract being available here does
not assert that PraxWorld already implements it.

## Admission into v1

| Phase | Environment role | Entry condition |
|---|---|---|
| Current learning diagnosis | Independent native developer controls and sensor/transition validation | Keep failed pilots and existing data identities; no new platform required |
| Pretraining/data expansion | Targeted physically executed trajectories, optionally mixed with compatible public sources | A selected coverage need, valid teacher/action semantics, source/family splits and measured production cost |
| Main control comparison | Interactive held-out tasks and observation/intervention treatments | Valid reachable tasks, competent and fairly tuned controls, fixed actor information and registered scoring |
| Policy-improvement post-training | Rollouts, task reward/verification, failure labels or preference construction | A competent initial policy, explicit learning method, stable verifier contract, separate training/dev/final access and recovery tests |
| Later transfer study | Additional backends, objects, embodiments or real-world validation | A distinct claim and budget; no automatic extension from one simulator result |

Select the required environment capability **before freezing the corresponding
v1 corpus or main experiment**. If the chosen claim requires three-dimensional
manipulation, embodiment/object diversity or interventions the current backend
cannot validate, implement one bounded PraxWorld backend first. That slice needs
one pinned engine, one task family, RGB/proprio/applied actions/timestamps/endings,
collection, replay, controls and a measured resource profile. It does not require
all engines, a new physics solver, a general planner or a learned simulator.

ManiSkill is a candidate for that robotics slice. Its documented randomization
and task APIs can reduce implementation work, but supported reset-time changes
must be distinguished from arbitrary live edits. No G4 compatibility or
throughput measurement is implied here.
[Official randomization guide](https://maniskill.readthedocs.io/en/latest/user_guide/tutorials/domain_randomization.html)

The present draft can admit that slice through a reasoned revision before
outcomes/freeze. There is no scientific reason to postpone every environment
connection to protocol v2. Conversely, adding an unsupported domain to the claim
solely to require a bigger environment is not justified.

## Verifier trust boundary

An environment can verify its own versioned task predicates, such as a first
entry into a target region, contact or an ending condition. It cannot certify
general physical truth, language reasoning or real-robot transfer. Its reward
and termination code can contain bugs or exploitable omissions. Keep simulator
privileged state available only to the specified evaluator/teacher, never as an
undeclared actor observation.

Training may query its designated verifier, but final initializations/task
families and score access remain sealed. Use deliberately wrong actions,
boundary cases and replay tests to challenge the verifier; evaluate valid
failures as failures. Oracle demonstrations need explicit privilege labels and
the same availability across compared arms. A construction oracle is not an
equal-information policy baseline.

Distinguish **action-driven replay** from **state-forced re-rendering**. Forcing a
recorded state each tick can reproduce observations while bypassing whether the
recorded command actually produces the next state. ManiSkill documents this
distinction and controller/CPU-GPU replay limitations. State-forced images must
not be presented as action-transition fidelity evidence.
[Official replay documentation](https://maniskill.readthedocs.io/en/latest/user_guide/datasets/replay.html)

## Current implementation step

The [scene visibility contract](../evaluation/scene_visibility.md) introduces a
versioned fixed-coordinate sensor blackout and a native replay qualification.
It preserves cue/proprio/applied-action information and cannot read hidden object
positions or choose a mask based on model outcomes. This is a reusable observation
contract and an engineering check. Broader geometry, stronger controls, useful
learning and a valid main task distribution remain separate work.

The value of this line of work comes from a demonstrated data-to-model-to-interaction chain,
credible controls, failure analysis and reproducibility. Repository count and
simulator size are not substitutes for those results.
