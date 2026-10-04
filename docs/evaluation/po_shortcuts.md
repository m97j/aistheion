# Cue-and-clock shortcut control

A train-only cue retrieval policy solved all **4 developer cases** and all
**12 training cases** in the current native PO manipulation diagnostic. It used
neither a predictive world model nor current-scene feedback. The current task
therefore admits a simple cue-and-clock solution and needs revision before a
main study of predictive learning's control utility.

The [reviewed result](../results/po_clock_20260911.json) records the completed
2026-09-11 execution, scalar counts, runtime and frozen source/data identities.
This is a developer shortcut study, not a benchmark release or a completed
foundation-model experiment.

## Registered method

The policy stores cue images and applied-action sequences from the **train
partition only**. It remembers the latest nonblank cue panel observed during
the scripted prefix. At decision tick 18, it selects the nearest train cue by
mean squared pixel difference over the complete 3-by-64-by-64 panel, using
float64 RGB values divided by 255. Stored train-manifest order breaks ties.

After selection, the policy replays the chosen demonstration's applied command
at the current episode tick. It performs no interpolation, planning or feedback
correction. Proprioception and previous actions are validated at the shared
observer interface but are not selection features. Numeric targets, hidden
state, cue labels and developer actions are not policy inputs or prototypes.
A missing cue, cleared memory or exhausted action sequence produces a zero
command.

For the conflict treatment, the later visible cue replaces the earlier cue.
For the `reset_at_decision` intervention, the stored cue and selected prototype
are cleared immediately before free control. The cue is already absent, so
this intervention follows the explicitly registered zero-command fallback.

The algorithm, prototype order, data/source hashes and **20 evaluation cases**
were registered before native outcomes were observed: 4 developer cases with
full memory, the same 4 cases with memory reset, and 12 training cases with
full memory. The horizon was fixed at 155 free actions after the 18-action
prefix, with a native/task deadline of tick 173.

The [implementation](../../src/aistheion/environments/po_clock.py) and
[registration/evaluation script](../../scripts/evaluate_po_clock.py) reuse the
same native common-neutral reset, cue renderer and exclusive first-choice
ending reconciliation as the [PO contract](po_contract.md). The shared
[reset-origin history interface](../training/episode_history.md) preserves the
complete observed prefix; this control has no sliding-window cue truncation.

## Results and unit of evidence

| Partition and intervention | Success | Wrong first choice | Deadline |
|---|---:|---:|---:|
| Developer, full cue memory | 4/4 | 0 | 0 |
| Developer, reset at decision | 0/4 | 0 | 4 |
| Training, full cue memory | 12/12 | 0 | 0 |

Both retained and conflicting cue treatments achieved 2/2 developer successes
with full memory. Each treatment produced 0/2 successes after memory reset.
All native reset assignment-invariance checks passed. The evaluator recorded
10.8626 seconds for initialization, cue rendering and the 20 CPU episodes;
this excludes earlier data preparation and tests.

The four developer episodes expand **one held-out physical family** into two
cue treatments and two target sides. The twelve training episodes likewise
come from only three physical families. These expanded cases are correlated
and are not independent neural training seeds. The control is a deterministic
nonparametric lookup method; no neural optimization or new model weights were
produced. These counts do not estimate broad task generalization.

Clearing memory confirms that this particular control depends on its stored
cue under the registered fallback. It does not establish learned-memory
quality or the necessity of a predictive world model. The full-memory result
is the consequential finding: remembering the cue and replaying a recorded
route was sufficient even for the held-out developer family.

## Research consequence

Retain the current [descriptor corpus](../data/po_families.md) for engineering
checks of observation history, training, checkpoint recovery and native policy
execution. Do not use success on this distribution as evidence that predictive
dynamics improves control.

A main-task revision should test broader validated geometry and action
coverage, including registered disturbances whose physical consequences make
fixed action schedules insufficient. Recheck physical reachability, paired
information equality and strong model-free controls. Choose task validity
criteria before comparing the proposed architecture; repeatedly changing the
task until that architecture wins would not establish a reliable advantage.

## Reproduction boundary

The method code and reviewed scalar result are included in this repository.
The exact descriptor-bound trajectory corpus and raw execution records remain
local and have **not been released as a public benchmark**. Exact result
reproduction requires those identified data artifacts, the recorded source
version and the matching native runtime. Source availability alone is not a
claim that every result artifact is publicly available.

The script first creates an explicit registration with `--register-only`, then
checks it before evaluation. It intentionally requires the registered twelve
train and four developer descriptor episodes. Changing the corpus, algorithm,
source or case allocation requires a new registration and a separate result.
Hashes in the reviewed result identify the version that actually executed;
later cache, statistics or other source changes do not relabel this run.
