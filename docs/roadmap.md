# Aistheion Research Roadmap

Status: proposed research directions; not a new protocol, experiment registration,
completed result, or replacement for the current registered experiment lineage.

## Research identity

Aistheion studies how a model learns grounded representations from observations,
maintains useful state under partial observability, predicts the consequences of
actions, and uses those predictions for behavior. Representation quality must be
tested by prediction, intervention and control, not by similarity or rendering
quality alone.

The current scratch multimodal pipeline is a specific experimental commitment.
It does not imply that every future experiment must reject pretrained encoders,
teacher models, or alternative architectures. Such changes require separate
protocols and matched controls; they never silently replace a frozen arm.

## 1. Resolve the current learning and behavior question

Follow the current registered protocol and dated development records. Diagnose
observation availability, retention, decision use, action sensitivity, and actual
control separately. A feature probe passing is not evidence that the policy uses
that feature. A task-side cue change is a task amendment, not an improvement on
the unchanged task.

Close the current study with its supported result, including a bounded negative
result if necessary. Do not make an indefinite sequence of architectural changes
a prerequisite for publishing an honest experimental record.

## 2. Grounded dynamics and intervention transfer

Candidate questions include:

- Do action-conditioned predictions improve decisions over persistence,
  action-blind prediction, direct behavior cloning and an appropriate planner?
- Which aspects of learned state transfer across unseen initial conditions,
  observation changes and mechanism changes?
- Can uncertainty identify observations or interventions that distinguish two
  otherwise plausible models of the environment?

Keep these variation axes separate. Use oracle state only for explicitly labelled
controls or evaluation. Report observation and simulator access, training and
inference budgets, failures, and uncertainty calibration.

## 3. Optional connection to executable hypotheses

Axiom-World may propose explicit hypotheses and candidate experiments. Aistheion
may estimate state and predict observable consequences; an external environment
executes the selected experiment. This is a proposed interface, not an implemented
integration or a requirement to share weights.

Start with typed observations, actions, predictions and uncertainty. Compare the
combined system with each component alone, a text/structured-state interface, and
a simple system-identification or active-learning baseline. Privileged state and
hidden mechanisms must not enter the actor through an adapter.

## 4. Optional visual and spatial representations

Introduce richer images, language grounding, three-dimensional geometry, or
Gaussian representations only when a specific question needs them. Change the
representation independently of dynamics, controller and task difficulty where
the causal comparison requires it.

2D Gaussian Splatting represents surfaces with oriented disks in three-dimensional
space; it is not a synonym for a two-dimensional game. 4D Gaussian Splatting models
dynamic scene appearance over time. Neither, by itself, establishes physical
dynamics, causal identification, or prediction under unseen actions. Evaluate any
adoption against simpler representations at matched total cost and with actual
intervention/control outcomes in addition to image quality.

## 5. Conditional representation alignment

Progress from independent models and explicit interfaces to small frozen-model
adapters only if the interface is an observed bottleneck. Shared subspaces may
coexist with model-specific representations. Joint training or distillation is a
later experimental option, not a predetermined unification milestone.

Require held-out transfer benefits, causal intervention checks, retention on the
original tasks, negative-transfer analysis and the full alignment/data cost. A
shared coordinate system is not evidence of shared semantics or generality.

## Ownership and sequence

- Aistheion owns learned perceptual/state representations and learned dynamics.
- Axiom-World owns explicit hypotheses, executable specifications, reasoning
  experiments and its own authoritative world/verifier semantics.
- PraxWorld may supply neutral execution and evidence adapters. It does not own
  the learned model or determine scientific validity by itself.

These are functional ownership boundaries, not a permanent text/vision or
pretrained/scratch split. Repository names can remain useful while architectures
change. Review scope after completed studies; a ten-year commitment to one model
or a scheduled merger is not required.

## References

- [2D Gaussian Splatting](https://surfsplatting.github.io/)
- [4D Gaussian Splatting](https://wuguanjun0627.github.io/4dgs/)
