# Latent-goal model predictive control

`aistheion.control` provides an independent CEM planner for snapshots
trained with the [latent predictive objective](predictive_objective.md). It uses
the shared transition and latent predictor, and never evaluates the inactive
pixel/proprioception debug heads. This is an implemented controller adapter with
local correctness tests, not evidence of learned control success or a faithful
reproduction of LeWorldModel's planning system.

## Goal and rollout contract

The caller supplies one permitted goal image, with the same resolution and pixel
preprocessing as training. Integer RGB is converted from CHW uint8 to `[0,1]`;
floating RGB must already be in `[0,1]`. Resizing and domain normalization are
not inferred. The task definition must establish the goal image's provenance
and availability before an evaluation rollout.

`encode_goal(model, image)` uses the predictor's training-target space. For
online/stop-gradient models this is `vision -> latent_projector`; for an EMA
model it is the frozen `target_vision -> target_projector`. The goal never
enters observation history, temporal caches, or the actor's input. No private
state, future observation, simulator reward, or external planner is consumed.

For initial belief `h_0` and candidate normalized actions `a_0, ..., a_(H-1)`:

```text
h_(k+1) = h_k + transition(concat(h_k, a_k))
predicted_z_(k+1) = latent_predictor(h_(k+1))
e_k = mean_over_latent_dimensions((predicted_z_(k+1) - goal_z)^2)
```

This exactly matches the trained one-step transition at `k=0`. Later steps feed
predicted beliefs back into that transition. The present objective does not
train multi-step belief consistency: predictions may drift, latent distances
may not track task progress, and a planner may exploit model errors. Replanning
limits open-loop execution but does not resolve those issues. Compare horizons,
report multi-step error and closed-loop failures, and retain a matched BC
controller. A numerical norm bound detects divergence, not semantic validity.

## Cost and search effort

The default terminal cost is `e_(H-1)`. In `weighted` mode, the cost is
`sum(w_k * e_k) / sum(w_k)` with nonnegative explicitly configured weights;
omitting weights gives a uniform mean. Both modes add
`action_penalty * mean_over_time_and_action_dimensions(a^2)`. This is a control
effort regularizer, not an environment reward or a learned reward model.

`LatentMPCConfig` specifies horizon, candidates, elites, iterations, cost mode,
weights, action penalty, initial/minimum sampling standard deviation, numerical
belief norm limit, and seed. Candidate actions are clipped to `[-1,1]`.
Each CEM iteration evaluates exactly `candidates` sequences, including the
current mean. The initial mean is zero, with no warm start. Elite mean and
standard deviation update the next distribution; stable sorting handles ties.
The returned plan is the best **evaluated** sequence across iterations. The
unevaluated final mean is not promoted as a solution.

A plan reports both `evaluated_sequences = candidates * iterations` and
`predicted_transitions = evaluated_sequences * horizon`, plus its selected
latent trajectory and decomposed predicted costs. Compare controllers with
explicitly matched histories, action horizon, candidate/iteration settings,
latency and hardware. Equal candidate count does not imply equal latency across
different architectures. Planning uses a private device RNG, eager FP32 model
parameters, and disabled autocast; it does not mutate the global training RNG.
The model must already be in evaluation mode. These requirements are checked.

## One-action execution and history

`LatentMPCController` owns episode caches and the previous **executed** action.
Its public execution decision contains one action, even when planning ahead:

```python
from aistheion.control import LatentMPCConfig, LatentMPCController

model.eval()
controller = LatentMPCController(model, LatentMPCConfig(horizon=4, seed=0))
controller.reset(episode_id, allowed_goal_image)

# Repeat after each fresh, allowed environment observation:
decision = controller.act(actor_observation)
actual_action = environment_execute_one_action(decision.action)
controller.record_executed_action(actual_action)
```

The environment adapter remains external. It must transform between normalized
model actions and physical units explicitly, execute exactly one decision, then
return the action actually executed in normalized model coordinates. An action
clipped or changed by that adapter must be recorded as changed. Planned future
actions are never inserted into belief history. The controller rejects the next
observation until execution is recorded, and rejects out-of-bounds/nonfinite
recorded actions instead of silently repairing them.

`act` accepts the existing `ActorObservation` allowlist: current RGB,
proprioception, timestamp, episode ID, and sequential step ID. Proprioception
must use the frozen training transformation. Extra hidden/future fields,
skipped steps, non-increasing timestamps, and episode mismatches are rejected.
`reset` clears caches, previous action, pending execution, and seed progression.
Calling `reset` is required at each episode boundary. The current adapter uses
all accumulated observation history; comparisons must account for attention
cache growth and for the model's reset-window training distribution.

## Validation boundaries

Local tests establish:

- Exact agreement between one-step latent rollout and `forward_latent`.
- Correct online/EMA target-space goal encoding and absence of decoder calls.
- Seed determinism, bounded actions, exact reported search effort, and cost equations.
- Influence of earlier candidate actions on later predicted latents.
- First-action execution, recorded-action history, per-step replanning, and reset behavior.
- Rejection of hidden/future payloads, invalid settings, and numerical divergence.
- A known deterministic integrator stub can reach its encoded goal through the
  controller interface. This validates controller algebra only.

Random-weight model tests and the integrator stub do not demonstrate learned
world-model quality. No benchmark success rate, practical control latency,
calibration, multi-step accuracy, or external environment integration is claimed.
Freeze those contracts and run actual learned-model closed-loop evaluation before
treating this adapter as a research result. The first such evaluation follows.

## Developer control evaluation on the native PushT overlay

A registered CPU evaluation ([latent_control_eval_20260912.json](results/latent_control_eval_20260912.json))
ran this planner on the checkpoints of the explicit-position-target pilot and its
seed-1212 replication (see the [single-treatment pilots](training/single_treatment_pilots.md)),
using the pinned native PushT adapter (`swm-pusht-live-v1`, 96-pixel renders with the fixed
goal T as in the corpus). The task is agent-position reaching: 32 native reset states, each
with a goal state that keeps the block pose and moves the agent by 50 canvas units in a
random direction; the actor receives only the native goal render and live RGB and
proprioception, and an episode ends at the native success criterion or after 16 ticks.
Candidate targets are parameterised relative to the current agent position (canvas target
`agent + r * 40`, `r` in `[-1,1]`, mapped to the model's absolute-target coordinates; a
declared evaluation adaptation), with the default CEM settings, horizon 4 and terminal cost.

| Arm | Final distance to the goal position, mean / median (canvas units) | Within 20 units at the end | Episodes ended by native success |
|---|---:|---:|---:|
| Hold (no motion) | 50.0 / 50.0 | 0 / 32 | 0 |
| Random targets in the same radius | 55.2 / 57.1 | 7 / 32 | 7 |
| Privileged proportional oracle (numeric goal; ceiling) | 13.2 / 11.4 | 32 / 32 | 32 |
| Latent MPC, seed 1211, untrained (step 0) | 52.6 / 46.9 | 3 / 32 | 3 |
| Latent MPC, seed 1211, step 1,000 | 25.4 / 18.5 | 20 / 32 | 20 |
| Latent MPC, seed 1212, untrained (step 0) | 93.0 / 98.4 | 2 / 32 | 2 |
| Latent MPC, seed 1212, step 1,000 | 23.8 / 18.1 | 23 / 32 | 23 |

Paired over the 32 start/goal pairs, the trained planner ends 25 and 26 units closer than
holding still (bootstrap 95 percent intervals -31 to -17 and -32 to -19), 27 and 69 units
closer than the untrained planner of the same run (-37 to -17 and -87 to -50), and 12 and
11 units farther than the privileged oracle (6 to 20 and 5 to 18). It reaches its final
distance in three to five ticks and then hovers at about 24 units, which matches the
resolution at which the embedding encodes the agent position in native renders: a ridge
readout fitted on corpus developer frames locates the agent in native renders at a residual
of 28 to 29 canvas units against 14 to 16 on held-out corpus frames (chance 142), and at
186 to 198 for the untrained embeddings. Streaming beliefs equal full-prefix beliefs to
1.5e-6. The trained planner leaves the block in place (mean displacement 3.3 and 0.9 units).

This is the predeclared usefulness reading on both seeds: the improvement over holding
still is attributable to training because the untrained planner is no better than holding
still (seed 1211) or drifts away (seed 1212). It is a developer-scale position task with
the block kept, not the native block-pushing benchmark and not the original LeWM evaluator;
two seeds, one planner configuration; the embedding's native position resolution is about
twice its corpus resolution, a measured renderer domain effect. No gate is declared from
this evaluation; the block-relevant goal follows.

### Block-goal extension

The same registered evaluation was then extended to a block-relevant goal
([latent_control_block_eval_20260912.json](results/latent_control_block_eval_20260912.json)):
32 native reset states (one inadmissible seed skipped and recorded), each with a goal state
that keeps the agent at its start and moves the block by 30 canvas units in a random
direction with its angle kept, 24 ticks, the same arms with the proportional oracle replaced
by a privileged scripted pusher (orbit to the contact point, creep-push, retreat; a crude
feasibility reference tuned on eight non-registered pairs).

| Arm | Final block distance to its goal, mean / median (canvas units) | Block within 20 units at the end | Episodes with the block moved more than 5 units | Agent distance from its start at the end, median |
|---|---:|---:|---:|---:|
| Hold | 30.0 / 30.0 | 0 / 32 | 0 | 0 |
| Random targets | 30.0 / 30.0 | 0 / 32 | 0 | 53 (mean) |
| Scripted pusher (privileged) | 29.9 / 30.0 | 10 / 32 | 19 | 218 |
| Latent MPC, seed 1211, untrained | 30.0 / 30.0 | 0 / 32 | 1 | 70 |
| Latent MPC, seed 1211, step 1,000 | 30.0 / 30.0 | 0 / 32 | 1 | 16 |
| Latent MPC, seed 1212, untrained | 30.2 / 30.0 | 0 / 32 | 1 | 136 (mean) |
| Latent MPC, seed 1212, step 1,000 | 30.0 / 30.0 | 0 / 32 | 1 | 16 |

The trained planners show no block-goal improvement over hold in this diagnostic.
The registered final-distance comparison does not establish useful block control.
The fixed ridge readout locates the agent much better than the block, but its poor
block readout cannot prove that block information is absent. Whole-latent goal cost,
approach/contact planning, transition fidelity and the short search horizon remain
alternative explanations. The goal preserves the agent's starting position, the
24-tick episode exceeds the 16-tick training context, and the scripted pusher is a
limited feasibility reference. The [later interpretation review](training/embedding_position_control.md#interpretation-corrections)
supersedes the earlier categorical inference that the representation, rather than
the planner, must explain this result.


### Reconstruction checkpoints on both tasks

After the render-and-locate diagnostic found the block position held by the reconstruction
checkpoints' pooled feature (see the [information diagnostic](training/latent_information_diagnostics.md)),
both registered procedures were rerun unchanged, same scripts, same pairs and control arms, on
the uniform and foreground-weighted reconstruction checkpoints and their shared untrained
snapshot ([latent_control_recon_eval_20260913.json](results/latent_control_recon_eval_20260913.json)).
The hold, random and privileged arms reproduce the original evaluations exactly.

| Arm | Block goal: final block distance, mean (canvas units) | Block goal: block moved more than 5 units / within 20 at the end | Block goal: agent distance from its start at the end, median | Position goal: final agent distance, mean / median | Position goal: within 20 at the end |
|---|---:|---:|---:|---:|---:|
| Hold | 30.0 | 1 / 0 | 0 | 50.0 / 50.0 | 0 / 32 |
| Random targets | 30.0 | 1 / 0 | 47 | 55.2 / 57.1 | 7 / 32 |
| Privileged reference (scripted pusher; proportional oracle) | 29.9 | 19 / 10 | 218 | 13.2 / 11.4 | 32 / 32 |
| Latent MPC, untrained (step 0, shared) | 29.8 | 2 / 0 | 88 | 86.3 / 92.1 | 4 / 32 |
| Latent MPC, uniform reconstruction, step 1,000 | 29.7 | 8 / 3 | 227 | 130.7 / 151.4 | 5 / 32 |
| Latent MPC, foreground reconstruction, step 1,000 | 30.5 | 6 / 2 | 268 | 144.3 / 169.2 | 3 / 32 |
| Position-target checkpoints (quoted from above) | 30.0 | 1 / 0 | 16 | 25.4 and 23.8 / 18.5 and 18.1 | 20 and 23 / 32 |

Neither reconstruction checkpoint exposes usable block content to the latent goal: the paired
differences against holding still are 0.45 and -0.38 units with intervals covering zero, the
predeclared not-exposed outcome. Where the position-target planners kept the agent at its start
and never touched the block, these planners wander across the canvas, contact the block in
6 to 8 episodes and push it toward or away from the goal by accident, and their latent goal
cost does not fall over the episode. On the agent task they regress below holding still: the
agent is driven steadily away from the goal, six units per tick, to 131 and 144 units against
hold 50 and untrained 86 (81 and 94 units worse than hold, 44 and 58 worse than untrained, the
intervals excluding zero), and the corpus-fitted agent readout no longer transfers to native
renders (198 and 222 units against 28 to 29). The goal cost is already small at the first tick
(0.07 and 0.09 against 0.29 untrained) because the embedding barely separates a goal frame from
the start frame when only the agent differs between them, the rendering code having dropped the
agent; and the checkpoints' latent prediction is action-blind (candidate ratio 1.07 and 1.1
against 5.0), so the rolled belief moves little with the candidate actions and the cost
landscape carries no direction. The evaluation therefore cannot separate a projector that hides
the block content from a transition that cannot use it; what it establishes is that at parity
weight the reconstruction term replaced the sensorimotor code with a rendering code rather than
adding to it, and that the next single change has to keep the position path's action-conditioned
transition while admitting block content. The fixed-lambda readouts of the block-goal procedure
overfit the rank-25 embeddings (residuals above the mean predictor) and are reported for
procedure parity only. One seed per checkpoint, trajectories not recorded by the registered
procedures, and the same task boundaries as above; no gate is declared and nothing is relabelled.

### Embedding-position head checkpoints on both tasks

The same procedures were executed on T35 (head weight 1) and T36 (weight 10).
Their initial weights are identical, and the head weight is the only resolved
configuration difference. The [complete evaluation and interpretation review](training/embedding_position_control.md)
contains paired intervals, integrity checks and the boundaries on causal interpretation.

| Arm | Block goal: final distance | Block within 20 | Position goal: final distance | Agent within 20 |
|---|---:|---:|---:|---:|
| Hold | 30.05 | 0 / 32 | 50.00 | 0 / 32 |
| Untrained (shared step 0) | 29.83 | 0 / 32 | 86.31 | 4 / 32 |
| T35: head weight 1 | 29.03 | 2 / 32 | 102.32 | 10 / 32 |
| T36: head weight 10 | 30.05 | 0 / 32 | 40.50 | 18 / 32 |

T36 improves the position task relative to T35 and untrained, but its paired
contrast against hold includes zero. Neither treatment meets the registered
two-comparator criterion on either task. T36's block final-distance contrast
against hold is exactly zero. No gate is declared. The next diagnostic concerns
goal-cost geometry, candidate ranking and contact/horizon sufficiency before more
weight tuning. [Machine-readable result](results/latent_control_embpos10_eval_20260913.json).

### Cost-ranking and contact diagnosis

[T38 diagnostics](evaluation/control_cost_diagnostics.md) now separate predicted
cost ranking, realized goal-cost ranking and native physical outcomes on the
same developer resets. Position-goal costs are generally informative for T36;
most block cases lack contact in the four-tick candidate bank. Projected features
respond to block interventions, which does not establish contact dynamics or
control usefulness. Contact-containing evaluation is the next bounded unit.
[Measured diagnostic](results/control_cost_diagnostic_20260913.json).

### Contact-containing developer evaluation

[T39](evaluation/contact_dynamics.md) supplies contact and outcome variation in
24/24 registered cases, with complete approach history where applicable. T35
achieves mean block distance 16.65 and T36 27.00. A separately registered visual
reference correction reaches 2.14; its original failure is retained. Neither
this new task nor its adaptive correction replaces the earlier usefulness gates.
[Machine-readable result](results/contact_dynamics_20260913.json).

### Head-space goal cost on the factored-latent checkpoints

Every checkpoint of the block-centroid line carries an action-conditioned block coordinate on
its belief path (the rolled block head) and an agent coordinate (the proprioception head), while
the block partition of its predicted latent never became action-dependent and the whole-latent
planner never moved the block toward its goal. The registered question of this unit was whether
an explicit geometric state is enough for the fixed planner: the goal cost was replaced by the
distance, in the heads' coordinates, between the belief-path heads on the imagined terminal
belief and the embedding heads on the goal embedding (`LatentMPCConfig.cost_space="heads"`,
`head_terms`; the block term alone or the mean of the agent and block terms on the block task,
the agent term alone or the mean on the position task), with the task, the pairs, the candidate
parameterization, the search and the scoring of the registered procedures unchanged; the four
checkpoints are the coupled pilot, the via-head run on both seeds and the no-block-term arm, each
at steps 0 and 1,000, and the whole-latent arms of the earlier units are the comparators on the
same pairs ([head_space_planner_20260928.json](results/head_space_planner_20260928.json)).

The reading is that with an explicit, action-conditioned block coordinate as its cost the fixed planner still does not move the block toward its goal on any checkpoint: the bottleneck is the planner's contact and horizon, not the representation (`planner_bound`).

| Block goal (32 cases, 24 ticks) | Block term: displacement / final distance | Full cost | Whole-latent arm | Block term minus hold | Block term minus untrained | Reading (block / full) |
|---|---:|---:|---:|---:|---:|---|
| T94 (intact) | 2.01 / 28.9 | 0.78 / 30.1 | 5.51 / 34.2 | -1.2 [-3.2, 0.0] | -1.3 [-3.3, -0.0] | not moved / not moved |
| T100 (pulled off) | 1.70 / 29.8 | 0.78 / 30.1 | 0.91 / 30.1 | -0.3 [-0.7, 0.0] | -0.3 [-0.8, -0.1] | not moved / not moved |
| T101 (intact) | 1.56 / 29.4 | 0.78 / 30.1 | 0.78 / 30.1 | -0.6 [-1.9, 0.0] | -0.7 [-2.0, 0.0] | not moved / not moved |
| T102 (pulled off) | 5.90 / 31.4 | 0.78 / 30.1 | 0.98 / 30.1 | +1.4 [-1.0, 5.1] | -1.7 [-7.8, 3.9] | not moved / not moved |

Holding still reads 30.05 and the privileged scripted pusher 29.9; useful requires both
paired intervals strictly below zero; moved toward the goal requires a displacement of at least
2.24 with a final distance at most 27.0. Under the block term the intact heads (T94, T101) do not
move the block at least as far as the pulled-off heads (T100, T102).

| Position goal (32 cases, 16 ticks) | Agent term | Full cost | Whole-latent arm | Agent term minus whole-latent (paired) | Agent term minus hold | Band (agent / full) |
|---|---:|---:|---:|---:|---:|---|
| T94 | 45.1 | 44.6 | 47.5 | -2.4 [-21.7, 18.0] | -4.9 [-20.9, 13.4] | same / same |
| T100 | 33.1 | 32.8 | 40.1 | -7.0 [-19.1, 5.0] | -16.9 [-29.1, -1.9] | same / same |
| T101 | 41.7 | 40.5 | 51.3 | -9.6 [-27.8, 9.7] | -8.3 [-23.0, 8.6] | same / same |
| T102 | 32.0 | 31.6 | 37.9 | -5.9 [-16.4, 4.0] | -18.0 [-28.1, -5.9] | same / same |

Holding still reads 50.0; a band reads better or worse only beyond the recorded seed spread of
the planner (2.2 canvas units) with the paired interval excluding zero; over the eight arms the
counts are 0 better, 8 same and 0 worse; the usefulness criterion is met by
T100 (full), T102 (full), T100 (agent), T102 (agent). The registered next step by the decision rule: with an explicit action-conditioned block coordinate as the cost the fixed planner still does not move the block toward its goal on any checkpoint: the bottleneck is the planner's contact and horizon (four ticks, 128 candidates anchored at the agent, no contact in most banks), not the representation; a new representation family is not indicated by this reading; the next unit is a registered planner-side diagnostic (candidate-bank contact fraction, imagination horizon 4 against 8, cost-landscape ranking under the head-space cost on the T38 resets), and the via-head line's registered next reading (the latent loss detached from the block head) stays open
No gate is declared.

### Reach, contact and ranking of the block-goal planner

The head-space planner unit left the block goal planner-bound. The registered candidate
parameterization anchors every absolute target of a plan at the current agent position with
radius 40, so a plan's reach is 40 canvas units whatever its horizon, while the block-goal resets
place the agent at least 60 units from the block (mean 205 at reset), and the
[cost-ranking diagnostic](evaluation/control_cost_diagnostics.md) found contact in 3 of 32 banks. This
unit crosses the imagination horizon (4, 8) with the target parameterization (anchored, the
registered form; chained, cumulative targets whose reach is 40 x H, a declared evaluation
adaptation) on the same 32 block cases, replays every candidate natively with the contact witness,
and reads whether the head-space block cost orders the moving candidates where the bank reaches
the block ([block_reach_20260928.json](results/block_reach_20260928.json); the coupled pilot and the
via-head seed-1212 checkpoints). The reading is that the block failure is the planner's reach: chained targets bring contact into most banks and the head-space block cost orders the moving candidates there (`reach_limited_and_rankable`).

| Configuration | Cases with any contact | Cases with an improvable bank | Mean contact fraction | Mean moving fraction | Infeasible candidates |
|---|---:|---:|---:|---:|---:|
| h4_anchored | 3 / 32 | 0 / 32 | 0.011 | 0.037 | 0 |
| h8_anchored | 4 / 32 | 0 / 32 | 0.018 | 0.040 | 0 |
| h4_chained | 16 / 32 | 7 / 32 | 0.040 | 0.058 | 0 |
| h8_chained | 27 / 32 | 9 / 32 | 0.081 | 0.091 | 0 |

An improvable bank holds a common candidate ending at least 3 canvas units nearer the goal than
holding still; moving means a block displacement above 5 units; a chained target more than 100
units from the observed agent is infeasible under the action contract and stops its candidate.

| Checkpoint | Configuration | Cases with a moving subset | Predicted head cost vs distance (Spearman, median) | Realized head cost vs distance | Whole-latent cost vs distance | Regret of the predicted choice | Reading |
|---|---|---:|---:|---:|---:|---:|---|
| T94 | h4_anchored | 2 | -0.54 | 0.96 | -0.79 | 2.2 | does_not_rank |
| T94 | h8_anchored | 3 | 0.14 | 0.70 | -0.94 | 0.1 | does_not_rank |
| T94 | h4_chained | 4 | 0.60 | 0.53 | -0.27 | 9.8 | ranks |
| T94 | h8_chained | 9 | 0.27 | 0.81 | 0.39 | 9.1 | partial |
| T102 | h4_anchored | 2 | -0.75 | 0.86 | -0.57 | 2.2 | does_not_rank |
| T102 | h8_anchored | 3 | -0.16 | 0.58 | 0.44 | 1.0 | does_not_rank |
| T102 | h4_chained | 4 | 0.55 | 0.50 | 0.11 | 8.4 | ranks |
| T102 | h8_chained | 9 | 0.27 | 1.00 | 0.30 | 15.3 | partial |

| Checkpoint | Configuration | Own CEM, head-space block cost: minus hold (improved / worsened by 3; contact cases) | Own CEM, whole-latent cost | Block head forecast rms at the horizon |
|---|---|---:|---:|---:|
| T94 | h4_anchored | +0.0 [0.0, 0.1] (0 / 0; contact 0) | +0.2 [0.0, 0.6] (0 / 1; contact 1) | 42.9 |
| T94 | h8_anchored | +0.1 [0.0, 0.1] (0 / 0; contact 0) | +0.1 [0.0, 0.3] (0 / 0; contact 1) | 78.2 |
| T94 | h4_chained | -0.1 [-0.3, 0.1] (1 / 0; contact 1) | +1.4 [-0.2, 4.2] (0 / 1; contact 2) | 44.0 |
| T94 | h8_chained | +4.5 [-0.1, 12.8] (0 / 2; contact 3) | +6.5 [0.0, 19.3] (0 / 1; contact 1) | 81.1 |
| T102 | h4_anchored | +0.0 [0.0, 0.1] (0 / 0; contact 0) | +0.2 [0.0, 0.7] (0 / 1; contact 1) | 42.0 |
| T102 | h8_anchored | +0.1 [0.0, 0.1] (0 / 0; contact 0) | +0.1 [0.0, 0.1] (0 / 0; contact 0) | 37.2 |
| T102 | h4_chained | -0.1 [-0.3, 0.1] (0 / 0; contact 1) | +0.2 [0.0, 0.5] (0 / 1; contact 1) | 42.6 |
| T102 | h8_chained | +1.4 [-0.4, 4.0] (1 / 2; contact 4) | +0.1 [0.0, 0.3] (0 / 0; contact 1) | 42.7 |

The rolled block head is trained on four-tick targets; its eight-tick forecast is an
extrapolation. Open-loop sequences executed for the configuration's horizon diagnose the candidate
bank; they are not the 24-tick closed-loop evaluation. The registered next step by the decision
rule: the block failure is the planner's reach: the next registered unit is the block-goal control evaluation with the chained candidate parameterization (a declared evaluation adaptation; the same 32 cases, 24 ticks, closed-loop replanning) under the head-space block cost, with the anchored form reported alongside as parity; the representation family stays. No gate is declared.

#### Position-goal reading of record

With the head-space planner unit's result, the position-goal reading of record for the learning
line is the registered position-goal procedure with the head-space agent cost
(`LatentMPCConfig.cost_space="heads"`, `head_terms=("agent",)`), unchanged task, pairs, candidate
parameterization, search and scoring; the whole-latent cost is reported alongside as the parity
reading, every earlier result keeps its whole-latent identity, and a change reads only beyond the
recorded seed spread of the planner (2.2 canvas units). The block-goal procedure of record stays the
whole-latent form until a registered adaptation replaces it. The amendment is recorded with the
block reach diagnostic's result and declares no gate.

### Chained targets in the block-goal control evaluation

The reach diagnostic named the anchored candidate parameterization as the block-goal planner's binding
limit. This unit runs the registered block-goal control evaluation (32 cases, 24 ticks, replanning
every tick, horizon 4, 128 candidates) with the imagined targets chained (a plan's reach 160 canvas
units instead of 40; the executed command stays the first relative step), under the head-space block
cost and, as the attribution arm, under the whole-latent cost, on the coupled pilot and the via-head
seed-1212 checkpoints at steps 0 and 1,000
([chained_block_goal_20260928.json](results/chained_block_goal_20260928.json)). The anchored arms of the
same checkpoints and costs on the same pairs are the parity comparators. The reading is that with chained targets and the head-space block cost the closed-loop planner meets the block-goal usefulness criterion by the letter, with a mean effect of about one canvas unit (median unchanged; the criterion carries no minimal effect size)
(`criterion_met`).

| Checkpoint | Cost | Chained: displacement / final distance | Anchored, same cost | Chained untrained (step 0) | Chained minus hold | Chained minus untrained | Chained minus anchored (paired) | Reading |
|---|---|---:|---:|---:|---:|---:|---:|---|
| T94 | heads | 2.14 / 28.9 (median 30.0; moved >5: 0.12) | 2.01 / 28.9 | 8.74 / 37.4 | -1.1 [-2.8, -0.0] | -8.5 [-24.2, -0.1] | +0.1 [-0.8, 1.2] (same) | useful |
| T94 | latent | 5.79 / 34.4 (median 30.0; moved >5: 0.06) | 5.51 / 34.2 | 0.78 / 30.1 | +4.4 [0.0, 13.2] | +4.4 [-0.0, 13.2] | +0.2 [0.0, 0.7] (same) | not moved |
| T102 | heads | 2.46 / 29.5 (median 30.0; moved >5: 0.12) | 5.90 / 31.4 | 13.70 / 38.2 | -0.6 [-1.6, 0.0] | -8.7 [-21.0, -0.3] | -2.0 [-5.9, 0.4] (same) | not moved |
| T102 | latent | 0.90 / 30.1 (median 30.0; moved >5: 0.03) | 0.98 / 30.1 | 14.98 / 41.5 | +0.1 [0.0, 0.2] | -11.4 [-25.7, -1.2] | -0.0 [-0.1, 0.0] (same) | not moved |

Holding still reads 30.05 and the privileged scripted pusher 29.9 (displacement 23.0); useful requires both
paired intervals strictly below zero; moved toward the goal requires a displacement of at least 2.24 with a
final distance at most 27.0; the paired difference of the head-cost arm against the latent-cost arm on the same
episodes is -5.5 [-15.3, -0.1] for the coupled pilot and -0.7 [-1.6, -0.1] for the via-head checkpoint. The registered next step by the
decision rule: the block goal enters v1 as a positive developer reading: amendment A2 makes the chained head-space form the block-goal reading of record (anchored and whole-latent alongside), decision 3 of the entry plan changes to reported positive, and the line proceeds to the behavior-cloning adapter selection. No gate is declared.

#### Block-goal reading of record

By the registered rule of that unit, the block-goal reading of record for the learning line is the
registered block-goal procedure with chained imagined targets and the head-space block cost, with the
anchored head-space and the whole-latent forms reported alongside; every earlier block-goal result keeps
its identity. The record carries the effect-size caveat: the criterion was met by the letter with a mean
effect of about one canvas unit, the median unchanged and the chained arm reading the same as the anchored
one, because the developer criterion has no minimal effect size; the confirmatory block-goal criterion of
the freeze package must carry one (at least three canvas units is preferred) or a success-rate endpoint.
The position-goal reading of record is unchanged. The amendment is recorded with the evaluation's result
and declares no gate.

## CUDA engineering validation

`scripts/validate_latent_gpu.py` is a separate, bounded CUDA validation entrypoint:

```bash
python scripts/validate_latent_gpu.py \
  --output /explicit/new/metadata-directory \
  --scratch /explicit/new/remote-staging-directory
```

The default six combinations are online/stop-gradient/EMA targets crossed with
FP32/BF16, using the hybrid temporal model and four optimizer updates each. It
checks finite updates, EMA cadence, candidate-action and target gradients,
causal information flow, fresh-process exact snapshot resume, and finite latent
planning on the trained tiny engineering fixture. The planner itself uses its
declared FP32 inference path for both training-precision variants.

CUDA and requested BF16 support are required; there is no CPU fallback that can
satisfy this gate. Checkpoints and fixture data remain exclusively under the
separate scratch directory. The output directory contains allowlisted status
metadata for collection. The script does not allocate a runtime or enable Hub
sync/W&B. Run it only on an already authorized execution host. It verifies
engineering behavior and does not evaluate learned benchmark control success.
