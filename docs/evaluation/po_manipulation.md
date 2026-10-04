# Native manipulation witnesses for the PO task

This is a developer validation of physical reachability and exclusive first-choice
scoring. It uses the existing `swm-pusht-cue-first-choice-v1-diagnostic` scoring rule
with the separate family recipe `swm-pusht-translated-vertical-push-witness-v1`.
It is not a trained policy, a strong baseline result or a frozen scientific task.
The [PO information contract](po_contract.md) and [protocol v1](../protocols/v1/experimental_protocol.md)
retain their learned-control and fair-comparison gates.

## Physical construction and fixed replay

Four developer initial block centers are `(240,185)`, `(272,185)`, `(240,210)` and
`(272,210)`. Each uses an upright native T and a common agent start 170 canvas units
below the block origin. A proprioceptive waypoint controller first pushes upward
from the stem or travels around the right side and pushes downward from above.
Both routes withdraw to the same intended parking position on the left. Commands
are bounded by 0.5 in the native relative-action interface; each waypoint lasts
24 control ticks. The complete routes contain 72 and 168 commands.

Construction measures the terminal block poses rather than asserting that proposed
coordinates are reachable. The registered targets retain the measured positions
and angle, with agent velocity set to zero for a stationary cue image. Native
target-state reset and rendering must match these targets exactly. A minimum
40-canvas-unit block displacement rejects agent-only routes. The observed routes
move the block approximately 70 and 90 units. They cover translated upright-T
vertical pushes only; they do not establish broader manipulation coverage.

The construction artifact is closed before scoring. Validation checks its complete
family count, recipe, seeds, two targets and two routes, command hashes, applied
commands and recorded endpoints. An incomplete construction cannot pass vacuously.
Every route is replayed under both complementary cue assignments, for both retained
and conflicting-update conditions. The route is intentionally cue-blind: one paired
member should succeed and the other should end at the wrong target. Such paired
results test evaluator semantics, not learned reactive policy quality.

## Goal-independent reset and hidden dynamics

The pinned native `reset` first places and renders the requested goal, then places
the initial state. Its `_set_state` advances physics without explicitly clearing
the block's velocity and angular velocity. Different goal placements can therefore
affect hidden initial dynamics, even when the seven reported state values match.

The new manipulation producer resets both paired worlds using the **same neutral
goal** and initial state, then uses the pinned assignment-only `_set_goal_state`
method to select the required target without stepping physics. The native neutral
goal asset is explicitly unused by the actor and first-choice scoring. Timed cue
assets are generated separately. The original author's evaluator and the historical
diagnostic reset mode remain available and unchanged.

The producer verifies unchanged RGB, reported state and named body dynamics across
that goal assignment. During fixed-action replay, paired state, RGB hashes,
proprioception, commanded/applied actions, clock and probed body dynamics must match
at every scored tick. The probes include position, angle, velocity, angular velocity,
force, torque, center of gravity, body type, mass and moment. The kinematic agent's
infinite inertia is represented explicitly as a tagged constant. This is not a full
Pymunk snapshot and does not serialize contact caches. Common-goal initialization
removes the goal-specific reset physics by construction; observed replay checks are
additional bounded evidence.

## Endings and deadlines

The first observed entry into either target region ends the outer task. Correct
entry succeeds; wrong entry fails. No subsequent action may be executed without a
new reset. If a wrong choice occurs exactly at the adapter deadline, the native
adapter reports a time limit while the outer task reports terminal failure. The
outer choice takes precedence. A deadline without a choice remains truncation;
unexpected native truncation or an unexplained earlier time limit is rejected.

## Executable commands

Run in a CPU environment with the [pinned native source](pusht.md) and compatible
native dependencies. No model weights, GPU allocation or Hub credentials are used.

```bash
python scripts/validate_po_reachability.py --mode construct \
  --report /workspace/metadata/po-construction.json
python scripts/validate_po_reachability.py --mode validate \
  --construction /workspace/metadata/po-construction.json \
  --report /workspace/metadata/po-validation-a.json
python scripts/validate_po_reachability.py --mode validate \
  --construction /workspace/metadata/po-construction.json \
  --compare-report /workspace/metadata/po-validation-a.json \
  --report /workspace/metadata/po-validation-b.json
```

Outputs are exclusive JSON records with source/runtime identities, construction
and replay traces, target correspondence and explicit evidence flags. Preserve
failed attempts; a changed developer recipe is a new construction, not a repaired
score on the old cases. A run report binds selected source files and runtime
versions, not a complete historical dependency lock.

## Observed execution on 2026-09-11

| Check | Observed result | Limit |
|---|---|---|
| Four families, two construction routes each | Block displacement approximately 70/90 units; complete fixed routes | Scripted developer witnesses |
| First validation process | 32 expected endings: 16 correct and 16 wrong; paired observed and probed hidden trajectories matched | Two cue conditions and two fixed routes per family |
| Second validation process | Same 32 cases; exact replay signature against the first | Same Windows host and pinned runtime, not cross-platform determinism |
| Choice exactly at adapter deadline | Two correct and two wrong native cases passed | One family, both routes and cue assignments |
| Deadline without choice | One actual native case truncated without invented success/failure | One bounded zero-action continuation |

Construction took 28.247 seconds; validation A/B took 63.865/69.121 seconds. These
are complete developer process wall times, including rendering and audit work,
not learned policy inference latency. The native stack used SWM0.0.6,
Gymnasium1.3.0, Pygame2.6.1 and Pymunk7.3.0 on local Windows CPU. The selected
Torch2.11.0+cpu/Torchvision0.26.0+cpu import dependencies were isolated from the
workstation's existing environment.

Both validation processes produced replay SHA256
`05a9fc4b555cc4d2af674e8da0b077ff61522b7edd3c56f13ae9fbddd6f85a9e`.
The 50% success count is the **expected result of assigning the same route to
opposite goals**, not a measured neural baseline. No learned memory, reveal
recovery, architecture benefit or model training has been established.

## Data and learning boundary

The [developer family manifest](../data/po_families.md) groups physical aliases
before paired cue expansion. This unit uses three train components, one developer
component and no scientific test component. All four share the same translated
recipe; this split does not establish generalization to unseen task mechanisms.
The collection cue root and descriptor assignment rule are separately registered;
the diagnostic traces cannot simply be relabeled as those dataset episodes.

The descriptor-bound collector subsequently executed 16 new episodes: 12 train
and four developer episodes, grouped into eight cue pairs. It stored 1,968 actual
transitions and 1,984 observations using only the existing learner-array allowlist.
File/content hashes, descriptor/group/split bindings, timing and ending checks
passed. Train normalization used 1,476 actions and 1,488 proprioceptive observations
from the 12 train episodes; developer observations were excluded. The complete
collection took 44.990 seconds. No scientific test partition exists.

The first prospective descriptor used the generic 32-pixel cue ROI, inconsistent
with the witnessed 64-pixel panel. The strict preflight rejects it. The preserved
replacement descriptor uses the exact witnessed ROI; no original diagnostic
traces or old descriptor IDs were relabeled. Collection used the replacement
manifest SHA256 `dfb1932b5757f08fbf50b5ed041e861c049117da614fc2891737612d1b9b980f`.
The resulting episode manifest SHA256 is
`1e9d41bb6a5cea0a83ef50578977df1e1eaf88de1f555df3cbc2bba73bb28cdd`.

The actor image remains `3x288x224`, preserving the native scene and cue strip.
The current mean/query visual pooling and latent path support patch-divisible
rectangles through positional-grid interpolation. The current pixel reconstruction
head remains square. A selected training recipe must explicitly handle that
boundary; collection does not silently crop the cue, resize images or certify the
complete training loop for this new task.

The two recorded routes permit a cue-to-route lookup strategy. This four-family
dataset therefore qualifies cue handling, physical execution and data plumbing;
it cannot establish that learning action-conditioned world dynamics improves
control. Before the main mechanism study, broaden physical states, geometry,
action coverage and observation gaps, and test strong model-free and action-agnostic
controls. A controller whose hidden state merely stores a binary goal is not
automatically evidence of useful dynamics modeling.

Next steps are explicit training preprocessing/objectives and learned reactive,
equal-history and reveal controls. In particular, define cue-inclusive training
history and how the imposed zero-action prefix contributes to the loss; generic
sliding windows must not silently change the information comparison. The eventual
scientific distribution, learner exposure and shared-budget campaign remain unfrozen.
