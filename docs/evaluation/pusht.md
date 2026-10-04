# Pinned PushT execution contract

Contract ID: `swm-pusht-live-v1`. Status on 2026-09-10: implemented, 24 fixture boundary tests passed, actual native reset/replay and learned-CEM execution validated on one Linux G4 host. **This contract is not the primary partial-observation task and does not establish that memory is necessary.** It is a model-side execution adapter; no sibling environment repository contract is amended.

The first independent control path uses the PushT environment and original CEM/policy modules from `stable-worldmodel==0.0.6`. The [published wheel](https://pypi.org/project/stable-worldmodel/0.0.6/#files) has SHA256 `90601307b3430436d617a5134579089414a1f98eab1dfb6aeabf36ea7f46ff4d`. The implementation checks installed package version and source hashes for the environment, spaces, renderer utilities, policy and CEM before use. Runtime package versions belong in every report. A package pin alone is not a full environment lock.

## Information, action and episode boundary

| Field | Concrete contract |
|---|---|
| Actor observation | Live CHW uint8 RGB224; agent x/y and velocity x/y; episode/tick and elapsed control timestamp. Observation arrays are copied and read-only. |
| Permitted goal | A separate RGB goal image and provenance/identity. No numeric goal state enters the policy interface. |
| Evaluator only | Full seven-value simulator state, numeric goal state, native reward/distance and success. These records are separate from actor payloads and cannot be used as unspecified supervision. |
| Action | Two relative agent-target offsets. The simulator computes `PD_target = agent_position + 100 * applied_action`, then performs ten physics updates. This is not an absolute XY command, actuator torque or expert action label. |
| Bounds | The environment declares `[-1,1]` but its step function does not clip. The normal adapter rejects violations. Explicit `upstream_unclipped` mode preserves finite original-policy commands and records violations; it is a different action contract. |
| Timing | Physics dt 0.01 seconds; control dt 0.1 seconds. One supplied raw action executes for one control tick. The reported clock begins after reset's internal settling operations. |
| Alignment | Every record links `o_t`, the command, float32 applied command and `o_(t+1)` in the same episode. The recorded PD target is derived from pre-action proprioception and the pinned controller equation. |
| Ending | Native termination is checked against the native success evaluator. The explicit adapter horizon adds truncation only if success has not terminated the episode. Final observation is retained; no implicit reset occurs. |
| Recovery | Repeated reset plus action-prefix replay is testable. Snapshot restoration, vector partial reset and cross-platform determinism are unsupported/unverified. |

The pinned success rule is **joint agent/block position error below 20 canvas units and wrapped block-angle error below pi/9**. Reward is negative full state-vector distance. It is not the coverage-based success score used by some other PushT implementations. Inspect the exact release source rather than transferring a similarly named benchmark's score definition. [Selected author evaluation](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/eval.py)

Invalid/nonfinite sensor values, evaluator disagreement, unexpected auto-reset and backend exceptions fail the run. Partial valid traces and infrastructure errors are preserved when the runner has entered an episode; they are not counted as successful task episodes. The positive evaluator fixture deliberately resets start and goal to the same known state. It tests ending semantics and is excluded from random/learned control performance.

## Native execution checks

Use an isolated Linux environment with the pinned package, compatible Torch/Torchvision, Gymnasium, Pygame, Pymunk and OpenCV. Resolve and capture the full runtime rather than installing all simulator extras unnecessarily. The script selects Pygame's dummy video driver; GPU rendering is not required for this 2D environment. Source inspection does not verify compatibility with every newer Pymunk release.

```bash
python scripts/validate_pusht_env.py --mode replay --steps 10 \
  --report /remote/metadata/pusht-replay-a.json
python scripts/validate_pusht_env.py --mode replay --steps 10 \
  --compare-report /remote/metadata/pusht-replay-a.json \
  --report /remote/metadata/pusht-replay-b.json
```

Each invocation repeats a seeded bounded action prefix and compares RGB hashes, proprioception, applied actions, clock, native state/reward/events and ending flags. The second invocation additionally checks report/source/config/runtime identity and exact transcript agreement against the first process. Passing this test supports that process/host/config only. It does not establish vector independence, snapshot recovery, a trained policy or PO validity. The script refuses existing report paths and writes metadata only.

The actual 2026-09-10 run used `stable-worldmodel==0.0.6`, Pymunk 7.3.0, Gymnasium 1.3.0, Pygame 2.6.1 and OpenCV 5.0.0.93 on a Linux host with an RTX PRO 6000 Blackwell Server Edition. Ten-step physical trajectories passed repeated-reset and fresh-process exact transcript comparison. RGB hashes, numeric observations, applied commands, evaluator records and ending flags agreed under the registered identity checks. This 2D simulator path uses CPU physics/rendering; the G4 GPU was used for the learned model. Hosting the simulator on a GPU machine does not turn the physics check into GPU-physics evidence.

## Learned LeWM/CEM bridge

`LeWMCEMPolicy` calls the unchanged release's `CEMSolver` and `WorldModelPolicy`, with the safe exported JEPA model's original `get_cost`. The actor inputs reaching that model are explicitly restricted to `pixels`, `goal` and an action placeholder/history. Candidate actions enter the model's predicted transition, not its observed history. Full state and evaluator labels never pass through this interface.

The original config uses horizon5, receding horizon5, action block5, 300 candidates, 30 iterations and 30 elites. It observes one current image and executes a queued block of25 raw actions between plans; an action block retains five distinct commands, not a repeated or averaged command. The original solver samples unbounded Gaussians and does not clamp; the bridge preserves this behavior and logs actual out-of-Box actions. Smaller candidate/iteration settings or a shorter receding horizon are explicitly reported engineering adaptations. [Pinned config](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/config/eval/pusht.yaml), [pinned solver settings](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/config/eval/solver/cem.yaml)

```bash
python scripts/validate_pusht_env.py --mode lewm-cem \
  --snapshot /remote/runs/author-adapter/checkpoints/step_00000048 \
  --source-dir /remote/upstream/le-wm-hdf5 \
  --eval-stats-hdf5 /remote/data/pusht_expert_train.h5 \
  --steps 30 --report /remote/metadata/lewm-native-cem.json
```

The optional HDF5 argument fits the original evaluator's `StandardScaler` to all finite source action rows, using population variance and excluding NaN rows. This differs from the selected training recipe's FP32/unbiased standard deviation. Omitting that option uses persisted training statistics and explicitly labels the adaptation. The safe model loader retains checkpoint/source identity; no arbitrary Python checkpoint pickle is loaded.

This runner uses live RGB after a native reset, gives the actor a separately permitted goal image, and stops on the first termination. The original `World.evaluate_from_dataset` instead constructs start/goal pairs from the recorded corpus, calls privileged state setters, substitutes a recorded first image, and runs its own fixed-budget loop. Therefore **using the original model, CEM and policy here does not reproduce the complete original evaluator**. A few optimization updates followed by finite actions establish closed-loop plumbing, not model usefulness.

## Observed execution and remaining evidence

| Actual execution on 2026-09-10 | Supported conclusion | Remaining boundary |
|---|---|---|
| Native repeated reset and fresh-process replay, 10 physical steps | Exact observation/action/evaluator transcript under the recorded host/source/config | No snapshot restoration, vector partial reset, cross-platform or long-prefix guarantee |
| Native learned-CEM rollout, 30 raw environment steps from the 48-update adapter checkpoint | Actual model costs, original CEM/policy calls and physical actions complete without an infrastructure error; the single episode ends by time-limit truncation without success | A validation pass is not task success, useful learned dynamics or model convergence |
| Original CEM settings: 300 samples, 30 iterations, 30 elites, horizon5/receding5/action block5 | Two plans executed 60 learned-cost calls covering 18,000 candidate sequences | The native reset and episode-loop contract still differs from the original dataset evaluator |
| Separate original dataset-evaluator run, two episodes, 48-update warmup checkpoint | The original dataset initialization/evaluation path executed and reported 0/2 successes | Two failures from a warmup checkpoint do not estimate converged baseline quality or a comparative effect |

Keep the native rollout and original dataset evaluator in separate result records. The two paths use distinct initialization/observation/ending procedures and checkpoint lineage; their results cannot be merged into one success rate. Neither execution freezes a scientific evaluation distribution or supports a PO-control improvement claim. Converged baseline training, a registered developer tolerance/failure distribution and paired model comparisons remain unverified.

The native trace records **12 of 30 applied commands outside the declared `[-1,1]` Box**. The explicit `upstream_unclipped` mode retained them, matching the source's behavior; no clipping was introduced after observing the result. A bounded-action main-study adaptation must register its action transformation and use the same rule across arms before comparison. Its score cannot be mixed with this unbounded source-policy check.

The two actual planning calls took approximately 2.123 and 1.751 seconds; the complete 30-step native trajectory took approximately 3.971 seconds. These are bounded execution measurements from one short-checkpoint episode, not a latency distribution or throughput estimate for a trained campaign. The exact upstream evaluator separately retained its 50-step budget and source goal-offset procedure while reducing the episode count to two.

Collected metadata identities, retained separately from model tensors:

| Report | SHA256 |
|---|---|
| Native fresh-process replay | `5806eb7bafb132b85334d38c56c3c8734bdfcff694109db5e822bc59d3d92298` |
| Native learned CEM | `f0be7fd9ddb194bc2b2eec8f173287a98f72951931f006054ed691bd86f70605` |
| Original dataset evaluator | `086021d815aea81b17308d9dfe212dd1d4ecc57b4d0a760a220d357ea3577e8b` |

## Primary PO acceptance gate

The [concrete paired shortcut-audit proposal](po_contract.md) adds executable
adversarial checks for timed cues, actual actor packets and matched physical
prefixes. Its proposed exclusive first-choice endpoint addresses sequential
visits to both goals under eventual-success scoring. This remains a new task
proposal; the native evaluator and the historical results above are unchanged.

The proposed cue/delay/contradictory-evidence task in the [v1 protocol](../protocols/v1/experimental_protocol.md#5-po-actionevaluation-contract) remains unvalidated. Before accepting it, freeze a task-specific actor allowlist, permitted goal, cue/mask timing in seconds and ticks, reset/distribution seeds, independent intervention RNG and ending semantics. Measure reactive shortcuts, equal-history viability and cue-reveal recovery. Check whether actions, proprioception, object pose, background or timing externalize the cue. Paired physical states and hidden cues are a proposal until the actual environment supplies them.

The schema boundary is necessary but does not prove semantic information equality. In particular, a persistent goal image can reveal the hidden cue or its answer after the observation cue disappears. Audit the RGB/goal content, rendered target overlays and proprioceptive/action prefixes in paired cases; masking a field name alone is insufficient. The original LeWM model uses RGB/goal images, while the general adapter also permits proprioception. A main-study comparison must explicitly match the channels actually consumed, available history/reset convention and goal access across arms; the unchanged author baseline remains a separately labeled reference.

The next PO unit is a concrete task/cue proposal with paired developer initializations and a shortcut audit, followed by real reactive, equal-history and cue-reveal executions. Do not begin the confirmatory four-arm campaign until that task passes. The current success/termination tests establish the native execution contract, not this unresolved information-requirement gate.

The current environment integration makes that next task audit executable without assuming a PraxWorld or planner connection. A future native robotics adapter can preserve the envelope while retaining its own controller units and task distribution. A validated PushT trace does not validate ManiSkill, LIBERO, a memory task or real-robot transfer.
