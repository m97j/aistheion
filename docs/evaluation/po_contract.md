# Partial-observation task proposal and executable shortcut audit

Contract ID: `pusht-po-shortcut-audit-v1-draft`. Diagnostic task ID: `swm-pusht-cue-first-choice-v1-diagnostic`. Status: **native cue-prefix/replay and developer manipulation correct/wrong endings passed; learned memory requirement unvalidated**. This is a proposed model-side developer task under [protocol v1](../protocols/v1/experimental_protocol.md), using the [pinned PushT interface](pusht.md). It does not alter a sibling environment contract or the unchanged author's evaluator. The newer [manipulation witness](po_manipulation.md) adds common-neutral reset isolation, hidden-dynamics checks, actual block movement and first-choice/deadline evidence; the historical checks below retain their original scope.

The checker is in `src/aistheion/environments/po_audit.py`; adversarial synthetic transcript tests are in `tests/test_po_audit.py`. Its output deliberately retains `memory_requirement_validated=false`. The separate `po_pusht.py` producer implements native cue rendering and exclusive first-choice scoring, with synthetic boundary tests in `tests/test_po_pusht.py`. Implemented code is not a native execution or learned-policy result.

## Task proposal

A physical family contains one initial seven-value native state, two reachable goal states with disjoint success regions, a fixed bounded action prefix, a cue rendering asset and a native environment/source identity. Both paired variants use exactly the same family. The cue identifies which of the two goals is currently required. It is shown in a registered image rectangle and then removed. The numeric target and cue assignment remain evaluator-only.

The retained cue must communicate the task, rather than merely naming an opaque identifier the agent cannot ground. The first candidate is a rendered target configuration in a dedicated visual panel, with a common layout and coordinate frame across variants. The producer must record the mapping from each cue image to its target state. Pixel inequality plus a declared cue label does not prove that this semantic mapping is correct; it needs a separate renderer/target correspondence check.

| Treatment | Proposed information schedule |
|---|---|
| Retained cue | One authoritative target cue, followed by a hidden interval and the first free control decision |
| Contradictory update | An initial cue followed by one visibly changed, authoritative target cue; the latest cue determines the goal; then a hidden interval |
| Reveal control | The same target becomes visible at the decision and remains available; separately identified observation treatment |
| Cue-free reactive control | The actual policy consumes only the current permitted observation, with recurrent state and queued plans reset; no cue-containing history is supplied |

An authoritative changed cue is distinct from misleading stale evidence. The two-event proposal tests updating away from old information. It does **not** establish robustness to an unmarked deceptive cue, noisy reliability inference or a hidden change in physical dynamics. Those require separate observable rules and a registered intervention.

Time uses the native 0.1-second control tick. Cue windows are `[start, end)` observation ticks. `decision_tick` is the observation immediately before the first free action. A declared gap of `g` ticks means `decision_tick - last_cue_window.end = g`: elapsed time from the first masked observation to the decision is `0.1*g` seconds, while elapsed time from the last visible cue observation is `0.1*(g+1)` seconds. Reports include both intervals. Developer candidates of 4, 16 and 32 gap ticks are alternatives to inspect before freeze, not an automatic factorial.

Every arm must receive the complete latest authoritative cue within its registered observation history. The checker rejects an insufficient history allowance. An arbitrarily long recurrent state against attention truncated before the cue would change the information comparison.

## Prefix controls and leakage rejection

The first candidate uses a **scripted, cue-independent action prefix** until the first free decision. The actual actor packet consists of `rgb`, `proprio`, `previous_action`, `goal_rgb`, `timestamp` and `step_id`. The persistent `goal_rgb` channel is a zero image. The target is presented only in the timed cue panel. Episode IDs, file names, goal IDs, pair index, seeds, hidden state, rewards, terminal labels and cue labels cannot enter the model packet. History and planner state are model inputs too: the rollout producer must record the exact preprocessing, reset convention and input history, not only this raw observation boundary.

`model_packet(...)` copies permitted data from the existing `ActorObservation` interface and deliberately excludes episode/goal identity. It accepts a rendered image as an explicit argument. It cannot turn a native image containing a target overlay into an overlay-free image. The producer uses an audited renderer that removes the native target everywhere, then adds the permitted panel at the registered ticks. Passing native images through a renamed field does not satisfy the contract.

Source inspection of the pinned `stable-worldmodel==0.0.6` wheel confirms a native `with_target` constructor argument. Goal rendering requires both `variation_space['rendering']['render_goal']` and `with_target`; `with_target=False` passed the bounded actual paired rendering checks described below. The inspected `env.py` SHA256 matches the [existing source pin](pusht.md). Native success uses the joint XY norm below 20 and wrapped angle below pi/9. The checker requires target angles in `[0, 2*pi)` so its geometric separation test uses the same convention.

`audit_pair(...)` rejects:

- Different physical states, proprioception, command/application prefixes or model clocks across a pair.
- A previous action that differs from the preceding applied command; unbounded or silently clipped scripted commands.
- Any extra model field, nonfinite arrays, inconsistent shapes, an ended episode or a prefix missing the decision observation.
- Any nonzero persistent goal image, including an image shared across the pair.
- Any RGB difference outside the panel during a cue, or anywhere during the hidden interval. Goal overlays, cue-dependent backgrounds and object/arm motion therefore cannot pass an exact paired audit.
- A missing visible cue, a changed cue at an unregistered time, noncomplementary pair assignments or a supposed contradictory update that repeats the same cue.
- Two targets whose native success regions overlap or touch.

The last check is necessary but insufficient. **A cue-blind policy can visit both disjoint goals in sequence and succeed under native “eventually reaches the selected goal” scoring.** Target separation alone cannot establish a memory requirement. The candidate task therefore uses an explicit **first-choice rule**: after the free-control boundary, the first observed entry into either registered goal-success region at a scored control tick ends the task; entry into the required region succeeds and entry into the other fails. Like the native endpoint check, this does not inspect continuous crossings between control ticks. A deadline is an additional truncation, not a replacement for this exclusivity rule. This differs from native PushT ending behavior. The new outer `FirstChoiceEvaluator` owns that task identity; the original native evaluator and adapter remain unchanged. Wrong-target ending, deadline/termination precedence and use-after-ending have synthetic tests and subsequent [bounded native manipulation evidence](po_manipulation.md). These executed cases do not establish the learned-control or scientific-distribution gates.

The current checker audits a paired prefix only. It cannot rule out additional files, process state, labels embedded identically in both variants, omitted sensors or a false transcript supplied by a producer. It also does not audit free-action trajectories after the first decision. Producer source/version checks and held-out family/cue assignments are required; passing array equality is not semantic proof of the full system's information contract.

## Seeds, splits and evidence identity

`make_pair_plan(...)` takes separately registered family and cue roots and derives seeds in different deterministic hash domains. Changing the cue root leaves the physical-family seed unchanged. Both members of every pair share the family seed and receive complementary cue assignments; the two-event treatment reverses the initial assignment at the authoritative update. This exact balancing removes a marginal target-frequency advantage within a pair. Domain-separated pseudorandom seeds are an implementation discipline, not a mathematical proof of independence.

Split by physical family before generating cue variants, views, masks or windows. All derived records and both paired members stay in the same partition. Freeze roots, family definitions, producer source, cue assets, mapping, action prefixes and complete episode IDs before final access. Do not choose initial states or deadlines using final-model failures. The checker emits hashes of the transcript, contract, cue plan and evaluator targets; it does not create or validate the family split manifest.

## Acceptance gates before a confirmatory memory claim

| Gate | Required measurement | Failure response |
|---|---|---|
| Native producer and scoring | Repeated-reset and fresh-process paired traces; cue-to-target correspondence; no persistent overlays; first-choice success/failure, ending and deadline tests | Repair producer/task under a new identity; no policy-quality claim |
| Reachability and reveal | A tuned revealed-goal policy reaches both targets over developer families; report target-level success, latency and failed valid episodes | Repair physical feasibility or policy learning before attributing failure to memory |
| Reactive shortcut | Tuned current-observation policies, action-only/proprio-only controls and an open-loop route visiting both targets, using the same horizon and bounded action rule | A viable shortcut invalidates the proposed memory interpretation |
| Equal-history viability | Attention and recurrent controls with identical permitted histories, action/goal access and reset conventions; paired family success and cue-update accuracy | Diagnose learning/optimization or task difficulty; a failing memory model does not itself prove the task is impossible |
| Reveal recovery | Same trained parent under registered hidden/reveal interventions; report paired success change by gap and conflict condition | If revealing the relevant cue does not recover performance, investigate control/grounding failures before claiming a memory-specific deficit |
| Action externalization | Preserve all commanded/applied actions, proprioception, trajectories and queued plans after free control; compare a separately identified free-prefix variant if needed | Bound conclusions to the scripted-prefix task or register a new control that exposes the strategy |

Under exact matched prefixes and a correctly implemented exclusive first-choice endpoint, a deterministic cue-blind policy with matched policy randomness has the same trajectory in each paired world until a choice and can succeed on at most one member. That provides a useful **conditional pair bound of 50%**, not an unconditional guarantee for a trained reactive implementation: a consumed hidden field, cached cue-dependent plan, goal-dependent physics/termination or nondeterministic unpaired execution breaks its assumptions. Test those assumptions on actual traces.

Register the minimum acceptable revealed/equal-history success, the required reveal gain and the permitted reactive deviation before final evaluation, after inspecting developer reachability and variance. Protocol v1's provisional 5-percentage-point practical effect does not automatically become every gate's threshold. Report family-paired intervals and training-seed-level results separately; many episodes from one checkpoint are not independent training replications. No thresholds, final episode count or scientific campaign are frozen by this checker.

## Native execution and next unit

The native diagnostic runner executes retained and contradictory-update cue pairs, repeats them in the same process and optionally compares a previous process's source/config/runtime-bound signature:

```bash
python scripts/validate_po_pusht.py --report /remote/metadata/po-pusht-a.json
python scripts/validate_po_pusht.py \
  --compare-report /remote/metadata/po-pusht-a.json \
  --report /remote/metadata/po-pusht-b.json
```

It requires the same pinned native package environment as the existing PushT runner. It writes JSON metadata only and refuses an existing report path. It records source hashes, package versions, cue image hashes and requested/actual rendered target states, paired actor/state/action audit identities, native transition records and separate task evaluator outcomes. A changed target caused by native reset settling fails cue correspondence; a target reached during the imposed prefix fails task initialization. Infrastructure failures produce a failing report rather than a successful episode.

The renderer preserves the complete native RGB224 scene below a 64-pixel strip and places a 64x64 target map at its top-left. The resulting actor image is CHW 3x288x224. The fixed nearest-neighbor map transform is shared across both targets. The strip is zero during hidden intervals, and persistent goal images remain zero. Any later model resize/tokenization is a separate recorded preprocessing decision; no native pixels are silently cropped here.

The two diagnostic target fixtures keep the block fixed and vary only the agent endpoint. Their scripted prefix and short free continuation use zero actions. This isolates renderer, cue ordering, reset/replay and deadline plumbing. It is **not** the final manipulation task, learned policy, reachability study or a claim that all first-choice endings have executed in native physics. Positive and wrong-target state fixtures in unit tests establish scorer semantics only.

Actual execution on 2026-09-10 completed on one remote Linux host using CPU physics/rendering:

| Bounded check | Observed result | Evidence boundary |
|---|---|---|
| Process A: retained and contradictory-update pairs, followed by same-process repetition | `repeated_reset_exact=true` | Fixed-block/agent-endpoint fixture; scripted prefix and zero-action continuation |
| Process B: new process, same two conditions and repetition | `repeated_reset_exact=true`, `fresh_process_replay_exact=true` against A | Same host/source/config/runtime identity, not cross-platform determinism |
| Native target cue generation and paired hidden-prefix audit | Requested/rendered target correspondence and paired actor/state/action checks passed | These fixtures do not validate a complete developer task distribution |
| Free-control deadline branch | Short native zero-action continuations completed through the registered deadline | Native correct/wrong first-choice endings were not verified by this 2026-09-10 run |

Both processes used family root `103`, cue root `907`, decision tick `18` and free horizon `3`. Each complete process took approximately 2.1 seconds; these timings are bounded diagnostic wall times, not a control-policy latency distribution. The source bundle SHA256 was `b5ebe031f183cc12744c1c0794b5469ff2cbd70245ebbdf3104deccb8cc6e6de`; both process signatures were `c6c922bcafbf52ba970cb2f7ec775411f8e2d3cec4149c3954f8d77d407c07d4`. The reports preserve `trained_policy=false` and `memory_requirement_validated=false`. No learned-control success is implied by a passing infrastructure report.

The subsequent [manipulation validation](po_manipulation.md) executed correct/wrong native endings and developer physical families. Continue with descriptor-bound data and trained reactive, equal-history and reveal controls. The unchanged LeWM published-weight evaluator remains a separate performance reference. Adapting it to timed cues, missing persistent goals or this first-choice rule is an explicitly different comparison that may require matched training. Neither a fake renderer fixture nor an oracle trajectory counts as a learned control result.
