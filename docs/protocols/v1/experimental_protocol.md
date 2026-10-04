# Experimental protocol v1

Protocol ID: `sensorimotor-v1`. Revision: `draft-2026-09-11.8`. Status: **DRAFT — confirmatory campaign not frozen**.

This study connects scratch perception, temporal belief, action-conditioned prediction and control. The protocol defines scientific work; it does not certify completed baseline reproduction, environment integration or learning stages. A bounded GPU correctness/profile run may proceed under its own run contract while the scientific freeze remains open.

## 1. Model family and question

One repository owns a family of scratch sensorimotor models. Architecture variants, sizes, stages and protocols have separate identifiers; a protocol version is not a new repository or model family. The long-term direction includes understanding, generating and acting in interactive worlds, with justified language or other modality interfaces. Robotics is an initial experimental domain, not the permanent limit of the family. Developing a general language model, simulator and planner from scratch is not a prerequisite.

**Primary question:** Under the same permitted observation/action history and explicitly accounted data exposure and compute, when does action-conditioned predictive representation learning interact with persistent hybrid belief to improve closed-loop control under partial observation? Which observation gaps, conflicting new evidence and action-coverage conditions preserve or remove that benefit?

“Belief” means a learned history summary, not an automatically calibrated probability distribution, sufficient statistic or Bayes-optimal estimator.

| Candidate question | Decision |
|---|---|
| Predictive learning × persistent memory, evaluated through PO control | Primary; one four-arm interaction study is the working confirmatory design |
| Persistent versus changing latent information under a regularizer | Mechanism follow-up or replacement study; select its treatment explicitly |
| Residual/optimizer design × memory stability and cost | Conditional alternative after a measured optimization problem; not an added factorial |

A nontrivial combination analysis, failure characterization, objective improvement or justified new mechanism can be a contribution. New theorems are welcome when useful, but not mandatory. Novelty does not follow from component names, implementation or lower loss. Positive, null and negative results are legitimate outcomes of valid comparisons.

## 2. Status and evidence levels

| Level | Supported scope | Not established |
|---|---|---|
| Existing engineering implementation | Scratch patch transformer; attention/GRU/eager hybrid; configurable fusion; reconstruction and BC; provenance and checkpoint tooling | Faithful published baseline or trained foundation model |
| Engineering execution | CPU regression, CUDA precision/gradient/information-flow checks, fresh-process exact recovery and private Hub roundtrip | PO control or architectural superiority |
| Atomic objective implementation | Next-latent MSE plus SIGReg; online, stopped-gradient and EMA targets checked on CUDA | Full LeWM architecture/data/planner fidelity or useful representations before measurement |
| Bounded author/environment execution | Original LeWM trainer48 updates, own-object checkpoint roundtrip, original two-episode CEM evaluation, adapter exact recovery and native physical replay | Trained control performance, full published reproduction or PO memory necessity |
| Official checkpoint reference | Strict 303-tensor loading and predeclared source 50-case evaluation: 48 successes; native PO cue-prefix/replay checks separately passed | Scratch learning competence, paper training-seed statistics or a validated scientific PO task |
| Developer manipulation execution | Four translated upright-T families; correct/wrong first-choice and deadline edges, common-neutral reset and exact paired/fresh-process replay | Learned memory utility, general manipulation coverage or a held-out scientific test |
| Developer PO collection | Sixteen newly collected descriptor-bound scripted episodes, 12 train/4 dev/0 test; allowed arrays and train-only statistics audited | Useful scratch learning or evidence that dynamics modeling beats cue-to-route lookup |
| Reset-history CUDA learning qualification | Attention/GRU BF16 gradients, exact complete-state HF recovery and native learned-policy execution | Forty BC updates gave no developer successes; this is not a strong trained control |
| Public-data scratch pilot | A 1,000-update, 12.2M-parameter run on 144 train episodes completed with durable checkpoints | Projected variance contracted and prediction lost to persistence; useful predictive learning did not pass |
| Shortcut execution | Train-only cue retrieval plus clock replay solved 4/4 developer cases | This tiny task cannot establish a need for learned dynamics; the four cases share one physical family |
| Capacity measurement | Real RGB96 developer data, separate-process CUDA profiling; architecture/configuration recorded per candidate | Matched scaling laws, convergence, final scale or campaign freeze |
| Versioned protocol | RQ, contracts, baseline selection, gates and failure rules | Completed experiments or fixed final scale |
| Confirmatory evidence | Requires the freeze package and independent registered runs below | General-purpose transfer, real-robot performance or peer review without separate evidence |

Report atomic-objective implementation/tests with the exact run's source hash and evidence. This document does not infer completion from concurrent development. See current [architecture](../../architecture.md), [training](../../training.md), [data](../../data.md) and [checkpointing](../../checkpointing.md).

## 3. Scientific anchors and fidelity gate

**Selected scratch predictive anchor: LeWorldModel (LeWM).** Keep its upstream model/data/planning reproduction separate from an equal-history adaptation for the mechanism study. LeWM learns next embeddings and a Gaussian latent regularizer jointly from pixels; the paper's reported size/time are not this project's measured cost. [Paper v3](https://arxiv.org/abs/2603.19312v3), [official source snapshot](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac)

The initial audit inspected `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`, whose current loader uses Lance. The selected first author-data path is the last inspected HDF5 recipe, `35d4eee6bf559d6c6930c4a55c1f1fba41030039`. It specifies RGB224, scratch ViT-tiny width 192, history 3, batch 128, BF16, AdamW and SIGReg weight 0.09 with 17 knots/1024 projections. Frame skip 5 retains all five raw actions per model tick. These are fidelity inputs, not an instruction to launch 100 epochs or a frozen research recipe. [Selected training config](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/config/train/lewm.yaml), [selected data config](https://github.com/lucas-maes/le-wm/blob/35d4eee6bf559d6c6930c4a55c1f1fba41030039/config/train/data/pusht.yaml)

The pinned 13,136,247,974-byte archive has now been SHA-verified and decoded to a raw 46,300,921,856-byte HDF5 file. Its pixels require the Blosc HDF5 filter in addition to the outer Zstandard decoder. Source episode metadata and bounded pixel/numeric samples pass after filter registration: 18,685 episodes and 2,336,736 RGB224 rows. This is a bounded data audit, not a scan of every pixel, a leakage-controlled split or a scientific reproduction. [Artifact](https://huggingface.co/datasets/quentinll/lewm-pusht/tree/655cd446b9929369d7d406001da85c15d1457850), [fidelity record](../../baselines/lewm.md)

The HDF5 path uses inspected `stable-worldmodel==0.0.6` and `stable-pretraining==0.1.6` interfaces; their bounded original trainer, callback and native environment/evaluator paths now execute on the recorded runtime, but this is not a complete dependency lock. Unused inherited-package conflicts are retained in environment metadata. Newer `0.1.1`/`0.1.8` packages from the initial scan remain separate candidates. The original recipe fits numeric statistics before a clip-level random split, which can put overlapping windows from the same episode in train and validation. Retain this property only in a clearly labeled author-recipe run; use train-only statistics and disjoint source families for the mechanism study. [Fidelity details and wheel hashes](../../baselines/lewm.md)

| Baseline | Role and acceptance condition |
|---|---|
| Official LeWM checkpoint + upstream PushT/MPC | Published-checkpoint evaluation reference. Pin checkpoint revision/hash, constructor, preprocessing, normalization, data, goals, action timing and planner. Validate loading and the registered evaluator; report uncertainty and failure traces. This does not reproduce training or identify an architecture effect. |
| Source-faithful LeWM training implementation | Verify objective, gradients, data, microbatch statistics, schedule and recovery. A registered substantive scratch learning pilot must demonstrate learning competence before its retrained model is called a strong baseline. |
| Equal-history LeWM-derived attention | Principal architecture control, trained from scratch under matched study conditions. Disclose deviations including proprioception, previous actions, longer history, causal backbone and policy adapter; official weights cannot substitute for this control. |
| Scratch attention and GRU with BC | Engineering and classical recurrent references. Tune them; beating a weak GRU is insufficient. |
| Scratch Diffusion Policy | Strong action-learning control candidate: original visual recipe first, separately named matched-information adaptation next. The current deterministic MLP is not its published diffusion policy. |
| Large public pretrained model | External performance reference with pretraining, goal/oracle access and runtime cost disclosed; cannot identify the scratch architecture's causal effect. |

[Diffusion Policy official recipes](https://github.com/real-stanford/diffusion_policy), [paper](https://arxiv.org/abs/2303.04137)

The fidelity record labels every component `exact / adapted / omitted / unresolved`, linking evidence. Do not multiply all references into every scale/seed cell. LeWM evaluation fidelity, substantive scratch learning and one selected strong control comparison take priority; additional full algorithm reproductions consume the same exploration envelope.

### Distinct reproduction gates

1. **Checkpoint evaluation fidelity:** use the official released weights when compatible, with strict tensor loading. A serialization-only conversion must preserve every state tensor exactly; transformations of tensor values/layout, constructor or computation additionally require output-parity checks against the identified reference. Preserve the source evaluator's information and action contract. Register the episode list/count, metric and any reference tolerance before viewing its scores. A small execution check is not published-score reproduction. The completed safetensors check establishes state equality; reconstructed-model output parity and historical-runtime numerical parity were not measured.
2. **Training implementation fidelity:** retain source/objective/data/scheduler/gradient and complete recovery checks. These establish execution correctness under recorded conditions; 48 updates inside a 13,933-update warmup do not demonstrate learning competence.
3. **Scratch learning competence:** run a bounded, registered learning curve with meaningful optimization and developer control evaluation. Require non-collapse, prediction relative to persistence/action-agnostic controls, valid action sensitivity and useful control adaptation. A shortened schedule is an explicit adaptation. An undertrained comparator cannot pass merely because an official model scores well elsewhere.
4. **Matched-condition training:** train the selected attention and hybrid arms from random initialization with the common corpus, family/episode split, train-only statistics, information history, policy interface, exposure accounting and comparable tuning opportunity in section 7. Published weights are excluded from these scratch causal arms.
5. **Conditional author-training reproduction:** allocate a full or convergence-reaching source-faithful run when claiming published training/compute reproduction, studying the original recipe itself, estimating its training-seed variability, lacking a compatible complete checkpoint, or resolving a material discrepancy that requires retraining. Diagnose loading, preprocessing and evaluation first. Register the purpose, acceptance condition and shared-budget charge before such a run.

The official checkpoint is available in the [model repository](https://huggingface.co/quentinll/lewm-pusht), distinct from the same-named dataset repository. Its presence changes the external-reference acquisition path; it does not remove gates 2–4. PO-contract construction and scratch pipeline development may proceed alongside reference evaluation. Confirmatory claims still require the relevant gates and freeze package. See the [checkpoint evaluation path](../../baselines/lewm_checkpoint.md).

## 4. Data, provenance and splits

| Source | Use | Boundary |
|---|---|---|
| Current LeRobot PushT24, RGB32 | Ingestion, loss, precision and recovery diagnostics | Internal 16/4/4 episode split; not the original PushT benchmark or LeWM corpus |
| LeRobot PushT206, RGB96 | Real-data capacity/throughput probes and bounded scratch learning pilots | Internal 144/31/31 episode split, source/decoder/timestamp checks; not an official control score or a frozen multimodal mixture |
| Author-released LeWM PushT | Predictive/planning fidelity reference | Revision `655cd446b9929369d7d406001da85c15d1457850`; archive/codec and bounded schema samples verified; short original training/evaluation and a separate official-checkpoint 50-case reference executed; independent study split, useful scratch learning and confirmatory evaluation remain open |
| Native environment trajectories | Controlled PO train/developer/final tasks after environment gate | Record backend, intervention and collection policy; a proposal does not supply data |
| Original LIBERO | External robot-control candidate | Preserve original task/init/action/success semantics and separate scores |
| LIBERO-Mem | External memory-suitability candidate | Audit oracle subgoals, object IDs, segmentation and pretrained components; validation is not automatically untouched final test |

See [current provenance](../../data.md), [LeWM data](https://huggingface.co/datasets/quentinll/lewm-pusht/tree/655cd446b9929369d7d406001da85c15d1457850), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), and [LIBERO-Mem](https://libero-mem.github.io/). ManiSkill is a possible native robotics collection backend; installation or one demonstrated task is not the research distribution. [Official demonstration interface](https://maniskill.readthedocs.io/en/latest/user_guide/datasets/demos.html)

**PraxWorld is not a prerequisite for the first public-data learning stage or the
independent native PushT control path.** The [public-data execution plan](../../data/public_pretraining_path.md)
starts with the pinned local LeRobot corpus and retains a larger LeWM route.
There is no frozen broad VLM/VLA multimodal mixture. Adding robot/language sources
requires explicit action semantics, modality pairing, provenance and split checks;
data volume alone does not establish suitability or closed-loop evaluation.

This is not a public-data-only protocol. Targeted physically executed simulation
data, interactive evaluation and a qualified later policy-improvement stage may
enter v1 under the [environment admission policy](../../integration/environment_boundary.md).
PraxWorld is the intended separate owner of reusable environment production and
verification once implemented; the current pinned model-side PushT adapter is
preserved. A needed, unsupported backend capability requires one bounded producer
slice before its corresponding corpus/claim is frozen, not completion of a broad
environment framework before all model work. Actual executed transitions and
state-forced re-rendering have different provenance and fidelity claims.

Manifests record source URL/revision, artifact hash/size, license evidence, collector/policy/checkpoint, environment/task/assets/controller versions, scene/object/embodiment groups, seeds, calibration, action units/ranges, physics/control rates, sensor timestamps and transformation hashes. Unknown facts remain unknown. Preserve code/data license labels separately and resolve conflicting exact-artifact attribution before redistribution.

Split source trajectories and scene/task/collection families **before** windowing, normalization and augmentation. Camera views, re-encodings, interventions and counterfactual branches of one source family stay together. Preserve official splits. Fit normalization and probes on train only. Audit exact hashes, near duplicates and family provenance; different bytes do not prove independence.

At control time t, the actor receives permitted observations/proprioception through t, executed actions strictly before t and explicitly permitted goals. Current/candidate action enters the transition after belief construction. Future observations/expert actions, hidden state and success/oracle labels cannot enter the actor. `obs[T+1]` and `actions[T]` describe actual transitions: never invent a last observation or cross an auto-reset boundary.

## 5. PO action/evaluation contract

The first native unit is RGB + proprioception → applied action → aligned trace. A proposed ManiSkill StackCube replay can validate this interface; ordinary StackCube success does not establish memory necessity. The environment project supplies actual capability evidence. The following controlled PO task is a **proposal requiring runtime validation**:

- A balanced cue identifies a later target or hidden property, then disappears while the physical task continues. Later evidence can confirm or contradict it. Pair physical states and cue/intervention seeds.
- Candidate developer gaps are 4, 16 and 32 control ticks, also reported in seconds. Select final gaps using developer data. Gaps exceeding allowed history are information-limit diagnostics, not fair memory advantages.
- Match scene/proprioception/action prefixes during cue presentation where feasible. Audit arm pose, past actions, object position, timing and background for cue encoding. If actions can externalize the cue, measure that strategy or revise the task explicitly.
- Show a tuned reactive policy lacks a shortcut, an equal-history policy is viable, and revealing the cue restores performance. Match mask/goal access across arms. Occlusion alone does not prove memory necessity.

Complete this contract before scientific training:

The concrete [paired PO shortcut-audit proposal](../../evaluation/po_contract.md)
now implements a timed cue panel, zero persistent goal channel, matched scripted
prefixes and adversarial transcript checks. Bounded native rendering/reset and
fresh-process replay passed for diagnostic fixtures; memory necessity and the
scientific task distribution remain unvalidated. Native eventual-success scoring
allows a cue-blind route to visit both targets in sequence; the proposed
exclusive first-choice endpoint is a **new task/scoring amendment**. Its scorer
is implemented, and [four developer manipulation families](../../evaluation/po_manipulation.md)
passed native correct/wrong endings and deadline-edge checks. Learned controls
and the scientific distribution remain unvalidated. A common-neutral reset
separates goal assignment from native initialization physics. These producer
changes do not alter the author's evaluator or a sibling environment contract.
Freeze the scientific task before its confirmatory learning campaign.

| Field | Required value/validation |
|---|---|
| Observation allowlist | Cameras, proprio fields/units, optional goal/mask; deny hidden state/oracle labels |
| Action semantics | Space/controller ID, absolute/delta command, reference frame, clipping, gripper units, duration/latency; retain commanded and applied actions |
| Clock/alignment | Physics/control dt, sensor time, frame skip/hold; assert `o_t → a_t → o_(t+1)` per vector slot |
| Episode ending | Separate success/failure, termination, truncation and infrastructure errors; final observation distinct from next reset |
| History | Same permitted prefix/window W, first previous-action convention and reset/burn-in across arms; no unbounded recurrence against truncated attention |
| Training state | Window reset/state carry, BPTT truncation, burn-in, detach schedule; match evaluation or label extrapolation separately |
| Perturbations | Visibility/cue schedule, stale evidence, sensor/dynamics shifts, train/dev/final support and separate RNG |
| Reproducibility | Repeated reset, new-process prefix replay, vector partial-reset isolation, supported restore mode and numeric/image/event tolerances |
| Scoring | Pinned success evaluator/horizon/action count/exclusions; do not discard difficult valid episodes |
| Final access | Immutable task/init/episode lists and hashes; no final-driven tuning or difficulty construction |

`agent_action` and administrator `world_intervention` are distinct. Interventions record authority, time, affected state/rule versions, observations and restoration scope; unsupported changes remain unsupported. Native simulation, real recordings, learned rollouts and program execution have distinct `source_kind` values. Model-generated futures are not independent ground truth.

Original LIBERO, LIBERO-Mem and custom PO-LIBERO have separate names/tables. Verify renderer, camera orientation, controller, normalization, reset stabilization, goals and success against the selected source. A converter/stub does not establish simulator evaluation. Simulation transfer is not real-robot evidence; shared physics engines do not establish independent-engine transfer.

## 6. Architecture and learning contract

The working architecture is scratch visual tokens → frame-local RGB/proprio/previous-action fusion → causal belief → action-conditioned latent transition, with a common policy adapter. Spatial size/depth/resolution, fusion, temporal order, residual design and optimizer are explicit treatments. A convolutional patch projection followed by spatial attention is a patch transformer; temporal attention is not a language model without language data/tokenization/heads/objective.

The first latent objective follows the LeWM form:

```text
z_t = E_theta(o_t)
b_t = B_theta(o_<=t, proprio_<=t, a_<t)
z_hat_(t+1) = D_theta(b_t, a_t)
L = mean ||z_hat_(t+1) - z_(t+1)||^2 + lambda * SIGReg(z)
```

The default objective-aligned variant uses joint online target gradients without target detach/EMA, following the selected source's loss convention. This repository's perception/fusion/belief architecture differs, so objective fidelity is not full LeWM reproduction. Match regularizer time/batch axes, projection sampling, normalization and integration to the pinned source; log independent trajectories per batch. [Training loss](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/train.py), [SIGReg module](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py)

Target detach, EMA and temporal centering are separate interventions with explicit parameter counts, update schedules, projection RNG and checkpoint state. A temporal-centering reimplementation remains paper-based while official code is unavailable. [TC-LeWM project, accessed 2026-09-10](https://ryuuchou17.github.io/tclewm/)

The atomic implementation selects `ObjectiveConfig.name=latent_sigreg`, `sigreg_weight=0.09`, `sigreg_knots=17`, `sigreg_projections=1024`, and enabled current-action conditioning. Model options include latent/projector dimensions and `target_mode=online|stopgrad|ema`; these are alternatives, not a scheduled grid. The online mode is the default. EMA copies the vision/projector, updates once per successful predictive optimizer update and belongs in parameter/memory and resume accounting. Reductions use FP32. A per-frame LayerNorm projector replaces upstream BatchNorm to avoid cross-example target information entering the causal training path; this is an explicit architectural adaptation, not source fidelity. `stage=latent_pretrain` uses the registered latent objective, followed by explicit `weights_from` for the matched BC stage. See [the implemented objective](../../predictive_objective.md).

SIGReg is nonlinear across the actual microbatch, with at least two examples required. Gradient accumulation is not equivalent to computing it on the concatenated effective batch. Match and report microbatch size, independent trajectory count, accumulation and developer singleton-batch exclusions. Random projection sampling and EMA counters are resumable state. A latent-only run leaves debug pixel/proprioception heads untrained: the current pixel-goal planner cannot establish its planning utility. Use matched BC evaluation, or the implemented [latent-goal planner](../../latent_control.md) after validating permitted goals and actual environment rollouts. Its passing numerical/interface checks do not establish control success.

Future-image prediction is temporal representation learning, not automatically text–image or audio–action alignment. Cross-modal alignment requires identified paired modalities, pairing/negative/regularization rules, loss weights, missing-modality behavior and measured transfer. Feature fusion alone does not supply that evidence.

| Stage | Entry, work and exit gate |
|---|---|
| Correctness | Audit data/causality and reference loss math; verify active/disabled gradients, precision and sampler/RNG/optimizer recovery. Exit after real short optimization and reproducible continuation; no quality claim. |
| Predictive pretraining | Use pinned train-only experiences and selected prediction/regularization. Exit after non-collapse, valid action sensitivity, prediction versus persistence and viable frozen/finetuned control adaptation; loss alone is insufficient. |
| Adaptation / mid-training | Initialize from identified parent weights. Match BC adapter, labeled data, action horizon and tuning. Use “mid-training” only for an actual specified task/domain/mixture transition; distinguish frozen and finetuned encoders. |
| Policy post-training | Enter after reward/success/rollout/recovery contracts pass. Select one bounded improvement method suitable for the action distribution. Register online/offline interaction, replay, clipping/KL/value/advantage details and compare against the same BC parent at matched data/compute. A stage name does not implement RL. |
| Language/action or other modalities | Require paired data, tokenizer/continuous-action representation, routing, losses and separate language/control metrics. Extend through a bounded amendment; no mandatory generic LLM or every-modality project. |

The full-pipeline direction is retained while each stage has a real task and acceptance test. Novelty is not confined to post-training: data, pretraining objectives, representation geometry, architecture, gradient routing and evaluation may change the result. Do not add stages merely to fill a checklist.

## 7. Main design, tuning and ablations

P is selected predictive pretraining; M is persistent hybrid memory. Keep the policy adapter, allowed information, preprocessing and unselected modules fixed.

| Arm | Memory | Learning |
|---|---|---|
| A00 | Attention history | Scratch BC |
| A10 | Same attention history | Predictive pretraining → matched BC |
| A01 | Hybrid, same allowed history | Scratch BC |
| A11 | Same hybrid | Same predictive pretraining → matched BC |

For higher-is-better control score S, report predictive effects `S10-S00`, `S11-S01`, memory effects `S01-S00`, `S11-S10`, and interaction `I=S11-S10-S01+S00`. Omitting A01 prevents identifying the interaction. A policy-head change is not silently included in P/M.

For the primary equal-exposure matrix, use a common source corpus with the same available action labels. Freeze `N_pre` and `N_adapt` observation-window exposures: P=1 uses predictive learning for `N_pre` then BC for `N_adapt`; P=0 uses BC for both portions, with the same optimizer-reset boundary and matched window sampling. Thus every arm sees `N_pre + N_adapt` windows; the first portion's objective changes. Record repeated source episodes and valid transitions, not only update counts. A study adding unlabeled data unavailable to BC is a separately named data-availability comparison, not this equal-exposure estimand.

A secondary compute-matched schedule accounts for all phases and may change exposure. Parameter count, FLOPs, elapsed time and memory need not match simultaneously. Report mismatches instead of claiming all are equal.

Developer tuning has comparable per-arm search/time caps, registered candidates and a selection metric. Equal opportunity does not require the same learning rate. Register failed/diverged/early-stopped runs. Shared pretraining parents require explicit lineage/correlated-seed accounting and are charged once.

Choose at most one additional mechanism study from temporal centering, visual/fusion design, temporal order/gates or optimizer/residual design after diagnostics justify it. Its budget replaces other exploration. Memory reset, action shuffle, missing proprioception and stale cues are evaluation interventions, not retrained baselines. Pretrained references are a separate evidence class.

Compare the common policy adapter with a strong action-distribution baseline on developer data. If a deterministic head averages incompatible actions, repair the shared adapter before interpreting memory effects. Diffusion/flow heads are not automatically multiplied into every experiment.

## 8. Metrics and failure criteria

**Primary endpoint:** macro-averaged paired closed-loop success over the frozen PO tasks, using identical environment initializations across arms. Report task-level scores, per-training-seed contrasts/interaction and corresponding fully observed scores. The provisional practical effect is 5 percentage points; freeze the threshold and evaluation count from developer variance/task utility before final access.

Training seeds, not episodes, are independent units for architecture claims. A working plan starts with three independent full-pipeline seeds; measured cost/variance determines the final count. Pair evaluation episodes within seeds and show seed-level uncertainty. Thousands of rollouts from one checkpoint do not create independent training replications. With few seeds, report unstable uncertainty; within-seed bootstrap alone cannot establish a precise population effect.

Secondary endpoints: multi-horizon rollout error versus persistence/action-agnostic prediction; action sensitivity under valid matched interventions; frozen train-fitted hidden-state probes; latent variance/effective rank and persistent/residual components; proper/calibration scores only for defined probabilistic outputs; valid transitions/success per cost; p50/p90 policy/planner latency; cache bytes; GPU allocated/reserved peaks and recovery loss. Raw latent MSE across independently rescaled representations is not directly comparable.

| Failure class | Decision |
|---|---|
| Leakage, invalid transition, nonfinite update or broken recovery | Invalidate affected runs, preserve evidence and fix under new source/run identity |
| No memory requirement or shortcut/reactive ceiling | Repair task with developer data; no memory claim |
| Worse than persistence or action-insensitive prediction | Prediction failure; inspect alignment/objective before scaling |
| Better representation/probes without reliable control benefit | No support for control usefulness; report dissociation |
| Hybrid benefit equally present in FO and PO | Insufficient evidence for a specific memory explanation; inspect capacity/optimization confounds |
| No useful reproducible effect against tuned control | Null/negative within tested conditions; do not relabel exploratory wins as confirmatory |
| Benefit only in one task/backend | Bound the claim; no cross-domain/real-robot generalization |

Show infrastructure failures separately from valid task failures. Predefine retries/exclusions; selective retries or discarded simulator failures cannot inflate success.

### Developer decisions from the first learning pilots

The [public-data learning record](../../training/public_learning_pilots.md) reports
the executed pilot and its failure boundary. A variance-floor objective is one
explicit exploratory amendment selected after observing contraction. It adds the
VICReg-style standard-deviation term to the existing objective; it does not claim
full VICReg, faithful LeWM training or a new method. Preserve the baseline and
register the new source, configuration and budget before its outcomes. Higher
variance alone cannot qualify useful dynamics, and raw MSE across independently
rescaled representations is not an architecture comparison.

The [cue-and-clock result](../../evaluation/po_shortcuts.md) requires task repair
before the main interaction study. Broaden developer physical/trajectory coverage
and test feedback-dependent manipulation against the same shortcut and strong
reactive/recurrent controls. Register the task generator and failure rules before
scores; do not retain only cases on which a favored model wins. A valid task may
still yield a null predictive-learning effect. These are scientific gates within
this repository, not a dependency on completing PraxWorld.

## 9. Scale, profiling and freeze package

The approximately 0.4M RGB32 model is a correctness fixture. Development may use substantially larger models; final confirmation is capped at **1B unique total parameter elements**. Count vision, fusion, temporal model, dynamics, policy, projectors, embeddings, retained disabled heads and separate target/EMA networks, including frozen learned components. Count distinct parameter objects once; report optimizer/activation memory separately. Account for an external large planner separately rather than hiding it in a scratch-system claim.

Small/medium comparisons and selected larger confirmation are separate jobs. No document authorizes all scales × factors × seeds. Existing width/depth JSON files are profiler candidates, not published recipes or fit guarantees. Final scale need not fill the cap; it must support the question, credible repetition and learning exposure.

Required real-host evidence before final freeze:

1. Exact GPU SKU/count/VRAM, CPU/RAM/storage, driver/CUDA/PyTorch/kernel versions and source/config/data hashes; no CPU-to-GPU or single-to-multi-GPU extrapolation.
2. At least 30 steady optimizer updates after explicit warmup on the chosen real pipeline/configuration, including data wait, transfer, forward/backward/optimizer time; retain distributions and peaks, not the fastest step.
3. Evaluation throughput, full startup/data-preparation wall time, checkpoint encoding, HF upload/receipt and interrupted fresh-process recovery. Weights/trainer state remain on training-host spool and designated checkpoint store; retrieve reviewed metadata/logs locally.
4. Finite gradients and precision/reference agreement for the selected CUDA path. Compare recovered continuation under the declared numeric tolerance/state contract.
5. One unique-job ledger: pretraining parents, adaptation, tuning, confirmation, evaluation, failed/retried jobs, setup/idle, storage/transfer and fees. Reserve other workloads within the shared ceiling; compute units are a finite shared pool.

DDP/FSDP, optimized recurrence, compilation and sharded checkpoints require their own validation. Two 80GB devices do not automatically form one 160GB pool. Static byte estimates or allocated GPUs are not throughput/memory measurements.

The freeze artifact requires these currently unresolved values:

```yaml
protocol_id: sensorimotor-v1
protocol_revision: draft-2026-09-11.8
status: draft
source_snapshot_sha256: null
upstream_fidelity_record: null
published_checkpoint_evaluation_record: null
scratch_learning_competence_record: null
matched_control_training_contract: null
author_training_reproduction_decision: null
dataset_manifest_sha256: null
split_and_task_contract_sha256: null
actor_action_history_contract_sha256: null
primary_metric_and_effect_threshold: null
baseline_and_arm_resolved_configs: null
pretraining_and_adaptation_exposure: null
model_unique_parameter_count: null
cuda_profile_and_resume_evidence: null
independent_training_seeds: null
evaluation_initializations: null
unique_job_ledger_sha256: null
shared_budget_reservations: null
final_access_policy: null
```

Freeze only when fields reference validated artifacts. The campaign checker aids accounting but does not establish task/baseline validity. Outcome-changing edits after freeze require a reason, affected-run list and new immutable protocol identity/hash. A passing GPU smoke is compatible with a draft campaign.

## 10. Repository interfaces and next execution units

This repository owns scratch perception/belief/dynamics/generation/policy, model-side conversion, training and checkpoints. The environment project owns native/learned backend adapters, task definitions, sensing/action/reset semantics, collection and execution evaluation. A separate pretrained-base research repository owns its post-trained models/reasoning/planning studies. Each can be evaluated independently; no serial chain through all projects is required.

Estimated-belief bridges label estimates, supporting observation interval, reference frame, uncertainty/unknown/conflict semantics, goal and environment version. Serializing privileged state does not make it an estimate. Stubs/local policies support integration development but do not prove sibling connections. Existing sibling contracts remain unchanged until adopted and verified there.

Environment verifier outcomes certify only the registered task under that backend.
They do not automatically certify real-world correctness or complete model
post-training. Preserve independent verifier versions, oracle/actor separation,
train/dev/final access and adversarial boundary tests. The current first-choice
scorer has execution evidence; RL/policy-improvement integration remains unbuilt.

Next executable units:

The [reset-origin training/evaluation implementation](../../training/episode_history.md)
preserves the complete rectangular cue observation, excludes scripted-prefix and
padding targets, and binds separate proprio/action normalization into recovery.
The execution path passed bounded CUDA qualification. The first public-data
learning pilot and the cue-and-clock control exposed failures that must be
addressed before the main study. The sixteen scripted episodes remain a developer
fixture; they are not the scientific corpus, final test or evidence for dynamics
necessity.

1. Preserve the completed atomic CUDA/gradient/recovery checks and short real-data profiles as engineering evidence. Extend profiling to the selected scientific configuration and the steady-step/overhead requirements above after selection.
2. Preserve the completed bounded original trainer/checkpoint/MPC execution and adapter exact recovery in the [fidelity record](../../baselines/lewm.md), alongside the separate [official 50-case external reference](../../baselines/lewm_checkpoint.md). Diagnose the failed scratch learning pilot using fixed developer selections, representation statistics and persistence/action controls. Qualify the selected remedy before episode-separated matched adaptation. A complete original training campaign is conditional under section 3, not a universal serial prerequisite.
3. Continue from the validated [native RGB/proprio/action/replay path](../../evaluation/pusht.md). Resolve original unclipped CEM actions versus a bounded-action adaptation, then validate memory necessity, cue-conflict/observation-gap treatments and external-suite suitability without final access.
4. Select the common policy adapter, objective, history and limited developer matrix; measure the actual research configuration.
5. Freeze one shared-budget campaign and execute its small/medium study and selected larger confirmation. Add policy improvement or language/modality work through its own evidence gate.

A technical report can present protocols, fidelity, valid comparisons, negative results and reproducible artifacts once they exist. A model-family name or preprint does not replace that evidence.
