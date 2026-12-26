# Predictive pretraining, memory and run-level variance in a partially observed pushing task

**Technical report on protocols P001 to P006 of the Aistheion protocol archive**

Version 1.0, 2026-12-27. Repository: <https://github.com/m97j/aistheion> (code under MIT, documentation and records under CC BY 4.0).

**Status.** This is a consolidated account of the closed protocols P001 to P006.
- It is not a release. The P006 closure records that `Aistheion v1` is not cut, because neither of two things exists yet: a settled positive recipe whose seeds narrow the spread on a sealed final set, or a result at a second task structure ([lifecycle](protocols/LIFECYCLE.md)).
- It has not been peer reviewed.

**Sources.**
- Every result number below is taken from a closure record or a unit record.
- Descriptive figures come from the protocol documents and contracts, and the test counts in section 8 from a run of the test suite.
- Where this text and a record differ, the record and its dated correction notes govern.

**Terms.** "Registered" means recorded in the project's own records before any outcome of the reading existed, not filed with an external registry. Most unit records also carry the registration's content hash; the record of P002 U1 states only that its readings were declared before outcomes.

## Abstract

This report consolidates six protocols that study small perception, prediction and action models trained from scratch on one partially observed pushing task. In the task, a transient visual cue names which of two block targets the agent must enter first. The cue disappears before the decision, so a policy has to carry it across a gap.

Every unit of every protocol registered its design, readings and decision rule before its own outcome. The protocol documents were living drafts: units were added to them, with reasons, after earlier outcomes. Three protocols ended in confirmatory stages read on sealed final sets.

The record holds six results:

1. **P001: a bounded negative result.** Action-conditioned latent-prediction pretraining lowered the first-choice rate by 34.7 to 41.0 points against scratch behavior cloning. The persistent hybrid belief did not improve over attention history (memory contrasts −22.9 and −16.7 points, within the threshold), and there was no interaction.
2. **P002: a confirmed null claim.** A cue-preserving next-frame objective does not improve the cue-conditioned first choice at matched exposure, and it costs arrival and route completion.
3. **P003: a mechanistic account of part of that cost, at the visual pool.** Its confirmatory claim was refuted: block-centroid targets do not bring the pretrained policy to the scratch level on conflict route completion. The repair against the next-frame-pretrained policy held.
4. **P004: the pool excluded as the locus of the deficit, and three causes excluded.** The excluded causes are the teacher's sparsity, the step size, and the choice and horizon. What remains is run-level variance of scratch behavior cloning.
5. **P005: the variance located** in closed-loop sensitivity on a connected loss landscape.
6. **P006: a replication of the project's own pilot effect.** Temporal ensembling of a chunked action head, piloted in P005, was replicated on five new seeds:
   - +0.52 route completion under the registered per-execution-selection statistic;
   - +0.433 on identical weights at the final snapshot (descriptive);
   - positive on five of five seeds in both.

   Bounded capacity and convergence readings sit beside it, with no capacity conclusion drawn.

The report also describes the evaluation and record-keeping machinery used throughout. It states the limits of the evidence: one task structure, small models, no recipe whose seeds agree, and a prior-art search that is not complete.

## 1. Introduction

Two questions recur when small embodied policies are trained from pixels.
1. Does a predictive representation-learning stage help a policy that must act on information it no longer sees?
2. How much of an observed difference between two training recipes comes from the recipes, and how much from the spread between runs of the same recipe?

This project fixed one task built to read both questions:
- a cue is shown, then removed;
- the policy must later commit to one of two targets;
- registered failure rules test for cue and clock shortcuts.

The task did not separate the two memory forms by design (P001 closure); P002 separated them by a model contract.

Six protocols then asked, in turn:
- P001: whether predictive pretraining and a persistent belief improve closed-loop control;
- P002: why pretraining hurt, and when it stops hurting;
- P003: whether the visual pool is the locus of the loss;
- P004: whether reserving pool capacity for the cue removes the loss;
- P005: whether the remaining run-level variance yields to averaging or data scale;
- P006: whether width narrows that variance, and whether the one execution-side effect replicates.

Each protocol was allowed to end with a bounded negative result. The closure records state what each one supports and what it does not.

## 2. What this report contributes

The project's rule is that a completed prior-art search precedes any novelty wording. The items below are therefore stated as what the records contain, not as firsts.

1. **A task.** A partially observed cue task built on the pinned PushT simulator. It has a frozen generator, a family split rule, registered failure rules, a scripted teacher, and an evaluator whose closed-loop readings are deterministic per host (section 4).
2. **One method of record.** Six protocols executed under it (section 5):
   - units registered before their outcomes;
   - amendments kept apart from errata;
   - freezes and sealed final sets;
   - letter and substance readings kept apart.
3. **Results and synthesis.** The results summarized in the abstract, with their records (section 6), and a synthesis of what holds across protocols (section 7).
   - The positive finding applies a published execution scheme, ACT's temporal ensemble (Zhao et al.). It replicates the project's own P005 pilot effect on five new seeds.
   - The other findings are negative, mechanistic or methodological, or descriptive without a conclusion (the P006 capacity and convergence readings).
   - All are bounded to this task.
4. **Engineering** (section 8):
   - a tested scratch model and training stack;
   - content-bound checkpoint receipts;
   - a store-resilient remote pipeline for GPU training and CPU closed-loop evaluation;
   - 132 test modules;
   - a record-integrity practice for byte-exact records.

## 3. Related work (non-exhaustive)

**Predictive and joint-embedding objectives for control.**
- Action-conditioned world models that plan on Push-T include DINO-WM (Zhou et al.) and LeWorldModel (Maes et al.). P001's latent-prediction objective implements LeWorldModel's next-embedding prediction with SIGReg. The project's [baseline audit](baselines/lewm_checkpoint.md) loads and evaluates the released LeWorldModel PushT checkpoint as an external reference.
- Work from 2026 reports that joint-embedding predictive objectives can discard fast-changing or exogenous features that matter for control (C. Liu et al.; Karmann et al.; Pendharkar). The prior-art search is meant to place the cue loss recorded in P002 to P004 against that work. Whether the mechanisms are the same is not established here.

**Error amplification in behavior cloning.** Block et al. report that, under minibatch SGD, long-horizon reward swings sharply while the cloning loss barely changes, and that iterate averaging reduces the swings. P005's location of the variance in closed-loop sensitivity is consistent with that report. P005 excluded snapshot averaging but did not test per-step averaging.

**Action chunking and execution.**
- Temporal ensembling of action chunks comes from ACT (Zhao et al.). Diffusion Policy (Chi et al.) samples action chunks generatively.
- Pan et al. attribute the advantage of generative heads to iterative computation and injected noise rather than to multimodality.
- Four lines of work bear on decision-time selection:
  - selection among sampled action chunks (Y. Liu et al.);
  - inference-time steering of robot diffusion policies (Bodmer et al.);
  - particle steering of diffusion models (Singhal et al.);
  - world models that rank a policy's proposals (Qi et al.).
- These works shape the next protocol (section 10). Of them, P006 used only the temporal ensemble.

**Representation convergence.**
- P006's convergence readings test the capacity prediction of the Platonic Representation Hypothesis (Huh et al.), using mutual nearest-neighbour alignment.
- The initialization-variance argument for width comes from Neal et al.
- The width-transfer learning-rate rule is the Adam part of the maximal-update parametrization (G. Yang et al.).

The prior-art search that the roadmap requires before any novelty wording is not complete. Where earlier work reports the same results, this report frames them as replication or extension.

## 4. Setting

### 4.1 Task

The simulator is PushT from `stable-worldmodel==0.0.6`, pinned and audited ([PushT contract](evaluation/pusht.md)).

**Episode.**
- A timed cue panel names one of two reachable block targets.
- The panel disappears, and the agent holds through a hidden interval: a scripted prefix of 18 zero commands.
- The first free decision must enter the required target first. Entering the other target first is a terminal failure.

**Treatments.**
- Retained cue: the cue is shown in window [0, 2), the decision comes at observation 18, and the gap is 16 ticks.
- Contradictory update, the conflict treatment: the cue is shown in windows [0, 2) and [4, 6), and the gap is 12 ticks. The later cue counts.

Since task amendment A3, the cue is a family-invariant index symbol. With that amendment, and with the standardized cue register in the model, the first choice became learnable: adapter selection reads 0.81 ([task contract](data/po_cue_first_choice_corpus.md)).

**Families and episodes.**
- A physical family is one block configuration. It yields four episodes: two treatments times two sides.
- The A3 corpus has 198 families and 792 episodes (600 training, 192 developer).
- A merged corpus adds 470 training-only families, for 2,480 training episodes, with the developer set unchanged. P002 (from U4), P003 and the P004 U1 pilot used it.
- The other units of P004 to P006 used the A3 corpus, except arm D of P005 U1.
- A dense-teacher corpus was built in P004 (P004 task amendment A4): 190 families, 760 episodes.

**Final sets.** Final families are generated only at final access, under the registered failure rule:
- P001: 36 of 48 families, 144 episodes.
- P002: 35 of 48 families, 140 episodes.
- P003: 42 of 48 families, 168 episodes.

Each was built identically by three independent sessions.

**Shortcut checks.** Registered failure rules test for cue or clock shortcuts.
- A tuned reactive policy without the cue must read at or below 0.60 on the developer families. On the P001 final set it scores 0.00.
- An earlier study found a cue-and-clock solution in a predecessor task, and the repair became a gate before any main matrix ([shortcut control](evaluation/po_shortcuts.md)).

**Metrics.**
- The first-choice rate S: the share of episodes in which the required target is entered first, macro-averaged over the two treatments. Chance is 0.5.
- Choice-given-contact under the conflict treatment, read over runs that arrive (at least 10 contacts).
- Arrival.
- Route completion, in two forms.
  - In P002 and P003: conflict route completion.
  - From P004 on: required-target-1 conflict route completion. From P005 U3 on, it is read on half B of the developer families after selection on half A.

### 4.2 Model

A 13.0M-parameter scratch model ([architecture](architecture.md)), in order of the information flow:
- A patch-transformer vision encoder: a convolutional patch projection followed by bidirectional spatial attention blocks.
- Learned-query visual pooling.
- A cue register: a linear projection of the pooled visual feature at the window's first observation, added to every later visual feature before the fusion. The recipe of record standardizes the register.
- Frame-local fusion of the visual feature with proprioception and the previous executed action.
- A causal temporal belief, in one of three forms:
  - attention with rotary positions;
  - a GRU;
  - a hybrid of a gated-delta recurrence and attention. The gated-delta layer is a mechanism reference to S. Yang et al.
- A discretized policy head with 21 bins.
- An action-conditioned latent transition.

Parameter counts:
- 12.58M of the parameters belong to a linear next-frame pixel head that behavior cloning never executes.
- The policy path at width 64 holds 351,978 parameters.

The model is not a language model and makes no foundation-model claim.

### 4.3 Training and selection

Policies are trained by behavior cloning on the scripted teacher's routes. Where an arm has a pretraining stage, it took one of these forms:
- **P001:** latent prediction, `latent_sigreg`: action-conditioned next-embedding prediction with SIGReg.
- **P002:**
  - U2 compared cue-weighted reconstruction (R16), uniform reconstruction (RU) and the cue-preserving next-frame objective P16.
  - The confirmatory stage used P16.
- **P003:** P16 with explicit block-centroid targets. P004's reserved-channel arm reused this form.

The recipe of record since P005 has three parts:
1. The T117 scratch recipe: 1,000 updates at a peak learning rate of 1e-3.
2. The developer-loss snapshot rule: snapshots every 250 updates, keeping the one with the lowest logged developer loss.
3. Closed-loop developer selection among nearby candidates on half A of the developer families, with reporting on half B.

The recipe also requires at least five seeds and reports runs that never reach a loss trough.

### 4.4 Compute placement

Training ran on single-GPU cloud sessions. Closed-loop readings ran on CPU runtimes and on local CPU.
- P005 used about 84 of its 200 exploratory compute units.
- P006 used about 48.8 GPU compute units across two sessions, and about 10.2 compute units for 172 closed-loop readings on CPU runtimes.

The models fit one GPU, and no distributed training was used.

## 5. Method of record

**Registration before outcomes.**
- Each unit's design, readings and decision rule are written into the project's records before its outcome. In most units they are bound by the registration's content hash.
- Registrations are never edited afterwards.

**Amendments and errata.**
- Changes before an outcome are amendments, kept in the unit record.
- Corrections after an outcome are errata.
- Once a record is sealed, an erratum is a dated note beside it, or part of a later unit's record. For example, the P005 U6 erratum is in the P006 U3 record. The sealed record stays unchanged.

**Freezes and sealed final sets.**
- A confirmatory stage freezes its design and builds its final families only at final access.
- It scores each checkpoint once on them. The one repeat (P003, seed 1214, after a client session was lost) is kept beside the first evaluation, which is the reading of record.
- Developer and final evaluations are separate.

**Letter and substance.** When a reading by the letter of a registered rule differs from the substantive reading, both are reported.

**Measurement rules.** These came out of the P004 closure and apply from P005 on:
- at least five seeds;
- snapshots selected by developer loss;
- runs that never reach a loss trough reported;
- from P005 U3, selection on half A of the developer families and reporting on half B.

A roadmap revision of December 2026 added a further rule: a null is reported with its power and bounded to the range and exposure tested.

**Content binding.**
- Every record cites its sources, data and checkpoints by content hash.
- Checkpoints are bound by their manifest hashes, not by store commits ([record integrity](record_integrity.md)).

## 6. Results by protocol

| Protocol | Question | Design and readings | Outcome of record |
|---|---|---|---|
| P001 (2026-09-10 to 10-04) | Does predictive representation learning interact with a persistent belief to improve closed-loop control under partial observation? | Four-arm matrix (pretraining P x memory M), three training seeds, tuned reactive control; threshold of 24.6 points, frozen before final access | `main_effects_only`: a valid, bounded negative result |
| P002 (closed 10-10) | Why did pretraining hurt the cue-conditioned first choice, and when does it stop hurting? | Exploratory units U1 to U4b; confirmatory stage on a sealed final set, five fresh seeds | Claim confirmed: primary key `within` |
| P003 (closed 10-14) | Is the single-query visual pool the locus of the cue loss and route deficit? | Pool diagnostic, token fusion, block-centroid demand; confirmatory stage on a sealed final set | Confirmatory claim refuted on its route key (`hurts`); mechanism recorded |
| P004 (closed 10-21) | Does reserving pool capacity for the cue panel remove the cue loss and the route deficit? | Exploratory throughout; nothing frozen | No claim; the pool closed as the locus; three causes excluded |
| P005 (closed 10-29) | Is the run-level variance reduced by weight averaging or data scale? | Seven exploratory units | No claim; variance located; recipe of record set |
| P006 (closed 12-15) | Does width narrow the spread, and does the ensemble effect replicate? | Units U1 to U3 and the U2 R6 readings; U4 registered and not run | No claim; the temporal-ensemble effect replicated; no capacity conclusion |

### 6.1 P001: predictive pretraining x persistent belief

[Closure](protocols/v1/CLOSURE.md), [main-stage report](results/sensorimotor_v1_main_stage_report.md), [result record](results/final_access_20261004.json).

The four arms crossed predictive pretraining (latent prediction) with the temporal belief (attention history against the persistent hybrid belief). The score is S under the full-history intervention.

Final means:
- A00 0.921 (scratch, attention).
- A10 0.512 (pretrained, attention).
- A01 0.692 (scratch, hybrid).
- A11 0.345 (pretrained, hybrid).
- The reactive control 0.000.

Contrasts against the threshold of 24.6 points:
- Predictive contrasts: -41.0 and -34.7 points, beyond the threshold and with the developer sign.
- Memory contrasts: -22.9 and -16.7 points, within.
- Interaction: +6.2 points, within.

Seed 1212:
- Both pretrained arms collapse on it.
- In the version-2 matrix they read 0.07 and 0.00.
- In the version-3 matrix and on the final set they read 0.00.

Most failures are deadlines rather than wrong first choices. The exceptions on the final set:
- A11 on seed 1213: 40 wrong first choices of 144 episodes.
- A11 on seed 1212: 39.
- A01 on seed 1211: 1.

The P001 closure's sentence on this carries a dated correction note.

The procedure needed three loops beyond the plan:
1. The cue became a family-invariant index symbol, and the reveal control had to be learned.
2. An unreadable first matrix led to a developer-loss checkpoint rule.
3. Final access needed three pre-outcome amendments.

### 6.2 P002: why pretraining hurt

[Closure](protocols/v2/CLOSURE.md), [units](training/p002_units.md).

The exploratory units found:
- The loss sits in the encoder and is seed-bimodal (U1).
- The cue-preserving next-frame objective P16 keeps the cue and rescues collapsed seeds at the P001 size (U2).
- Memory can be separated from attention history by a model contract: an attention window of 6 plus a cue register. At one times the data, the recurrent carry of the last cue exists, and P16 creates it (U3, U3b).
- At four times the data and a fixed update count, the scratch hybrid acquired the carry and P16 collapsed (U4).
- With the exposure scaled with the data, P16's retention was seed-bimodal, and scratch cloning was the strongest condition (U4b).

**Frozen claim.** The claim holds on the index-symbol cue first-choice family under these conditions:
- the memory-separating contract (cue register on, attention window 6);
- four times the P001 training episodes;
- 16,000 stage-1 updates.

Under them, P16 does not improve the hybrid policy's cue-conditioned first choice or its route completion relative to scratch behavior cloning at matched exposure. Its encoder cue retention is seed-dependent.

**Readings on the final set** (five seeds, 1214 to 1218). The claim was confirmed:
- Primary key `pretraining_effect_on_choice`: within. The paired conflict choice-given-contact deltas are 0.00, -0.17 and 0.00 over the three seeds where both arms arrive, mean -5.7 points against the 15-point threshold.
- Arrival: scratch on 5 of 5 seeds, P16 on 3 of 5. The two P16 seeds that do not arrive differ:
  - seed 1214's encoder held no cue at the pretraining end;
  - seed 1216's encoder kept the cue.

  Seed 1217's encoder also held no cue, and it arrives. The P002 closure's sentence on this carries a dated correction note.
- Cue retention at the pretraining end: 3 of 5 seeds.
- Conflict route completion: means 0.78 for scratch against 0.24 for P16.
- Macro S: means 0.73 against 0.20, with P16 below scratch on every seed.

**Reading.** Where P16 arrives, it chooses as well as scratch. Pretraining therefore neither helps nor hurts the memory mechanism itself; it costs arrival and route competence. Behavior cloning alone, given data and exposure, reaches the carry of the last cue across a gap that attention cannot span.

### 6.3 P003: the visual pool

[Closure](protocols/v3/CLOSURE.md), [units](training/p003_units.md).

The exploratory units found:
- The pool turned out to be a near-uniform mean pool. Under predictive pretraining it becomes a capacity contest between the cue, the block code and the next-frame rendering (U1, U3).
- Token fusion made routes worse on every arm (U2).
- Explicit block-centroid targets restored the block code (U3).

**Frozen claim.** Adding the block demand to P16 brings the pretrained hybrid policy to the scratch level on conflict route completion, and repairs it against P16.

**Readings on a sealed final set** (five seeds, 168 episodes). Of the three frozen keys, the first refuted the claim and the other two held:
- Route against scratch: hurts. B - C0 = -0.44, -0.23, +0.01, -0.01 and -0.10, mean -0.15, four of five negative.
- Repair against P16: repaired, mean +0.34. B arrived on 5 of 5 seeds, against 3 of 5 for P16.
- Choice-given-contact: within, at ceiling on every B seed.

**Reading.** The deficit against scratch is carried by the two seeds whose encoder lost the cue in pretraining (-44 and -23 points). On the three cue-retaining seeds it is +1, -1 and -10 points. The pool mechanism is real but is not the whole deficit.

### 6.4 P004: a reserved cue channel and three excluded causes

[Closure](protocols/v4/CLOSURE.md), [units](training/p004_units.md).

**The reserved channel.** It was built in the flatten form: a linear map of the normalized cue-panel tokens.
- It keeps the cue in its slice at initialization and at every retained snapshot of every seed.
- By the letter, K1 reads `persists`, because the whole-pool separation of seed 1214 is 0.63.
- The block code is kept.
- The route deficit remains on one of the two cue-losing seeds.

**Tracing the deficit.** It was traced to the required-target-1 side of the task: the push back after circling the T, which ends in a terminal near miss. Three causes were then excluded in turn:
1. The teacher's sparse burst-and-idle routes. A dense teacher (P004 task amendment A4) leaves completion within 15 points, mean -0.04.
2. The step size. A peak rate of 3e-4 trades the oscillation for underfitting.
3. The choice and the horizon. The choice is correct wherever there is contact, and the first command is aligned.

**What remains** is run-level variance of scratch behavior cloning. The logged developer loss oscillates by two orders of magnitude within a 1,000-update run. Whether a run visits a trough decides its route completion more than any intervention tested.

### 6.5 P005: where the variance lives

[Closure](protocols/v5/CLOSURE.md), [units](training/p005_units.md).

The reference arm C is the T117 recipe on seeds 1214 to 1218. Under closed-loop selection, its half-B required-target-1 conflict route completion reads 0.71, 0.96, 0.29, 0.83 and 0.88 (mean 0.73, sd 0.235).

Seven units then probed the variance:
- **U1.** Averaging the snapshots hurts on all ten runs (-0.61). Four times the data reorders the seeds without narrowing them (-0.18). By the letter, the averaged arm D was a candidate, through a collapsed reading; in substance there was no candidate.
- **U2.** Along the linear path from update 750 to 1,000 there is no developer-loss barrier. Yet the midpoints' route completion differs from the endpoints' by 0.3 to 0.5, at loss differences of 0.001; the registered next rule read K2 hurts. The variance is closed-loop sensitivity on a connected landscape, not basin selection.
- **U3.** Closed-loop selection among nearby candidates rescues the worst seed (0.25 to 0.71) and harms none. It does not halve the spread (0.235 against 0.306). It became part of the recipe of record.
- **U4.** A noisy teacher (amendment A5) at execution noise 0.05 is a head-resolution confound, not a robustness reading.
- **U5.** At noise 0.02, the noisy teacher adds instability, not robustness.
- **U6.** A chunked head executed with the temporal ensemble completes routes where its first-action execution completes none. On identical weights the effect is +0.20 at the final snapshot, a value recomputed in the P006 U3 record; +0.43 is the per-execution-selection statistic.
- **U7.** 2,000 updates do not settle the chunk objective.

The pretraining question could not be re-posed, because no recipe whose seeds agree exists at this model size.

### 6.6 P006: capacity, the ensemble at capacity, convergence

[Closure](protocols/v6/CLOSURE.md), [units](training/p006_units.md).

**U2, capacity.** Widths 64, 256 and 512 were trained on seeds 1219 to 1223, with policy paths of 351,978, 4,799,274 and 18,642,474 parameters, under a width-transfer learning-rate rule.
- Neither wide arm narrowed the half-B spread: sd 0.3797 and 0.3712 against 0.3178.
- Neither raised the mean: W256 is within (-0.075), W512 hurts (-0.250).
- Width 512 missed a developer-loss trough on three of five seeds.
- Without the rule, on two diagnostic seeds, width 512 read higher on both.
- U2's registered rule calls a follow-up, U4, which was registered and not run. By that rule, no capacity conclusion is drawn. At five seeds the spread key has little power.

**U3, the chunked head at capacity (five new seeds).** Temporal ensembling of the chunk-10 head at width 64 replicated:
- +0.5167 under the registered per-execution-selection statistic, positive on five of five seeds.
- +0.4333 on identical weights at the final snapshot (unregistered, descriptive), five of five.
- +0.3667 over all 25 candidates.

The chunk objective settled on one of five runs at both widths.
- By the letter, under the ensemble, the chunked head meets the candidacy wording (mean 0.6833, sd 0.1196).
- Under the matched otherwise branch of the registered rule, it stays a mechanism without a recipe change.

**U1 and U2 R6, convergence (secondary readings).**
- Training lowered cross-seed mutual-nearest-neighbour alignment below that of the random initializations (belief 0.55 against 0.88).
- This training-induced alignment fell with width, counter to the capacity prediction: belief -0.335, -0.354 and -0.422; pooled feature -0.095, -0.257 and -0.317.
- The "competent runs resemble each other" reading was not resolved at any width.

## 7. Synthesis

What the six protocols support, bounded to one task structure, these model sizes, and the data and exposure tested:

1. **Predictive pretraining did not help the cue-conditioned choice.**
   - No predictive pretraining objective tried improved the cloned policy's cue-conditioned choice over scratch cloning at matched exposure. The objectives tried were latent prediction, cue-weighted reconstruction or next-frame prediction, and next-frame prediction with block targets.
   - The pretrained policies lost arrival and route completion.
   - Under P16 alone, the cost also fell on seeds that kept the cue, through a displaced block code (P002; P003 U1).
   - With the block demand added, the remaining deficit against scratch sat on the two seeds whose encoder lost the transient cue (P003).
2. **Memory came from cloning.** The memory mechanism the task requires, carrying the last cue across a gap, emerged from behavior cloning given data and exposure.
3. **The decisive variance is downstream of the loss.**
   - On a connected late-training landscape, a 200-step closed loop amplifies small differences in the one-step command map.
   - The tested interventions on training left this amplification in place or added instability: averaging, data scale, a noisy teacher, a lower learning rate and a longer exposure.
   - In P006, wider runs did not narrow the spread either. This is descriptive, with no capacity conclusion.
4. **The one positive lever acts at execution.**
   - Temporal ensembling of a chunked head moved route completion on two independent seed sets and on identical weights.
   - The scheme is ACT's temporal ensemble. What replicated is the project's own P005 pilot effect, on new seeds.
   - The chunk objective itself did not settle, so the recipe of record is unchanged.
5. **Comparisons need the variance accounted for.**
   - Comparisons of interventions on small imitation policies with few seeds are read through this variance.
   - The measurement rules of section 5 came out of these protocols, and later comparisons were read under them.
   - At five seeds the spread key still has little power (P006).

## 8. Engineering account

- **Stack.** A PyTorch package, `src/aistheion/`, holds:
  - the model, objectives and policy heads;
  - the PushT adapter;
  - the task generator, with validators and policy evaluation;
  - data manifests, training, diagnostics and remote execution.

  It comes with command-line entry points (`scripts/`) and resolved configurations (`configs/`).
- **Tests.** On 2026-12-26, `pytest -q` collected 2,032 tests in 132 test modules: 2,027 passed and 5 skipped.
- **Task tooling.**
  - The generator, split rule, failure rules and scripted teacher run in a fresh process, and replays are exact.
  - The evaluator's closed-loop readings are deterministic per host.
  - Cross-session retraining did not reproduce runs bit for bit; P005 recorded this as a determinism finding.
- **Remote execution.**
  - Source bundles are reproducible, with exclusion rules and defensive extraction, and checkpoint receipts are content-bound ([remote execution](remote_execution.md), [checkpointing](checkpointing.md)).
  - An idle guard watches allocations.
  - From P004 on, pipelines upload each completed run to the store, and a relaunch reuses the stored runs.
  - From P003 on, a lost training session continues exactly from its last stored resume point.
  - Training ran on single-GPU sessions and closed-loop readings on CPU runtimes ([GPU validation](gpu_validation.md), [GPU capacity](gpu_capacity.md)).
- **External reference.** The released LeWorldModel PushT checkpoint was loaded and evaluated under a pinned loading contract ([checkpoint evaluation](baselines/lewm_checkpoint.md)).
- **Records.**
  - Each executed unit has one JSON record under `docs/results/`, holding its readings, bindings and verification.
  - Records are stored byte for byte, and every recorded file hash is over the exact bytes.
  - Edits made before publication changed some recorded files. Public redaction records reconcile earlier citations of their hashes ([record integrity](record_integrity.md)).

## 9. Limitations

- **One task structure.** Every claim holds for one synthetic task structure on one simulator. The P002 closure makes a second task structure the condition for paper intent.
- **Route choice.** The scripted teacher follows one of two recorded routes, so the corpus can be solved by choosing between the two routes from the cue. Whether world dynamics must be learned is decided by the failure rules, not by the collection.
- **Small models.** The policy path is 0.35M parameters at the recipe of record. Capacity was tested only up to width 512, at 1,000 updates.
- **No recipe whose seeds agree.** As a result, the pretraining question cannot be read on a stable recipe (P005). The capacity question has no conclusion for a separate reason: U2's registered rule calls a follow-up (U4) that was registered and not run (P006).
- **The positive finding uses a published technique.** It is not a new method.
- **The prior-art search is not complete.** The related work in section 3 is non-exhaustive.
- **Corpora and checkpoints are private.** They are cited by content hash. The code, configurations, records and documentation are public.
- **Reviews.** All reviews were internal; none is peer review.
- **Commit dates.** They are author-set metadata, and the history was rewritten before publication. Registrations bind their sources by content hash, and the records state the order of registration and outcome ([record integrity](record_integrity.md), Timing).

## 10. Availability and next steps

**Availability.**
- This repository holds the code, configurations, tests, protocol documents, closure records, and one record per executed unit.
- The [protocol index](protocols/README.md) links every protocol, and the [documentation index](README.md) maps the documentation.
- The commands are in [training](training.md), [data](data.md) and [remote execution](remote_execution.md).
- Checkpoints and corpora live in a private store, bound by manifest hashes. The [P001 replication package](results/replication_package_20261004.json) lists its artifacts as access on request.
- The documents and records of the P001 development line before the main stage, on which no protocol claim rests, are kept in the private workspace. The [project record](project_record.md) summarizes them.

**Next steps.** The [roadmap](roadmap.md) places these steps; none is registered yet:
- generative action heads and decision-time selection under partial observability, read against a per-step weight average and the discretized chunked head;
- then a second task structure.

`Aistheion v1` is cut only when a release criterion holds.

## References

- A. Block, D. J. Foster, A. Krishnamurthy, M. Simchowitz and C. Zhang, *Butterfly Effects of SGD Noise: Error Amplification in Behavior Cloning and Autoregression*, ICLR 2024. [arXiv:2310.11428](https://arxiv.org/abs/2310.11428)
- T. Z. Zhao, V. Kumar, S. Levine and C. Finn, *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, 2023. [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)
- C. Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023. [arXiv:2303.04137](https://arxiv.org/abs/2303.04137)
- C. Pan et al., *Much Ado About Noising: Dispelling the Myths of Generative Robotic Control*, ICLR 2026. [arXiv:2512.01809](https://arxiv.org/abs/2512.01809)
- Y. Liu et al., *Bidirectional Decoding: Improving Action Chunking via Guided Test-Time Sampling*, 2024. [arXiv:2408.17355](https://arxiv.org/abs/2408.17355)
- S. Bodmer, R. Rickenbach, R. Zurbrügg, M. N. Zeilinger and C. Jones, *MOSAIC: Mode- and Support-Aware Inference-Time Control of Robot Diffusion Models*, 2026. [arXiv:2610.17001](https://arxiv.org/abs/2610.17001)
- R. Singhal et al., *A General Framework for Inference-time Scaling and Steering of Diffusion Models*, 2025. [arXiv:2501.06848](https://arxiv.org/abs/2501.06848)
- H. Qi, H. Yin, A. Zhu, Y. Du and H. Yang, *Inference-Time Enhancement of Generative Robot Policies via Predictive World Modeling*, IEEE Robotics and Automation Letters, 2025. [arXiv:2502.00622](https://arxiv.org/abs/2502.00622)
- G. Zhou, H. Pan, Y. LeCun and L. Pinto, *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*, 2024. [arXiv:2411.04983](https://arxiv.org/abs/2411.04983)
- L. Maes, Q. Le Lidec, D. Scieur, Y. LeCun and R. Balestriero, *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*, 2026. [arXiv:2603.19312](https://arxiv.org/abs/2603.19312)
- C. Liu et al., *Temporally Centered SIGReg Improves LeWorldModel Representations for Robot Policy Learning*, 2026. [arXiv:2607.26924](https://arxiv.org/abs/2607.26924)
- M. Karmann et al., *MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space*, 2026. [arXiv:2609.23881](https://arxiv.org/abs/2609.23881)
- A. Pendharkar, *Predictive Objectives Discard Exogenous Control-Relevant Features: A Controlled Mechanistic Study*, 2026. [arXiv:2606.30068](https://arxiv.org/abs/2606.30068)
- M. Huh, B. Cheung, T. Wang and P. Isola, *The Platonic Representation Hypothesis*, ICML 2024. [arXiv:2405.07987](https://arxiv.org/abs/2405.07987)
- B. Neal et al., *A Modern Take on the Bias-Variance Tradeoff in Neural Networks*, 2018. [arXiv:1810.08591](https://arxiv.org/abs/1810.08591)
- G. Yang et al., *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer*, 2022. [arXiv:2203.03466](https://arxiv.org/abs/2203.03466)
- S. Yang, J. Kautz and A. Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, ICLR 2025. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)

The protocol documents cite further sources for their designs. One example is the permutation calibration used by P006's convergence instruments ([P006 protocol](protocols/v6/experimental_protocol.md)).
