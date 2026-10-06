# Experimental protocol P002 (`aistheion-p002`), living draft

Revision draft-2026-10-05.1. Status: **exploratory phase open; nothing frozen.** Under the [lifecycle](../LIFECYCLE.md), this document is revised as the exploratory units show; every registered unit declares its hypothesis, readings and decision rule before its outcome, and only the confirmatory stage at the end of P002 is frozen (task, model, exposure, seeds, metric, threshold, sealed final set). P002 does not imply a release.

## 1. Question

P001 ([closure](../v1/CLOSURE.md)) answered its four-arm question negatively for one task family and one objective: predictive pretraining under the latent-prediction objective lowered the cue-conditioned first-choice rate by 35 to 41 points on both memory forms, the persistent hybrid belief did not improve over attention history, and the interaction was within threshold. Two things were left open, and they are P002's question:

**Q1 (mechanism).** Why does predictive pretraining under the latent-prediction objective hurt a cue-conditioned policy, and which property of the pretrained representation or of the subsequent behavior cloning carries the loss: cue information absent from the encoder, present in the encoder but absent from the belief at the decision, or present at the decision but unused by the policy head?

**Q2 (conditions).** Under which predictive objective and which task structure does predictive pretraining stop hurting, or help, a memory-dependent policy, and can the task separate a persistent belief from an attention history by design (a gap longer than the attention context) rather than by luck?

Positive, null and negative answers are all legitimate outcomes.

## 2. What P002 inherits and may change

Inherited unchanged unless a unit changes it with a reason: the pushing simulator adapter and physical family recipe, the family-invariant index-symbol cue, the connected-component split rule and failure rules, the behavior-cloning adapter (discretized head, cue register), the freeze-v3 training recipe (three restart cycles, developer-loss checkpoint rule), the content-bound receipt and evaluation tooling, the registration discipline.

Free to change, when a unit's evidence asks for it: the predictive objective (the P001 form is latent prediction with SIGReg and no grounding target; grounded forms with a cue-region-weighted reconstruction or next-frame term, contrastive and cue-retention forms are candidates), the model scale (13.0M is the P001 point; larger configurations are allowed when the data and budget support them), the data scale (600 training episodes was the P001 point), the task structure (gap length, number of decisions per episode, instruction channel), the policy head, the temporal context cap, mixed precision through the fp32 pool path. The 1B unique-parameter cap of P001 stands.

## 3. Exploratory units (planned; each registered before its outcome)

| Unit | Kind | Question it serves | Readings declared at registration |
|---|---|---|---|
| U1 representation diagnostic on the P001 checkpoints | CPU, no training | Q1 | cue and scene separation of the encoder feature, the belief at the decision and the policy logits, per arm and seed, on the 15 selected version-3 checkpoints, the 15 version-2 finals and random initializations; linear probe accuracy of the required target; classification of each pretrained run into absent / lost / unused. Pretraining-end snapshots of P001 were not retained, so the pretrain-end state is read in U2, which saves it |
| U2 predictive objective forms (designed from the U1 outcome `absent`) | GPU, the seeds that collapsed under the latent-prediction objective (1212, 1213) plus 1211, attention arm first | Q1, Q2 | at the pretraining end: the encoder's cue separation against the random initialization and the scratch arm; at the behavior-cloning end: the same probes, the first-command alignment and the developer first-choice S; candidates: cue-region-weighted pixel objective, within-pair contrastive term on the cue frames, initialization-anchored regularizer on the pooled feature's panel response; each against the P001 latent-prediction form on the same seeds; pretraining-end snapshots saved |
| U3 memory-separating task structure | CPU generator work, then GPU pilots | Q2 | a family where the cue-to-decision gap exceeds the attention context, with repeated decisions; tuned reactive and truncated-attention controls; the developer rules of P001 re-registered for the new family |
| U4 scale and compute | GPU | Q2, cost | model and data scale points with measured step time, memory and quality on the same ledgers; bf16 with the fp32 pool path against fp32 |
| Confirmatory | GPU, frozen | Q1 + Q2 | the four-arm matrix on the U3 family with the objective and scale chosen by U1 to U4, three or more seeds, a sealed final set, a threshold frozen from developer variance, a registered rule for non-arriving seeds |

Units may be added, split or dropped; the table is revised with the reason. Executed units and their outcomes: [P002 units](../../training/p002_units.md). U1 (2026-10-05) read `absent`: the latent-prediction objective leaves the encoder's pooled feature cue-blind on 8 of 12 pretrained runs, bimodally by seed, while the belief and the policy are not where the loss sits; U2 is designed against that class. U2 (2026-10-06) read `preserves_and_rescues` for the cue-region-weighted next-frame term through the rolled belief (P16: encoder cue separation at the pretraining end at or above the scratch level on all three seeds, developer S 0.91 / 0.78 / 0.80 against the ungrounded A10's 0.88 / 0.00 / 0.55), `rescues_without_preserving` for the cue-region-weighted reconstruction from the pooled feature (one collapsed seed rescued, the other lost) and `neither` for uniform reconstruction. P16 is the P = 1 objective of record for the confirmatory matrix; U3 (the memory-separating task family) is next, with a two-seed check of P16 on the hybrid arm inside its first pilot. U3 (2026-10-06) separated memory by a model contract (attention window 8, register off) on the P001 corpus and read `design_valid`, `hybrid_not_learnable`, `hybrid_loses`, pretraining `within`: no arm completed routes under that contract, while the hybrid with P16 pretraining carried the cue to the decision (belief separation 1.10 / 1.15) and chose the correct route first on both seeds; the window compounds across two attention layers (effective 15 ticks, so the conflict treatment's second cue stayed reachable) and the register was part of what made the adapter learn routes at all, so the contract, not the backbone, is what failed. The next pilot keeps the register and uses window 6 with the conflict treatment as the memory test.

## 4. Metrics, controls and failure criteria

Primary endpoint as in P001: the required-target first-choice rate under the full-history intervention, macro over treatments, on paired episodes with identical initializations. Controls: tuned reactive (one observation), truncated attention (context shorter than the gap), reveal (learned), cue-free. Secondary: probe separations and accuracies at the encoder, the belief and the logits; developer loss trajectories; step time, memory peaks and compute units per run. The P001 failure table applies; in addition, a task that no arm learns is "not established", not a null result, and a seed that never arrives is reported, never rerun.

## 5. Budget and placement

Compute units at the provider's rate are shared with another project; each GPU unit states its estimate from the P001 ledgers before launch. CPU work runs on Colab CPU runtimes when the local machine is contended. Every GPU line writes per-step ledgers and content-bound receipts to the private store; experiment tracking may be enabled per unit when the credential is forwarded, as an addition to the ledgers, never as the record of truth.

## 6. Publication intent

A paper is written only if P002 (with P001 as its negative baseline) supports a coherent claim about the alignment between predictive objectives and memory-dependent control that holds across at least two task structures and is explained mechanistically; otherwise the results go to the protocol record and the eventual milestone technical report.

Correction (2026-10-05): earlier wording on this page called the P001 pretraining objective a pixel objective; the registered objective is latent prediction (`latent_sigreg`: action-conditioned next-embedding prediction with SIGReg, no pixel or proprioception target), and the configuration group named `pixel` governs only the behavior-cloning stage. The records were never affected.
