# Scratch training and pipeline scope

The current author-model **training adapter is an execution wrapper, not LoRA, a bottleneck adapter layer or parameter-efficient fine-tuning**. It connects a randomly initialized author architecture to explicit data order, optimization, evaluation and checkpoint recovery. It does not download a pretrained model. The original trainer reference and this wrapper are separately labeled because their execution semantics differ.

Two model paths serve different purposes:

- **Upstream reference:** validate the official released LeWM checkpoint under its source evaluator, separately from source-training implementation checks and a substantive scratch learning pilot. Matched-condition research controls are retrained; a published checkpoint cannot replace them. A full original training campaign is conditional on the claim or unresolved discrepancy, as specified by the [reproduction gates](protocols/v1/experimental_protocol.md#distinct-reproduction-gates). Matching a reference does not make it the final project contribution.
- **Repository research model:** scratch visual tokens, modality fusion, causal attention/GRU/hybrid belief, action-conditioned dynamics and configurable objectives/heads. This path is the subject of the registered mechanism study and can evolve through justified design changes. It is not a language model merely because its temporal stack contains attention.

Loading a checkpoint trained by this project for its next stage is a stage transition. Further optimizing that same model during task adaptation can accurately be called fine-tuning; that is compatible with a pipeline whose pretraining started from random weights. It is different from using somebody else's pretrained VLM/VLA as the research backbone.

## Current completion boundary

The [v1 protocol](protocols/v1/experimental_protocol.md) includes preparation gates and a primary scientific comparison. Current work has executed its **correctness, baseline-fidelity and environment-interface preparation**, not the frozen four-arm main comparison. Forty-eight early warmup updates are actual optimization but are not completed representation pretraining. No trained foundation-model quality claim follows from them.

| Pipeline area | Current implementation/evidence | Remaining work |
|---|---|---|
| Data preparation | Revision/hash/schema audits, sequence construction, source/developer splits; 16 descriptor-bound native PO developer episodes with audited train-only statistics | Final scientific corpus/family splits, broader task coverage and appropriately registered learning exposure |
| Tokenization/representation | Learned visual patch projection and continuous proprio/action representations | Text tokenizer, learned discrete action/visual codebook and paired language data are not implemented; choose them only for a concrete model/data interface |
| Architecture | Scratch configurable perception/fusion/belief/dynamics/policy; separately pinned original baseline | Select and improve the actual research architecture using matched controls and measured failure conditions |
| Training loop | Optimizer, precision, accumulation, schedules, stateful recovery, HF/W&B interfaces; actual single-GPU checks | Scientific stage recipes, long-run behavior and any justified distributed implementation |
| Pretraining | Latent prediction/regularization code and bounded scratch updates | Registered learning exposure, non-collapse and useful-control evidence |
| Mid-training/adaptation | Behavior-cloning objective and identified-parent weight transition | A specified task/domain/mixture transition with real data and matched adaptation comparisons |
| Post-training | Protocol entry criteria | Policy-improvement RL or another justified improvement method is not implemented or executed |
| Evaluation | Offline diagnostics, original two-case CEM execution, separate official-checkpoint 48/50 external reference, native physical replay, four developer manipulation families and correct/wrong first-choice/deadline diagnostics | Valid scientific PO tasks, trained strong controls, untouched evaluation, multi-seed inference and failure analysis |
| Release/deployment | Versioned source/config/checkpoint transport foundations | Serving/export compatibility, model/data documentation and an actual authorized release |

A visual patch tokenizer is not a trained text tokenizer. Continuous actions do not require discretization by definition. A language/action or wider multimodal model needs an explicit representation choice, paired data, losses and modality-specific evaluation; those are substantial missing implementations rather than completed stages hidden behind the word adapter.

## Relationship between v1 and the full pipeline

The primary v1 comparison isolates predictive learning and persistent memory through matched behavior-cloning/control evaluation. It can produce a valid scientific result before every full-pipeline stage exists. Conversely, that scientific result alone does not complete the intended foundation-model pipeline.

V1 already describes predictive pretraining, actual adaptation/mid-training and policy post-training gates. These are **planned stages, not executed stages**. Language/other modality work is a bounded amendment contingent on data and task suitability. The project does not require a new protocol or repository before implementing these stages, and full scratch development is not reserved exclusively for a later v2. A later major scientific question or changed frozen contract can receive a new protocol identity within the same model-family repository.

Track scientific-study completion and pipeline implementation separately. Prioritize a validated task and a genuinely trained scratch model after the current finite preparation gate; do not turn reference checking into an unbounded catalog of models. One predictive anchor and a selected strong action-learning control are the initial baseline priorities. The shared compute budget and measured training/evaluation cost determine the permitted expansion, without silently treating unimplemented stages as complete.
