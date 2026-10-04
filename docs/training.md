# Training and configuration

`scripts/train.py` composes Hydra configuration groups for model, data, stage, objective, tracking and checkpoint destination. Resolved operational configuration remains under the private output directory. Checkpoint and tracker payloads use a reviewed technical contract containing data/code hashes and numeric settings, not host paths or credentials.

## Implemented stages

| Configuration | Optimized objective | Meaning |
|---|---|---|
| `stage=joint_debug` | RGB/proprioception reconstruction + continuous-action BC | Joint execution baseline |
| `stage=predictive_debug` | RGB/proprioception reconstruction | Predictive plumbing; not a published latent pretraining reproduction |
| `stage=behavior_cloning` | Continuous-action BC | Policy adaptation or scratch BC |
| `stage=latent_pretrain objective=latent_sigreg` | Action-conditioned next-latent MSE + SIGReg | Predictive representation learning, without BC |
| `stage=latent_joint objective=latent_sigreg` | Next-latent MSE + SIGReg + continuous-action BC | Separate joint-training ablation |

Latent stages require a model with a latent projector, such as `model=predictive_small`. The default latent recipe uses an online target and a Gaussian characteristic-function regularizer; stop-gradient and EMA targets, the regularizer coefficient and current-action conditioning are independently configurable. SIGReg runs in FP32 under autocast. The [predictive objective contract](predictive_objective.md) specifies the formula, gradient paths, target updates and collapse diagnostics. This is an implemented research candidate, not a completed official LeWM reproduction or evidence that collapse is prevented on every dataset.

Disabled objective branches do not update their exclusive parameters, including through AdamW decay. Shared perception/belief parameters remain trainable. Text generation/tokenization, reward modeling, RL and preference optimization are not implemented training stages.

The [reset-origin episode path](training/episode_history.md) adds explicit rectangular
RGB, cue-preserving histories, prefix/padding masks and independent proprio/action
normalization. Its streaming policy evaluator measures actual developer rollouts.
This interface does not qualify the small scripted corpus as the main study.

The trainer supports grouped AdamW weight decay, gradient accumulation, gradient clipping, a constant schedule or warmup/cosine decay, CPU FP32/BF16 and CUDA FP32/BF16/FP16. Short CUDA training and exact continuation passed for attention, GRU and hybrid backbones in all three precisions. The latent target variants separately passed FP32/BF16 checks. These are [engineering validations on one GPU/runtime](gpu_validation.md); optimized recurrence kernels, distributed training, compilation, activation checkpointing and asynchronous loading remain outside that evidence.

## Mixed precision and successful updates

The trainer unscales accumulated gradients before clipping. For CUDA FP16, a nonfinite scaled-gradient attempt triggers GradScaler's skipped optimizer step and scale reduction. This follows the public [PyTorch 2.11 AMP behavior](https://docs.pytorch.org/docs/2.11/notes/amp_examples.html#working-with-unscaled-gradients). The repository additionally restores the sampler, RNG and mutable model buffers and retries the same update. Scheduler, EMA and step count advance only after a finite optimizer update. Retry work remains in elapsed time and `retried_transition_frames`.

`amp.init_scale` defaults to 65536 and `amp.max_retries` to 16. A nonfinite forward loss, FP32/BF16 nonfinite gradients or an exhausted retry budget fails the run. Retrying is a bounded recovery policy, not a guarantee that any model supports FP16. One natural hybrid/FP16 overflow was recovered at scale 32768 in the CUDA fixture, with the same recovery timeline after fresh-process resume.

## Repeatable interventions

```shell
python scripts/train.py model.temporal=hybrid run_name=temporal-hybrid
python scripts/train.py model.vision_pool=mean run_name=mean-pool
python scripts/train.py model.fusion=cross_attention run_name=cross-fusion
python scripts/train.py train.accumulation_steps=4 precision=bf16 run_name=accumulation
python scripts/train.py model=predictive_small stage=latent_pretrain objective=latent_sigreg run_name=latent-online
python scripts/train.py model=predictive_small stage=latent_pretrain objective=latent_sigreg model.target_mode=ema run_name=latent-ema
python scripts/train.py -m model.temporal=attention,gru,hybrid seed=0,1
```

The multirun example launches six jobs when executed; it is not a prescribed research campaign. A composed preset can change several factors. For an A/B comparison, inspect the resolved configuration and select only the intended treatment. Different pooling and fusion paths have different parameter costs. Fair tuning and causal interpretation remain protocol requirements.

`train.steps` is the **total number of optimizer updates in this training plan**, including updates before a resume. `train.batch_size × train.accumulation_steps` is the effective window batch size; each window contains `data.context_length` transitions. A cosine schedule is bound to the original total-step plan. Changing that horizon is a new run, not exact continuation.

SIGReg statistics are computed across examples within each microbatch and separately at each time index. Accumulating gradients from several microbatches does not reproduce the regularizer of one pooled batch. Keep microbatch size fixed for a causal objective comparison; the pixel/BC accumulation-equivalence check does not establish SIGReg equivalence.

## Resume and stage transitions

```shell
python scripts/train.py resume=work/runs/RUN/checkpoints/step_00000020 run_name=resumed
python scripts/train.py stage=behavior_cloning weights_from=work/runs/PRETRAIN/checkpoints/step_00000040 run_name=adaptation
```

Exact resume needs the original model, data, preprocessing, batch/accumulation, precision, optimizer, scheduler, seed, stage, development-selection, software/device and source-hash contracts. Keep all original overrides when composing the resumed job. Output is a new directory with an explicit parent reference. Model/optimizer/scaler/scheduler/sampler/RNG state are restored together. A completed total-step plan is rejected.

`weights_from` loads weights into a newly initialized training state. It is the explicit stage-transition path; it neither reuses optimizer history nor claims exact continuation. Architecture incompatibilities fail. Legacy flat model weights have a key migration, but historical changed-code checkpoints cannot establish exact training continuation.

Development selection uses a fixed leading subset of the `dev` windows. `eval_every`, batch size, maximum batches and the full window-index hash are part of the contract. `best` means lowest development objective for that stage and subset. It is not the official control success rate. The final test split is never read for training-time selection.

## Tracking and persistence

```shell
python scripts/train.py tracking=offline run_name=offline-example
```

Offline W&B writes local records. Online W&B and Hub uploads are explicit modes; do not place literal tokens in command-line overrides or YAML. For a remote run, configure `checkpoint=hub`, a repository and a unique run path, supply credentials in the training host's environment, and follow [the snapshot contract](checkpointing.md). Without those settings the defaults remain local. Hub synchronization is synchronous at periodic, best and final snapshots; a failed upload preserves local state and stops the run.

The trainer records data/transfer/compute time, steady-state transitions per second, sampled process RSS and CUDA allocated/reserved peaks when available. Evaluation/tracking/checkpoint time is recorded separately. These costs, initialization and recovery/storage overhead all belong in a real campaign estimate. CPU timings cannot price GPU training, and tiny-model throughput cannot freeze a large configuration.

In the current Hydra profiler, `initialization_seconds` starts after construction of the train/dev datasets and covers model/state/tracker setup. Dataset audit/startup and process launch need a separate wall-clock measurement. RSS sampling and CUDA peak reset begin before optimizer updates, not before process initialization. Report these scopes when producing a full-job cost estimate.

`scripts/run_baseline.py` and the flat `engine.py` import are compatibility entry points for earlier diagnostic workflows; the old CLI retains `.pt` snapshots and its additional-step semantics. New experiments should use `scripts/train.py`. `scripts/evaluate_offline.py` accepts the new snapshot directory or legacy weights for developer-only rollout diagnostics.

Configuration references: [Hydra composition](https://hydra.cc/docs/intro/) and [W&B experiment configuration](https://docs.wandb.ai/models/track/config).
