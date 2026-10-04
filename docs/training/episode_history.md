# Reset-origin learning and developer control

The PO developer corpus uses RGB `[3,288,224]`: an unresized 224-pixel scene
and a separate 64-pixel cue panel. `model.image_height` and `model.image_size`
declare height and width explicitly. Both must be divisible by the patch size.
An inactive pixel decoder is bypassed during BC, but its retained parameters
still count toward the complete system size.

## History and targets

`data=po_developer` selects `ResetEpisodeDataset`. Each item starts at the actual
episode reset and includes every observation through its final transition.
The configured 192-transition capacity is a right-padding limit, not permission
to truncate an episode. Longer episodes fail intake. The initial previous-action
input is zero; later inputs are the preceding executed action.

The first 18 actions are an externally scripted wait. Their observations remain
in the causal history, including the disappearing or conflicting cue. Their BC
and predictive losses are excluded. Boolean masks distinguish real transitions,
real observations, BC targets and predictive targets. Padding never contributes
to a target loss or representation diagnostic. Tests perturb padding and verify
identical valid losses and gradients.

Proprioception uses moments fit on training episodes only. The bounded action
commands remain in their original coordinates; action z-scores are not silently
fed to the bounded policy head. Both choices, the reset origin, loss masks and
capacity belong to the exact-resume `sequence_contract`.

```shell
python scripts/train.py model=po_developer data=po_developer stage=behavior_cloning
```

This command uses CPU/local defaults. It is a developer workflow, not the
registered GPU recipe or the confirmatory campaign.

## Optional episode cache

Set `data.cache_max_bytes` to a nonnegative integer to enable a per-dataset LRU
cache; zero disables it. Use `+data.cache_max_bytes=268435456` when the selected
Hydra data configuration does not declare the field. Both window and reset-origin
datasets cache verified raw arrays, retaining uint8 RGB. On a miss, the exact
compressed bytes decoded are checked against the episode manifest hash. Cached
arrays are read-only, and returned tensors have independent storage. Source
files must remain immutable during a run.

The limit covers resident raw array buffers; transient decoding and Python
metadata are additional memory. Oversize episodes bypass the cache. Train and
developer datasets have separate budgets. Their final hit/miss/load/eviction and
resident-byte counters appear in `profile.json` as `train_episode_cache` and
`dev_episode_cache`. The budget belongs to the resume contract; cache contents
are not checkpointed. A cold cache after exact resume preserves learner results.

A bounded CPU check of 32 fixed public-data windows measured approximately
4.29x faster warm retrieval with identical output hashes when the working set fit
the cache. This measures dataset retrieval only, **not GPU training speedup**;
random-epoch hit rate and end-to-end throughput require separate measurements.

## Reduction and representation statistics

BC and prediction MSE use valid target transitions. Training accumulation averages
the individual microbatch means; with unequal episode lengths this is not the
same as pooling all transition errors across accumulated microbatches. Keep this
sampling and weighting contract fixed across comparison arms.

Developer selection pools each MSE component by its target count and reconstructs
the weighted total afterward. Other diagnostics, including the nonlinear SIGReg
microbatch statistic, remain episode-weighted batch summaries. This distinction
prevents padding or a batch partition from silently changing the reported BC MSE.

For reset-origin latent learning, SIGReg uses observation times that are valid
for **every** example in the current microbatch. Cue-prefix observations remain
eligible. This preserves an across-example statistic at each time; it does not
turn correlated time points into independent examples. Longer episodes can have
additional predictive targets without additional common-time regularization.
Pairs with identical physical images provide poor marginal diversity for that
regularizer. The sixteen scripted developer episodes therefore cannot qualify
substantive predictive learning on their own.

`train.save_initial=true` additionally stores a step-zero snapshot and developer
measurement. For Hydra configurations that do not declare the field, use
`+train.save_initial=true`. The initial evaluation preserves training RNG state;
its checkpoint/evaluation cost is reported separately. The developer SIGReg
draws still depend on the saved training RNG position. Fix a separate selection
projection seed before confirmatory use; deterministic diagnostic evaluation is
available through the script below.

## Closed-loop evaluation

```shell
python scripts/evaluate_po_policy.py --snapshot SNAPSHOT_DIRECTORY \
  --episode-manifest EPISODE_MANIFEST --family-manifest FAMILY_MANIFEST \
  --output NEW_REPORT.json --free-horizon 155 \
  --interventions full reset_at_decision --device cuda
```

The evaluator strictly binds safe model weights to the data and normalization
contract. Its actor sees only RGB, proprioception and previously applied actions.
It preserves the neutral physical reset and exclusive first-choice success,
wrong-choice failure and deadline semantics. It never loads trainer pickle state.

`full` preserves history from reset. `reset_at_decision` clears memory after the
cue; `current_only` clears it before every observation. `visible_latest_cue` is
an explicit visual oracle intervention with different information access. These
diagnostics are not equally informed training arms. A 155-action free horizon
plus the 18-action prefix matches the longest actual training episode, 173.
The 192 padded capacity does not establish trained experience at that duration.

The tiny corpus has four physical configurations and two scripted route types.
Loss reduction or success on it cannot rule out cue-to-route or clock shortcuts.
Broader states, action coverage, observation-gap treatments, tuned model-free
controls and an independent final partition remain necessary for the main study.

## Public-data predictive diagnostics

The separate [public pretraining path](../data/public_pretraining_path.md) can
execute without PraxWorld. `scripts/qualify_predictive_learning.py` compares an
owned latent checkpoint against persistence in the same target coordinate system,
records covariance/effective rank and tests zero/shuffled candidate-action inputs.
An optional step-zero snapshot exposes changes in representation scale.

The evaluator uses developer windows and train-only moments. Its temporary
train/dev manifest view does not open test payloads; prior full-corpus structural
audits did inspect the converted files. Candidate-action substitutions hold the
recorded history fixed. They are input-sensitivity diagnostics, not physical
counterfactual observations or separately trained action-agnostic baselines.
No script automatically certifies learning competence from lower loss.
