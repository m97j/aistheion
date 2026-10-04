# Action-conditioned latent pretraining

The `latent_sigreg` objective implements one-step next-embedding prediction plus
the single-device SIGReg statistic used by [LeWorldModel's official training
code](https://github.com/lucas-maes/le-wm/blob/main/train.py) and
[regularizer implementation](https://github.com/lucas-maes/le-wm/blob/main/module.py).
This is an objective-aligned causal research variant. A faithful reproduction of
the published architecture, data processing, tuning, and planner remains a
separate baseline run; this implementation does not establish published scores.

## Computation and ownership

For observation image `o_t`, the scratch vision encoder and per-frame projector
produce `z_t`. The actor and belief backbone receive observations through `t`,
proprioception through `t`, and executed actions strictly before `t`. A candidate
current action enters the dynamics predictor after belief construction:

```text
z_t = projector(vision(o_t))
b_t = causal_backbone(vision(o_<=t), proprio_<=t, action_<t)
next_b_t = b_t + transition(concat(b_t, candidate_action_t))
predicted_z_(t+1) = latent_predictor(next_b_t)
L_predictive = mean_square(predicted_z_(t+1), target_z_(t+1))
               + lambda * SIGReg(z_0, ..., z_T)
```

The default `target_mode=online` uses the same online encoder/projector for the
target, with gradients on both prediction and target sides. This follows the
published loss's target-gradient choice. `stopgrad` detaches only the next-frame
prediction target. `ema` uses a frozen vision encoder and projector copy, updated
once after each successful predictive optimizer step by
`target <- decay * target + (1-decay) * online`. Both are distinct interventions,
not features of the default LeWM objective. The regularizer always acts on online
embeddings, including when the target is detached.

All EMA tensors and the update counter are model state, saved in safetensors.
The total parameter cap includes the frozen target copy. Optimizer, scaler,
sampler, and RNG states retain the separate trusted resume format. Evaluation and
BC-only stages never update EMA targets.

## Regularizer and numerical contract

Embeddings have shape `[B,T,D]`. Unit random directions project each time slice
onto one dimension. For frequencies from 0 to 3, the empirical characteristic
function is compared with `exp(-frequency^2/2)`. The squared complex discrepancy
is integrated with the same Gaussian window and symmetric trapezoidal weights
as the official implementation, multiplied by `B`, then averaged over time and
directions. Defaults are 17 frequency knots, 1,024 directions, and `lambda=0.09`.
FP32 matrix products, trigonometric functions, and reductions are enforced within
this statistic under BF16/FP16 autocast.

The reduction is across examples at each time; it never flattens time into the
batch dimension. Training requires a microbatch of at least two examples.
Gradient accumulation averages microbatch objectives, and is **not equivalent**
to computing this nonlinear statistic on the concatenated effective batch.
Report actual microbatch size alongside accumulation and equalize it in a
comparison. Overlapping windows are still correlated; the statistic's shape
contract does not make those samples independent. Developer evaluation excludes
a final singleton batch and records that selection policy in the run contract.

Directions use the device RNG captured in training snapshots. Developer
evaluation preserves the training RNG. Exact resume therefore covers target
updates and regularizer sampling on the same eager software/device path.

`latent_std`, `latent_low_std_fraction`, and `latent_effective_rank` are separate
collapse diagnostics. Rank is computed from the batch-centered spectrum at each
time, so its upper bound is `min(B-1,D)`. A low prediction loss alone is not a
successful representation or control result. Gaussian regularization penalizes
collapsed solutions; it does not guarantee their avoidance in every optimizer,
precision, batch, or data regime.

## Architectural differences and runs

The encoder is a scratch patch transformer. The projector uses per-frame
LayerNorm rather than the official BatchNorm projector, avoiding batch/time
normalization that could couple target frames to actor features. The temporal
belief and action-transition modules are this repository's architecture. No
text-language model, pretrained encoder, additional modality, or new simulator
is introduced by this objective.

```bash
python scripts/train.py model=predictive_small objective=latent_sigreg stage=latent_pretrain
```

`predictive_small` uses 96-pixel inputs, width 192, six spatial blocks, four
temporal blocks, attention pooling, and a 192-dimensional latent. It has
12,196,420 total unique parameters with the online target, or 16,210,756 with
EMA. These counts include every retained head, including inactive debug heads.
This is an initial profiling preset, not a budget-frozen final scale. The local
dataset configuration must point to an inspected manifest with matching image
resolution and train/developer splits before any run.

Matched BC adaptation retains the same model configuration and initializes
weights explicitly from a pretraining snapshot; it starts fresh optimizer and
sampler state:

```bash
python scripts/train.py model=predictive_small stage=behavior_cloning objective=pixel \
  weights_from=/explicit/path/to/step_00000040
```

Candidate interventions are `model.temporal=hybrid`,
`objective.sigreg_weight=0`, `objective.action_conditioning=false`, or an explicit
target mode. They are alternatives to schedule and tune fairly, not an automatic
factorial expansion. The action intervention removes only the candidate current
action from the transition predictor, preserving the same permitted past-action
history in the belief. The main protocol's pretraining-by-memory comparison is
the primary factorial.

The existing pixel/proprioception debug heads receive no gradients during latent
pretraining. A pixel-goal planner must therefore not be interpreted as a trained
controller for a latent-only snapshot. The [latent-goal planner](latent_control.md)
is implemented and passed bounded numerical/interface checks on trained CUDA
fixtures. Match its permitted goal/history and validate actual environment
rollouts before claiming planning utility. Matched BC is the other control
evaluation path. Neither offline prediction metrics nor passing numerical
checks substitutes for closed-loop control evaluation.

## Prediction horizon

`model.prediction_horizon` (default 1) sets how many ticks ahead the latent
objective predicts. For horizon H the transition is applied H times from each
belief that has a full window of H recorded actions ahead of it, the latent
predictor reads the rolled belief, and the target is the embedding of tick
t+H; a position enters the loss only when all H of its transitions are
selected by the prediction mask. The developer diagnostics use the same
horizon: the persistence reference is the embedding H ticks earlier, and the
candidate interventions replace all H packed actions. The option exists
because a registered data-level check found the one-tick agent displacement in
the learning corpus to be about 1.5 pixels of the training frame, 94 percent of
it implied by the previous action already in the belief, so the adjacent-tick
target carries almost no candidate-specific information; its registered pilot
at four ticks predicted 2.6 times better than four-tick persistence and let the
packed candidate actions enter the prediction measurably but weakly (error
ratios 1.13 and 1.06 under zeroing and shuffling); see the
[single-treatment pilots](training/single_treatment_pilots.md). It is an
explicit, separately registered treatment, not part of the default objective.

## Explicit proprioception target

`objective.proprio_weight` (default 0) adds a term to the latent objective: the
belief rolled H ticks forward through the transition also predicts, through
the model's proprioception head, the observed proprioception at tick t+H, with
the same loss mask as the latent prediction. It gives the transition a target
in which the action-controlled quantity appears at the data's own resolution.
The option exists because a registered CPU probe found that the online latent
target encodes the agent position only to about four pixels of the training
frame, coarser than the four-tick displacement the actions produce, and that a
detached target encodes it not at all; see the
[single-treatment pilots](training/single_treatment_pilots.md). The
information diagnostic reports the position prediction against the current
position as persistence and under the same candidate-action interventions.
It is an explicit, separately registered treatment, not part of the default
objective.

## Explicit pixel target

`objective.pixel_weight` (default 0) adds a second explicit term of the same
form: the belief rolled H ticks forward also predicts, through the model's
pixel head (a linear map from the belief width to the frame, present since the
pixel objective stage), the observed frame at tick t+H, with the same loss
mask as the latent prediction and a sigmoid on the head's output. The pixel
head receives gradient only when the weight is positive, so the trainable
parameter set is unchanged in count. Unlike the latent target, which is
learned and encodes only what the rest of the objective forces, the frame is
an external target that contains every object in the scene. The option exists
because a registered stage-wise readout on native renders found that the
visual tokens of every trained checkpoint carry the block position no better
than random features while carrying the agent, that is, the encoder learned
only the quantity an objective term had asked for; see the
[information diagnostic](training/latent_information_diagnostics.md). The
information diagnostic reports the pixel prediction against the current frame
as persistence and under the same candidate-action interventions. The weight
is a registered choice calibrated on the untrained model; the pixel mean
squared error per element is small against the latent terms, so the weight
sets the gradient share, not the loss share. It is an explicit, separately
registered treatment, not part of the default objective. In its first registered
pilot the linear pixel head collapsed to the mean frame (its mean-squared-error
optimum once objects cannot be rendered sharply) and the term's gradient
vanished; see the [single-treatment pilots](training/single_treatment_pilots.md).
`model.pixel_head=conv` replaces that head by a small transposed-convolution
decoder with shared spatial filters (see [the architecture options](architecture.md)),
which has no bias-image optimum for a moving object. Fed from the rolled belief at
gradient parity, that decoder also settled at the mean frame while leaving every other
reading intact: a decoder sees only what the belief carries, and the belief carries no
block, so the target has to reach the encoder more directly.

## Reconstruction of the current frame from the pooled visual feature

`objective.reconstruction_weight` (default 0) adds a term that does not pass
through the belief path: the encoder's pooled visual feature of every valid
observation renders, through the model's pixel head, the frame it came from,
with the observation mask as the loss mask and a sigmoid on the head's output.
It is an autoencoding branch on the stage at which the stage-wise readout found
the block information missing. The option exists because the two belief-path
pixel targets settled at the mean frame: a decoder fed from the rolled belief
sees only what the belief carries, the belief carries no block, so ignoring the
belief is the decoder's optimum, and a decoder that ignores its input sends no
gradient upstream. The pooled feature at initialization already carries
random-feature information about every object, which a fresh decoder can use,
so the gradient reaches the encoder before any stage has learned to ignore what
is missing. The information diagnostic reports the reconstruction against the
batch mean frame as the reference and under the same input interventions. It is
an explicit, separately registered treatment, not part of the default objective.
In its first registered pilot, at gradient parity with the latent term measured on
the pooled feature (weight 2,800), the decoder rendered per-frame content and the
pooled feature's rank rose from 7 to 25, but the block readout moved only to 44 to 52
canvas units and the position and latent readings degraded: the autoencoding code
displaced the position-organized code rather than adding to it; see the
[single-treatment pilots](training/single_treatment_pilots.md).
`objective.reconstruction_weighting=foreground` weights each pixel of the
reconstruction error by its frame's channel-mean absolute deviation from the batch
mean frame, normalized to a mean of one over the valid pixels, so that the objects
rather than the background and any static or compression texture carry the loss;
`uniform` (default) is the plain mean squared error. The information diagnostic
reports the reconstruction under both weightings. In its first registered pilot the
weighting made the decoder render the objects (weighted error at a quarter of its
mean-frame reference) without changing any position readout of the pooled feature or
embedding; see the [single-treatment pilots](training/single_treatment_pilots.md).

## Explicit block-centroid targets on the rolled belief and the projected embedding

`objective.block_weight` and `objective.embedding_block_weight` (both default 0) add two
terms whose target is the manipulated object's image position, read from the frame the
model already sees: the soft colour-mask centroid of the block (the nearest entry of the
renderer's palette, the nominal LightSlateGray and its lightened fill, with a Gaussian
mask of width 0.08 on [0, 1] RGB and a minimum mask mass of 3 pixels), in the
proprioception convention (canvas / 256 - 1), computed inside the loss in fp32 and
detached. It reproduces the registered hard block label of the block-support diagnostics to
about one canvas unit on the training frames and is never stored; no simulator state
enters training. With `model.block_head=true` the rolled belief predicts, through a linear
head, the block centroid of the frame H ticks ahead under the candidate actions (the
prediction mask and the target's validity as the loss mask), and the projected embedding
predicts, through a second linear head, the block centroid of its own frame (the
observation mask and validity). The pair mirrors the agent's position target on the
rolled belief and the position head on the embedding, so the block enters the belief path
and the latent target by construction, whatever share of the latent variance it would
otherwise hold. Frames whose mask mass falls below the minimum are excluded; the training
metrics record the valid fraction. The information diagnostic reports the rolled head
against the block centroid H ticks ahead with the current frame's centroid as persistence
and the same eight input interventions as the proprioception section, the embedding head
against the batch mean centroid, and both gradient terms. The two registered pilots of this
option (variance-matched weights 14 and 27, then the agent pair's weights 1 and 10) are
described in the [single-treatment pilots](training/single_treatment_pilots.md): the
rolled head became action-conditioned for the block and the embedding read the block,
while the whole-latent prediction and its rank fell at either weight.

## Counterfactual-action contrast on the latent prediction

`objective.action_contrast_weight` (default 0) adds a contrastive term in the metric the
planner ranks candidate action sequences by, the mean-squared distance between imagined
latents and a target. The corpus records one executed command sequence per state, so the
term builds its own negatives: at every rolled position it rolls the belief H ticks under
the executed absolute-target commands and under three copies of the same command offsets
rotated by 90, 180 and 270 degrees about the agent's factual position at each tick
(clipped to the shared [-1, 1] frame; the counterfactual agent path is not simulated), and
asks the executed rollout to be closer to the realized embedding H ticks ahead than the
three rotated ones, as a softmax over the four distances with the batch's mean executed
distance as the temperature (an InfoNCE with one positive and three in-family negatives,
scaled by the temperature so the term is a distance). The distances are response-relative:
the executed prediction enters every distance through a stop-gradient, and each negative is
that fixed prediction plus the difference between the rotated and the executed rollouts, so
the gradient reaches the transition, the predictor and the belief path only through the
counterfactual responses and never through a component shared by every imagined latent (the
plain squared distance is quadratic in the latent and would move the shared prediction
instead). The target is detached, so the projector receives exactly zero gradient from the
term and the latent coordinate system stays shaped by the prediction loss and the
regularizer alone. The four rollouts of the term run in fp32 regardless of the training
precision, so that the shared components cancel exactly. A rolled position is active when
its mean command offset over the horizon is at least `objective.action_contrast_delta`
(default 0.02 in the shared frame); the term requires action conditioning, planar
absolute-target commands and proprioception in the same frame, and raises otherwise. The
training metrics record the term, its temperature, the active fraction and the ratio of
each negative's summed distance to the positive's (and their minimum); the information
diagnostic adds the three rotated command sequences as candidate interventions of the
latent prediction and reports the term's gradient separately. Its one registered pilot
(weight 1 on the variance-matched block-centroid recipe) is described in the
[single-treatment pilots](training/single_treatment_pilots.md): the term stayed at its
trivial value for the whole schedule and its negatives never separated
(rotation interventions 1.06 / 1.14 / 1.08). With the executed prediction held fixed the
term's gradient on the predictor and on the transition's state path is first order in the
model's counterfactual response, but on the transition's action-input columns it is the
prediction gradient with the commands replaced by their offsets from the agent and does not
vanish with the response; there, at weight 1, it was a quarter of the prediction term's and
a few percent of the whole objective's, which the position and block terms own. At weight 25,
the parity of the term with the rest of the objective on those columns, the run diverged: the
executed prediction's distance enters the term through a stop-gradient (as the temperature
and inside the logit gap), so the gradient sees the imagined latents only through the
counterfactual responses, and scaling those responses reads as descent whenever the negatives
are at least as far from the target as the positive; nothing in the objective bounds them, the
prediction loss at weight 1 resisting only the motion of the executed prediction. The
responses grew twentyfold relative to the prediction, the executed prediction was dragged off
the target, and the softmax never saturated. The weights 1 and 25 bracket this form of the
option between inert and divergent. `objective.action_contrast_normalize` (default false)
is that next form: every point inside the distances (the fixed executed prediction, that
prediction plus each raw counterfactual response, and the target) is projected onto the sphere
of radius sqrt(D) before the mean-squared distance is taken, so every distance and the
temperature lie in [0, 4], the term below 4 log(1 + 3e), the value is invariant to the scale of
the latent output, and the raw response still cancels every shared component exactly; the
gradient along the response scale is finite, not zero, and the projected distance is the
angular part of the raw residual (the two agree only for latents already on the sphere). Its
one registered pilot (weight 25 on the same recipe) did not diverge within its schedule but still
let the term outweigh the prediction loss: the negatives moved but did not reach the separated line
(training minimum ratio 1.72; latent rotation ratios 1.51 / 2.01 / 1.22 against 2.5) while the
executed prediction drifted across the sphere (developer latent prediction 42 times persistence); see the
[single-treatment pilots](training/single_treatment_pilots.md).

## Factored latent: reserved partitions and the partition-weighted prediction loss

`model.latent_partition` (default null) splits the projected embedding into three fixed
coordinate ranges, agent, block and rest, whose widths sum to the latent width (the
registered pilot uses 8, 8 and 176 of 192). With the partition set, the embedding position
head reads only the agent partition and the embedding block head only the block partition:
each head is a linear map whose input weights outside its partition are zero at
initialization and stay exactly zero, because the mask is applied to the weight inside the
head's forward pass (the masked entries receive no gradient by autograd, so decoupled
weight decay keeps them at zero, and the map survives device moves and deep copies). The
parameter count and the seeded initialization of every other module are unchanged; the two
masks are stored with the checkpoint. `objective.latent_partition_weighting=equal` (default
`none`) then replaces the latent prediction loss by the mean over the three partitions of the
per-partition masked mean-squared error, so that each partition carries a third of the term
whatever its width, where the plain mean weighs a partition by its width (8 / 192 for the
reserved ones). The online standardized target, SIGReg on the whole embedding and every
other term are unchanged. The option exists because the pilots of this line measured two
root causes that no scalar weight resolves: every added target on the single embedding
displaced another (the heads read subspaces holding under one percent of the target's
variance, and the isotropic loss and regularizer treat all coordinates alike), and the
planner's whole-latent distance is dominated by action-independent variance. Reserving
coordinates removes the competition between the two codes at the output of the projector,
not upstream of it: the reserved coordinates are still functions of one pooled feature and
one projector, so the equal weighting reweights the prediction term's composition rather
than removing competition, and inside the reserved rows it raises the prediction pull
against the unchanged head gradients. The information diagnostic reports, per partition,
the prediction over persistence, the candidate zero and shuffle error ratios and the
target-coordinate moments (trace, effective rank, minimum standard deviation), and its
gradient section measures the partition-weighted prediction term with three per-partition
terms; the training metrics log the per-partition prediction errors; the latent planner
accepts per-coordinate distance weights (`LatentMPCConfig.latent_weights`,
`partition_latent_weights`) so that the partition-weighted distance can be evaluated as a
separately registered planner cost, and a head-space goal distance (`LatentMPCConfig.cost_space="heads"`,
`head_terms`; the belief-path proprioception and block heads on the imagined belief against the embedding
heads on the goal embedding) evaluated in the [latent control](latent_control.md#head-space-goal-cost-on-the-factored-latent-checkpoints) record. `objective.partition_sigreg_weight` (default 0) adds the SIGReg
statistic computed on the agent and the block partition separately (random directions drawn inside the
partition; the two statistics averaged), which asks each reserved partition for isotropic unit covariance
and hence full rank, where the whole-embedding term barely constrains a low-rank subspace of eight
coordinates; the rest partition keeps only the whole-embedding term. The information diagnostic's gradient
section measures it with the same fixed directions sliced per partition, and the training metrics log its
value. `objective.predicted_block_weight` (default 0) adds a target on the predicted latent: decoded by the
embedding block head with its weights detached (masked to the block partition when one is set), it must equal
the image-derived block centroid H ticks ahead over the valid rolled positions, so the latent predictor, the
transition and the encoder are asked to write the future block into the block partition while the head stays
defined by the embedding term; the information diagnostic reports the decode against the future centroid with
the same interventions as the rolled block head and its gradient as a separate term.
`objective.predicted_block_weighting=displacement` (default `uniform`) weights each valid rolled position of that
target by the block's displacement over the horizon, normalized to average one over the valid positions, so the
windows in which the block moves carry the term; the diagnostic then also reports both block readings on the
moving windows (at least five canvas units of displacement over the horizon). `model.block_partition_via_head`
(default false) is the structural alternative to those targets: the block partition of the predicted latent is a
2 to 16 to 8 map of the rolled block head's two outputs, so the latent target's block partition can be predicted
only through the belief path's block head and the latent prediction loss on that partition trains the head, the
transition and the encoder through the map; every consumer of the prediction (the objective, the planner rollout,
the information diagnostic's replay, the cached rollout helper) reads it through the model's `predict_latent`.
`objective.latent_partition_weighting=equal_without_block` is the equal weighting with the block partition's
term removed and the other two terms unchanged in scale (an attribution arm: the predictor's block-partition rows
then receive no prediction gradient). The eight registered runs, the coupled pilot, the masks-only arm that
attributes it, the sixteen-wide agent partition, the within-partition regularizer, the uniform and the
displacement-weighted predicted-block targets, the block partition via the head and the recipe without the block
term, and the second-seed replication of the block partition via the head, are described in the
[single-treatment pilots](training/single_treatment_pilots.md).

## Explicit proprioception target on the projected embedding

`objective.embedding_proprio_weight` (default 0) adds a term on the stage that defines
the latent target: the projected embedding of every valid observation predicts, through
a linear head (`model.embedding_proprio_head=true`), the observed proprioception of the
same frame, with the observation mask as the loss mask. It puts the agent position into
the latent target by construction, where the earlier position target on the rolled
belief put it only into the position path. The option exists because a weight curve of
the foreground reconstruction over five weights found that the pooled feature can hold
the block in a form the decoder decodes and the agent in a form the projector and the
position path read, but that the embedding takes one code or the other, the weight only
setting which; see the [single-treatment pilots](training/single_treatment_pilots.md).
The head is linear so that the term asks for a linearly readable position and nothing
else; the goal image of the planner still needs no proprioception, since the head is
used only by the objective. The information diagnostic reports the head's error against
the batch mean position and its gradient as a separate term. It is an explicit,
separately registered treatment, not part of the default objective.

## Running standardization of the projected embedding

`model.latent_standardization=running` appends a running-statistics
standardizer to the embedding projector only; the latent predictor stays
unstandardized so that it can match whatever coordinates the target uses. Each
observation's standardized embedding is `(z - running_mean) / sqrt(running_var
+ epsilon)` with buffered per-dimension statistics, so no batch example enters
another example's output or gradient in the forward pass. In training mode the
buffers are refreshed *after* the output is computed, from detached statistics of
the valid observations, with momentum `model.latent_standardization_momentum`
(default 0.1; `model.latent_standardization_epsilon` defaults to 1e-8, small
against the initial per-dimension variance of about 1e-6 so that the first
standardized batch already has unit scale). The
first training batch initializes the buffers from its own statistics and is
standardized by them; this data-dependent initialization is the one disclosed
exception to the pre-update rule. Evaluation reads the buffers only, the buffers
are part of the checkpointed model state, and EMA targets copy them on each
target update. This is the temporal-centering class of intervention, not
BatchNorm, whose training-time output couples the examples of a batch.

The option exists because the measured SIGReg landscape at the shared
initialization is dominated by a common mean vector while the across-batch
variance sits three orders of magnitude below the regularizer's operating
scale; three pilots contracted into the zero basin along the same path. See the
[single-treatment pilots](training/single_treatment_pilots.md). The default
remains `none`; enabling it is an explicit, separately registered treatment,
not part of the default objective.

`model.latent_standardization=batch` standardizes the training output by the
mean and variance of the current batch's valid observations, with gradients
through those statistics and no affine parameters, and reads the buffered
running statistics in evaluation (first batch initializes them, then momentum
as above). This is the author recipe's BatchNorm on the projector output. It
couples the examples of a batch in the training forward pass, which the
repository avoids on the causal belief path; the projector output feeds only
the prediction target and the regularizer, and SIGReg is itself a statistic of
the batch, so the coupling introduces no new class of leakage there. The option
was added after the one-time folds showed that a fixed centering cannot hold
against the optimizer's displacement of the pooled feature; its registered pilot
removed that excursion entirely and exposed the complementary effect, that the
standardized objective no longer bounds the scale of the pooled feature (see the
[single-treatment pilots](training/single_treatment_pilots.md)). It is an
explicit, separately registered treatment, not part of the default objective.

`model.latent_standardization=initial` is the one-time alternative: on the
first training batch the per-dimension mean and standard deviation of the
projector output are folded into the last linear layer's weight and bias, and
the projector is thereafter a plain per-frame network with no runtime
statistics, no division and no cross-example coupling. It places the initial
embeddings at the regularizer's operating scale exactly as the running variant
does at its first update, but leaves the objective alone to hold that scale.
A single `initial_standardized` buffer records that the fold happened, so a
resumed run does not fold twice; EMA targets receive a copy of the folded
projector at the moment of the fold. This is likewise an explicit, separately
registered treatment, not part of the default objective.

`model.vision_standardization=initial` moves the same one-time fold one stage
earlier, to the pooled visual feature. On the first training batch the
per-dimension mean and standard deviation of the pooled output over the valid
observations are folded into the pooling layer's last linear map (the learned
query pool's output projection, which acquires a zero-initialized bias of
`width` parameters for the purpose without consuming random numbers, or the
flatten pool's linear layer, which already has one); a `vision.initial_standardized`
buffer records the fold and EMA target encoders receive a copy at that moment.
The projector is then left plain. The option exists because the projector fold
showed that supplying the operating scale at the embedding requires a gain of
roughly a thousand between pooled features of variance about 1e-6 and
unit-scale embeddings, which destabilized the registered learning rate, and
because the same pooled feature enters the sum fusion about ten times smaller
than the proprioception and previous-action embeddings. Folding at the pooled
feature addresses both mismatches with one change, but the registered pilot
showed that it relocates the gain rather than removing it: the folded layer
computes its unit-scale output as the difference of two terms of order 300, so
under BF16 autocast its output is largely rounding noise, and any batch-to-batch
shift of the raw pooled feature is amplified about 770-fold. The pilot
contracted into the zero basin faster than the original objective; see the
[single-treatment pilots](training/single_treatment_pilots.md). The option is
retained for reproducibility of that record and remains an explicit, separately
registered treatment, not part of the default objective; a fold of this size
should not be used under reduced-precision training without evaluating the
folded layer in fp32.
