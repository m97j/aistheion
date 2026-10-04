# Architecture and implementation status

The code is an executable sensorimotor research foundation. It is **not a trained foundation model, a tuned strong published baseline, or a completed research version**. Small configurations are correctness fixtures. Increasing width and depth, or enabling a new fusion path, does not establish control quality or a scientific contribution.

## Information flow

```mermaid
flowchart LR
    RGB[RGB frame] --> PATCH[Conv2d patch projection]
    PATCH --> SPATIAL[Bidirectional spatial attention]
    SPATIAL --> POOL[Visual pooling]
    SPATIAL --> FUSION[Frame-local fusion]
    POOL --> FUSION
    PROP[Current proprioception] --> FUSION
    PAST[Previous executed action] --> FUSION
    FUSION --> TIME[Causal temporal belief]
    TIME --> POLICY[Bounded action policy]
    TIME --> DYNAMICS[Latent transition]
    CAND[Current or candidate action] --> DYNAMICS
    DYNAMICS --> PRED[Next RGB and proprioception]
    DYNAMICS --> LATENT[Predicted next embedding]
```

The convolution projects non-overlapping image patches into token embeddings. Learned spatial positions and bidirectional attention/RMSNorm/SwiGLU residual blocks then mix those tokens. The vision encoder is therefore a small scratch patch transformer, not a convolution-only encoder. The current fixed-size dense pixel decoder and tiny smoke configurations remain simple engineering choices; they are not evidence of a competitive perception or world model.

The temporal attention path uses causal scaled dot-product attention with rotary positions. The recurrent comparison uses a GRU. The hybrid path combines an eager gated-delta recurrence and attention. These mechanisms can also occur in language models, but **the temporal backbone here is not a language model**: there is no text vocabulary, language token embedding, text decoder, language corpus, or language training objective.

The gated-delta layer is a mechanism reference for [the published recurrence](https://arxiv.org/abs/2412.06464). It does not reproduce the paper's complete model, gate parameterization, short convolutions, training recipe or optimized scan kernels. PyTorch SDPA is used for attention; no custom optimized kernel is claimed.

## Module ownership

| Module | Responsibility |
|---|---|
| `src/aistheion/layers/` | RMSNorm, SwiGLU, attention/RoPE, eager gated-delta scan and residual blocks |
| `src/aistheion/models/configuration.py` | Validated model choices and unique total parameter counting |
| `src/aistheion/models/vision.py` | Scratch patch projection, spatial attention, differentiable visual tokens and pooling |
| `src/aistheion/models/fusion.py` | Frame-local RGB/proprioception/previous-action fusion |
| `src/aistheion/models/temporal.py` | Causal temporal mixer sequence and streaming caches |
| `src/aistheion/models/core.py` | Belief, policy, action-conditioned transition, reconstruction heads and legacy weight migration |
| `src/aistheion/models/objectives.py` | Reconstruction/BC and next-latent MSE plus SIGReg with explicit action intervention |
| `src/aistheion/models/predictive.py` | Latent prediction, projection, online/stopped/EMA targets and target update state |
| `src/aistheion/control/latent_mpc.py` | Latent-goal CEM with a receding-horizon action interface |
| `src/aistheion/model.py` | Compatibility imports; no second implementation |

A separate kernel package becomes useful when an actual optimized implementation, numerical reference and dispatch policy exist. Directory names alone do not constitute a kernel or training-system capability.

## Configuration interventions

Existing dimensions (`width`, `heads`, `spatial_layers`, `temporal_layers`, `patch_size`, and so on) remain configurable. The following switches define executable architecture alternatives, not an automatically scheduled factorial.

| Field | Choices | Contract |
|---|---|---|
| `vision_pool` | `flatten` (legacy default), `mean`, `attention` | Flatten uses a learned projection of all spatial tokens; mean has no pooling parameters; attention uses one learned query |
| `fusion` | `sum` (legacy default), `gated`, `cross_attention` | Same allowed RGB/proprioception/previous-action information in every path |
| `fusion_queries` | Positive integer; default 4 | Number of frame-local bottleneck queries when cross-attention is selected |
| `fusion_normalization` | `none` (default), `rms` | One RMSNorm per modality (visual, proprioception, previous action) applied before the selected fusion, so that no modality dominates the fused input by scale; frame-local, three learned scales of `width` |
| `prediction_horizon` | Positive integer; default 1 | The latent objective predicts the embedding of tick t+H from the belief at t through H open-loop transition steps conditioned on the H recorded actions; the loss and both developer diagnostics use the same horizon, and persistence is measured over the same H ticks |
| `embedding_proprio_head` | `false` (default), `true` | A linear head from the projected embedding to the proprioception of the same frame, used only by the explicit embedding proprioception target of the [predictive objective](predictive_objective.md); it adds `latent_dim * proprio_dim + proprio_dim` parameters and leaves every other module's seeded initialization unchanged |
| `block_head` | `false` (default), `true` | Two linear heads for the explicit block-centroid targets of the [predictive objective](predictive_objective.md): one from the rolled belief to the block's image centroid H ticks ahead, one from the projected embedding to the block centroid of its own frame; they add `2 * (width * 2 + 2)` parameters (width equals `latent_dim` in the registered pilots) and leave every other module's seeded initialization unchanged |
| `pixel_head` | `linear` (default), `conv` | The head that renders a frame from a belief: one linear map to 3xHxW, or a coarse grid followed by four stride-2 transposed convolutions with shared spatial filters (image sides divisible by 16); used by the pixel objective and by the explicit pixel target |
| `temporal` | `attention`, `gru`, `hybrid` | Existing backbone comparisons |
| `temporal_pattern` | Null or an ordered list of `attention`/`delta` | Explicit list requires `temporal=hybrid` and length equal to `temporal_layers`; null preserves alternating delta/attention |

Gated fusion learns input-dependent weights for the three modalities. Zero gate initialization, softmax and a factor of three recover the legacy sum amplitude at initialization. Cross-attention uses learned queries conditioned on the selected pooled visual feature; queries attend to typed spatial tokens and projected proprioception/previous-action tokens. This keeps the selected pooling path trainable and the fusion operation local to each frame.

```python
from aistheion.models import ModelConfig, AistheionModel

model = AistheionModel(ModelConfig(
    image_size=64, patch_size=8, width=128, heads=4,
    spatial_layers=2, temporal_layers=4, temporal="hybrid",
    temporal_pattern=("delta", "delta", "attention", "delta"),
    vision_pool="attention", fusion="cross_attention", fusion_queries=4,
))
```

This example is an implementation configuration, not a selected research model or a claim that its GPU cost has been measured. Changed pooling/fusion also changes parameter counts and may alter optimization. Fair comparisons require matched information, explicit capacity/compute accounting, comparable tuning opportunities and registered evaluation; the switches alone do not provide those controls.

With all original default dimensions (RGB32, width64, one spatial layer, two temporal attention layers), actual parameter counts are:

| Pool / fusion | Unique total parameters |
|---|---:|
| Flatten / sum | 460,420 |
| Mean / sum | 394,820 |
| Attention / gated | 407,815 |
| Attention / cross-attention | 424,196 |

The count includes vision, fusion, temporal backbone, belief normalization, policy, transition and reconstruction heads, including frozen parameter objects. Only selected optional modules are instantiated, and selected active parameters are exercised by gradient tests. A disabled policy or prediction objective leaves its exclusive heads with no gradients, preventing unintended AdamW weight decay; those retained heads still count toward total parameters. Pooling and fusion parameter differences must be reported in an ablation. All parameter objects are counted once, including shared/tied modules. The optional EMA vision/projector copy is implemented and included in the total. Any future text component must also be counted. The table above describes the original non-predictive configuration; predictive projectors/targets change its count.

## Shapes, causality and checkpoint compatibility

`visual_tokens(rgb)` returns differentiable `[batch, time, spatial_tokens, width]` tokens. It is an interface for future token-level objectives; exposing it does not implement such an objective. `encode(rgb)` returns pooled frame features.

Flatten pooling retains the configured image resolution. Mean and attention pooling accept other positive patch-divisible heights and widths by interpolating the learned position grid. This is an encoder/observation interface feature only: the current pixel reconstruction head and training `forward` still require the configured image size. Successful shape handling is not evidence of resolution generalization.

`forward` receives `T+1` observations and `T` executed actions. It shifts executed actions so the actor at time `t` receives only actions before `t`. The transition receives the current action after belief construction. The lower-level `observe` interface requires the caller to provide correctly shifted previous actions and reset caches at episode boundaries. Fusion never attends across future frames; temporal blocks enforce causality. Full-prefix/streaming agreement and future-input intervention tests cover the new fusion paths.

The model now owns `vision.*`, `fusion.*` and `backbone.*` state keys. `migrate_legacy_state_dict` maps the original flat keys without mutating the input, and `AistheionModel.load_state_dict` applies that mapping transparently. Mixed old/new namespaces fail. Original imports and read-only component aliases remain available without duplicate module registration.

Default seeded initialization and complete forward outputs were checked against the original implementation for attention, GRU and hybrid. Permanent regressions also cover reference output samples, legacy key migration, precision, parameter gradients, streaming and causality. **Weight migration is not exact training resume across changed code/config contracts**; optimizer, sampler, RNG, preprocessing and provenance contracts still determine whether a resume is valid. Existing old checkpoints remain original evidence.

## Implemented and still required

| Area | Current implementation | Needed before a substantive research claim |
|---|---|---|
| Perception | Scratch patch transformer; three pooling options | Strong published baseline fidelity, adequate visual data/resolution, fair tuning and robustness evaluation |
| Temporal state | Attention, GRU, eager hybrid and explicit mixer ordering | Efficient validated GPU implementation where needed; controlled memory tasks and matched training/evaluation horizons |
| Multimodality | RGB + proprioception + previous-action feature fusion; temporal latent prediction/regularization | Justified cross-modal alignment targets, pairing and missing-modality rules; modality transfer tests |
| Learning | Reconstruction/BC and latent MSE/SIGReg; online/stopped/EMA targets; explicit pretraining-to-BC initialization; CUDA gradient and recovery checks | Full published-baseline fidelity, fair tuning, learning curves and interventions that demonstrate benefits beyond loss reduction |
| Language/tokenization | Image patching and continuous action vectors | A justified text/action tokenization contract, language data/heads and evaluation if language is selected; patching is not a learned text/action tokenizer |
| Post-training | No policy-improvement RL or preference stage | A task-grounded reward/evaluator and reproducible rollout/optimization harness if evidence and budget justify it |
| Foundation-model claims | No general-purpose pretrained model claim | Evidence across tasks/domains/modalities, with explicit provenance and evaluation limits |

Adding language, audio, a new action representation or a post-training algorithm would change the relevant data, objective and evaluation contracts. The current architecture allows bounded extensions; it does not pre-empt those research decisions or require all modalities before the sensorimotor question can be studied.
