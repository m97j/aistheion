# Protocol P002: executed units

Protocol: [P002](../protocols/v2/experimental_protocol.md) (living draft). One row per registered unit, in order; readings and decision rules are declared before outcomes in each unit's record.

| Unit | Date | Kind | Question | Record | Outcome |
|---|---|---|---|---|---|
| U1 representation diagnostic on the P001 checkpoints | 2026-10-05 | CPU, no training; 15 version-3 selected checkpoints, 15 version-2 finals, 6 random initializations; 192 developer episodes | Q1: absent / lost / unused | [p002_u1_representation_diagnostic_20261005.json](../results/p002_u1_representation_diagnostic_20261005.json) | **absent**: 8 of 12 pretrained runs carry essentially no cue separation in the encoder's pooled feature (100 to 1,000 times below the matched scratch run; probe accuracy at the ceiling for every model, so magnitudes carry the reading); the four "none" runs keep the cue at or above the scratch level and read it (first-command alignment 1.0). The loss is bimodal by seed and located at the encoder, not at the belief or the policy. The version-2 scratch hybrid runs that failed show the other pattern (cue present in the encoder, lost at the belief), so the two failure modes are distinct. |

## U1 reading in one paragraph

Pixel-objective pretraining leaves the pooled visual feature either cue-bearing or cue-blind, and three thousand behavior-cloning updates do not restore a cue-blind feature; the random initialization already separates the cue (relative separation about 0.45), so pretraining removes rather than fails to create the information. U2 therefore tests predictive objectives that keep cue information in the encoder (a cue-region-weighted pixel objective; a within-pair contrastive term on the cue frames; an initialization-anchored regularizer on the pooled feature's panel response), on the seeds that collapsed under the pixel objective, saving the pretraining-end snapshot so the encoder's cue separation can be read before behavior cloning.
