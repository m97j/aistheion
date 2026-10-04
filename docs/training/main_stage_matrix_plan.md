# Main-stage matrix plan (registered design for the next unit)

Frozen by [sensorimotor-v1_freeze_20261001_v2.yaml](../protocols/v1/freeze/sensorimotor-v1_freeze_20261001_v2.yaml) (identity `8c4f81267e0f273c...`, [record](../results/freeze_20261001_v2.json); version 2 supersedes version 1 on the reactive control form, FE1). This page restates the design the matrix unit registers before any outcome.

## Arms

| Arm | Memory | Learning | Model | Exposure |
|---|---|---|---|---|
| A00 | attention history | scratch behavior cloning | po_developer, attention, register adapter | 5,000 BC updates, optimizer reset at 4,000 |
| A10 | attention history | predictive pretraining then matched BC | the same | 4,000 latent_pretrain + latent_sigreg updates, then 1,000 BC from those weights |
| A01 | hybrid (delta + attention) | scratch behavior cloning | po_developer, temporal=hybrid, register adapter | as A00 |
| A11 | hybrid | predictive pretraining then matched BC | the same hybrid | as A10 |

Common: discretized head (21 bins), lr 1e-3, AdamW weight decay 0.01, clip 1.0, cosine to a tenth with 50 warmup updates per stage, batch 8 windows of 224 observations, running standardization, the standardized cue register, `fp32_pool_path`, precision **fp32**, the cached uint8 loader, the index-symbol corpus (600 training episodes). Seeds 1211, 1212, 1213 per arm (12 runs). Controls: the reactive control (the register off, temporal_layers 0: no history) once per seed (3 runs); the reveal-trained control stands as recorded (T119).

## Readings (predeclared)

- S per run: the full-history first-choice rate on the 192 developer episodes (macro over the two treatments); per-seed contrasts S10-S00, S11-S01, S01-S00, S11-S10 and the interaction I; the seed spread per arm.
- Failure rules on every arm's best checkpoint by the developer term: V (retained full rate at or above 0.75), R (current_only at or below 0.60), the reactive control at or below 0.60; X stands by the T119 learned control.
- T: the divergence rule of the selection units; a failed or diverged run is recorded and excluded, never rerun silently (one rerun allowance inside the reservation, registered as such).
- The threshold for final access: the larger of 5 points and twice the developer seed spread of the best-reading arm; frozen in the final-access record before the final-reserved centers are generated.

## Budget

12 runs x about 15 minutes (fp32) + 3 reactive controls x about 14 minutes + session overheads, about 4.5 GPU hours; estimate 45.0 compute units at 8.9 per hour against a reservation of 300.0 out of the protocol's 1500.0 (spent so far 114.8). Local CPU evaluation about one hour per run (selection pass and rules).

## Open at the freeze

- The P=1 transfer: pretraining runs with the register modules present and untouched (the latent path leaves them), so the behavior-cloning stage loads the pretrained weights strictly; the register and the policy head train in the adaptation stage only.
- The predictive recipe of the pilots used privileged-label heads (block centroid, position) that the cue first-choice corpus does not carry in its model arrays; the P=1 stage of the matrix is latent_sigreg (action-conditioned next-embedding prediction with SIGReg) without those heads; a recipe with them is a separately named study.

## Version 3 (2026-10-03): the stage-2 recipe

Frozen by [sensorimotor-v1_freeze_20261001_v3.yaml](../protocols/v1/freeze/sensorimotor-v1_freeze_20261001_v3.yaml) (identity `09ae1adbfaedf5ae...`, [record](../results/freeze_20261001_v3.json)). The arms, the model, the corpus, the seeds, the precision, the metric and the final-access policy are unchanged. Stage 2 becomes three cycles of 1,000 behavior-cloning updates with the optimizer reset and the cosine schedule restarted at every boundary: cycle A at lr 1e-3 (the version-2 stage 2), cycles B and C at lr 3e-4. Every run's checkpoint is the cycle end with the lowest logged developer BC loss (the trainer's 8 batches of 8); no first-choice rate is read for that choice. Exposure per run: 7,000 updates (56,000 windows). The reactive control follows the same structure. Estimate: about 2.7 hours per seed session (collection and release in the chain), 8.2 GPU hours, 75 compute units of the 300 reserved. Readings as in version 2, on the selected checkpoints.
