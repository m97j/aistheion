"""Seven-observation, single-decision H4 windows for frozen-coordinate studies."""
import numpy as np
import torch


def anchored_batch(rgb, proprio, actions, centroid, valid):
    """Select only the decision at index 2; retain real prefix and target frames.

    Actions are normalized absolute targets, not inferred motion. Intermediate
    label failures do not invalidate an otherwise observed trajectory.
    """
    rgb, proprio, actions, centroid, valid = map(np.asarray, (rgb, proprio, actions, centroid, valid))
    if rgb.dtype != np.uint8 or rgb.shape != (7, 3, 96, 96):
        raise ValueError("seven real CHW uint8 observations at resolution96 required")
    if proprio.shape != (7, 2) or actions.shape != (6, 2):
        raise ValueError("seven proprio observations and six executed actions required")
    if centroid.shape != (7, 2) or valid.shape != (7,) or valid.dtype != np.bool_:
        raise ValueError("seven image labels and boolean validity required")
    if not all(np.isfinite(a).all() for a in (proprio, actions)):
        raise ValueError("nonfinite observed inputs")
    if not valid[2] or not valid[6] or not np.isfinite(centroid[valid]).all():
        raise ValueError("qualified decision and endpoint labels required")
    if np.max(np.abs(actions)) > 1.00001:
        raise ValueError("actions must use normalized absolute target coordinates")
    return {
        "rgb": torch.tensor(rgb, dtype=torch.float32).div(255)[None],
        "proprio": torch.tensor(proprio, dtype=torch.float32)[None],
        "actions": torch.tensor(actions, dtype=torch.float32)[None],
        "block_centroid": torch.tensor(centroid, dtype=torch.float32)[None],
        "block_centroid_valid": torch.tensor(valid)[None],
        "prediction_loss_mask": torch.tensor([[False, False, True, True, True, True]]),
        "policy_loss_mask": torch.zeros(1, 6, dtype=torch.bool),
    }


def anchor_rollout(model, belief, actions):
    """Differentiable production transition/predictor path; no readout-space cast."""
    if model.training or model.config.prediction_horizon != 4:
        raise ValueError("evaluation mode and H4 required")
    if belief.ndim != 2 or actions.shape != (len(belief), 4, model.config.action_dim):
        raise ValueError("one current belief and four future actions required")
    if not torch.isfinite(belief).all() or not torch.isfinite(actions).all():
        raise ValueError("finite rollout inputs required")
    # Repeat is only a shape adapter: predict_horizon uses the first belief for
    # the sole complete four-action window. It does not add observed history.
    return model.predict_horizon(belief[:, None].expand(-1, 4, -1), actions)[:, 0]


def readout_gate(native_calibration, source_calibration):
    """Reuse the T41 15-canvas-unit actual-image bound on the new distribution."""
    values = [native_calibration["endpoint_rms"], source_calibration["endpoint_rms"],
              native_calibration["displacement_rms"], native_calibration["persistence_rms"]]
    if not all(np.isfinite(v) and v >= 0 for v in values):
        raise ValueError("finite nonnegative qualification metrics required")
    checks = {
        "native_endpoint_rms_le15": values[0] <= 15.,
        "source_endpoint_rms_le15": values[1] <= 15.,
        "native_displacement_beats_persistence": values[2] < values[3],
    }
    return {"checks": checks, "passed": all(checks.values())}
