"""Analytic parameter/state payload accounting; never a device-fit guarantee.

No activations, kernels, allocator, model execution, or device capacity are
measured. Model-config counting uses PyTorch's meta device without tensor storage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


DTYPE_BYTES = {"fp16": 2, "bf16": 2, "fp32": 4, "fp64": 8}
STATE_LAYOUTS = {
    "fp32-adamw-autocast": {
        "parameter_dtype": "fp32", "gradient_dtype": "fp32",
        "optimizer_state_tensors": 2, "optimizer_state_dtype": "fp32",
        "master_weight_dtype": None,
    },
    "bf16-adamw-fp32-master": {
        "parameter_dtype": "bf16", "gradient_dtype": "bf16",
        "optimizer_state_tensors": 2, "optimizer_state_dtype": "fp32",
        "master_weight_dtype": "fp32",
    },
}


def _count(name, value):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _dtype_size(name, value, *, optional=False):
    if optional and value is None:
        return 0
    if not isinstance(value, str) or value not in DTYPE_BYTES:
        raise ValueError(f"{name} must be one of {tuple(DTYPE_BYTES)}")
    return DTYPE_BYTES[value]


def estimate_static_memory(*, trainable_parameters, frozen_parameters,
                           parameter_dtype, gradient_dtype,
                           optimizer_state_tensors, optimizer_state_dtype,
                           master_weight_dtype, frozen_parameter_dtype):
    """Account for explicitly selected, fully resident dense tensor payloads.

    `trainable_parameters` means parameters with gradients AND optimizer state
    allocated. A resident parameter lacking that state belongs in the frozen
    category for this estimate even if its requires_grad flag is true. Independent
    target/reference/EMA weights count separately; actual tied storage counts once.
    The caller must choose counts for its stage. No offload or sharding is assumed.
    """
    trainable = _count("trainable_parameters", trainable_parameters)
    frozen = _count("frozen_parameters", frozen_parameters)
    states = _count("optimizer_state_tensors", optimizer_state_tensors)
    sizes = {
        "parameter": _dtype_size("parameter_dtype", parameter_dtype),
        "gradient": _dtype_size("gradient_dtype", gradient_dtype),
        "optimizer": _dtype_size("optimizer_state_dtype", optimizer_state_dtype),
        "master": _dtype_size("master_weight_dtype", master_weight_dtype, optional=True),
        "frozen": _dtype_size("frozen_parameter_dtype", frozen_parameter_dtype),
    }
    payload = {
        "trainable_weights": trainable * sizes["parameter"],
        "gradients": trainable * sizes["gradient"],
        "optimizer_state": trainable * states * sizes["optimizer"],
        "master_weights": trainable * sizes["master"],
        "frozen_weights": frozen * sizes["frozen"],
    }
    total = sum(payload.values())
    return {
        "schema_version": 1,
        "classification": "analytic_static_tensor_payload_only",
        "measured": False,
        "assumptions": {
            "trainable_parameters": trainable, "frozen_parameters": frozen,
            "parameter_dtype": parameter_dtype, "gradient_dtype": gradient_dtype,
            "optimizer_state_tensors": states,
            "optimizer_state_dtype": optimizer_state_dtype,
            "master_weight_dtype": master_weight_dtype,
            "frozen_parameter_dtype": frozen_parameter_dtype,
            "residency": "single device, unsharded, no offload; selected states allocated",
        },
        "unique_resident_parameters": trainable + frozen,
        "payload_bytes": payload,
        "static_tensor_payload_bytes": total,
        "static_tensor_payload_gib": total / (1024 ** 3),
        "peak_device_bytes": None,
        "fits_device": None,
        "excluded": [
            "saved activations and backward temporaries",
            "input batches, outputs, loss intermediates and data-transfer buffers",
            "optimizer scalar metadata and foreach/fused optimizer temporaries",
            "attention workspace, autocast weight cache and kernel/library workspace",
            "inference KV/recurrent state, rollout/replay buffers and simulator memory",
            "allocator fragmentation/reservation and device/runtime context",
            "communication buffers and any concurrent external model not counted above",
            "checkpoint CPU clones, serialization buffers, host RAM and host storage",
        ],
        "interpretation": (
            "This subtotal is not peak VRAM, a full-memory lower/upper bound, "
            "a throughput estimate, or evidence that a configuration fits. "
            "Peak liveness/offload may differ from the declared residency assumptions."
        ),
    }


def count_model_config(path):
    """Count current repository model parameters without GPU or weight storage."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import torch
    from aistheion.models import ModelConfig, AistheionModel, unique_parameters

    config = ModelConfig(**json.loads(Path(path).read_text(encoding="utf-8")))
    with torch.device("meta"):
        model = AistheionModel(config)
    return unique_parameters(model)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trainable-parameters", type=int)
    source.add_argument("--model-config", type=Path,
                        help="Count every model parameter as optimized; joint-objective estimate.")
    parser.add_argument("--state-layout", required=True, choices=tuple(STATE_LAYOUTS),
                        help="Explicit tensor-state assumptions, not an implemented optimizer selector.")
    parser.add_argument("--frozen-parameters", type=int, default=0,
                        help="Additional independent resident frozen/target/reference weights (default: 0).")
    parser.add_argument("--frozen-dtype", choices=tuple(DTYPE_BYTES), default="fp32")
    args = parser.parse_args(argv)
    count = count_model_config(args.model_config) if args.model_config else args.trainable_parameters
    result = estimate_static_memory(
        trainable_parameters=count, frozen_parameters=args.frozen_parameters,
        frozen_parameter_dtype=args.frozen_dtype, **STATE_LAYOUTS[args.state_layout],
    )
    result["parameter_count_source"] = "model_config_meta_device" if args.model_config else "caller_supplied"
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
