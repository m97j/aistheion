"""Compatibility imports for the original flat model module.

Implementations live in layers/ and models/. Existing import paths and legacy
model weight loading remain supported; exact training resume still requires the
original code/config/provenance contract.
"""
from .layers import Attention, Block, GatedDelta, RMSNorm, SwiGLU, gated_delta_scan, rope
from .models import (MODEL_STATE_LAYOUT_VERSION, ModelConfig, AistheionModel,
                     loss_terms, migrate_legacy_state_dict, unique_parameters)

__all__ = ["ModelConfig", "AistheionModel", "unique_parameters", "loss_terms",
           "Attention", "Block", "GatedDelta", "RMSNorm", "SwiGLU", "gated_delta_scan",
           "rope", "migrate_legacy_state_dict", "MODEL_STATE_LAYOUT_VERSION"]
