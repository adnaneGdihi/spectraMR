"""Core type definitions for the framework.

This module provides standard type aliases to enforce
type safety and shape sovereignty across the codebase.
"""

from typing import TypeVar

import torch
from torch import Tensor as Tensor

# --- Tensor Types ---

# For clear signatures, we define aliases.
# Future hardening: Switch to jaxtyping when dependencies allow.
Image = Tensor  # Represents: [B, C, H, W]
KSpace = Tensor  # Represents: [B, C, H, W] (complex)
Mask = Tensor  # Represents: [B, H, W]
CoilSens = Tensor  # Represents: [B, C, H, W]

# Scalar Types
Scalar = float | int
Device = str | torch.device

# --- Type Vars ---
T = TypeVar("T")
