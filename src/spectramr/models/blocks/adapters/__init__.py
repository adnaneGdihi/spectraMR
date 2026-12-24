"""Adapter blocks for shape alignment, conditioning, and the universal paradigm.

These are plain ``nn.Module`` building blocks (not ``@register_model`` —
blocks in ``models/blocks/`` are imported by path, never registered).

Shape and conditioning adapters (``shape_adapters``): channel/spatial projectors, FiLM
conditioners, latent reshapers. LoRA lives in ``spectramr.models.lora``.
"""

from __future__ import annotations

from spectramr.models.blocks.adapters.shape_adapters import (
    ChannelProjector2D,
    ChannelProjector3D,
    ContextProjector2D,
    ContextProjector3D,
    DecoderAdapter3D,
    LatentGridSpec,
    LatentReshape2D,
    LatentReshape3D,
    SpatialResizer2D,
    SpatialResizer3D,
    TimeFiLM2D,
    TimeFiLM3D,
)

__all__ = [
    "ChannelProjector2D",
    "ChannelProjector3D",
    "ContextProjector2D",
    "ContextProjector3D",
    "DecoderAdapter3D",
    "LatentGridSpec",
    "LatentReshape2D",
    "LatentReshape3D",
    "SpatialResizer2D",
    "SpatialResizer3D",
    "TimeFiLM2D",
    "TimeFiLM3D",
    "shape_adapters",
]
