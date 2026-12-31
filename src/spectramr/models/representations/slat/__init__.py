"""Structured LATent (SLAT) Representations Package
================================================

This package provides the TRELLIS Structured LATent representation system
for unified 3D generation and decoding to multiple output formats.
"""

from .interfaces import SLATConfig
from .renderers import (
    BaseRenderer,
    RendererOutput,
    TrellisGaussianRenderer,
    TrellisMeshRenderer,
    VolumeRenderer,
)

__all__ = [
    "SLATConfig",
    # Renderers
    "RendererOutput",
    "BaseRenderer",
    "TrellisGaussianRenderer",
    "TrellisMeshRenderer",
    "VolumeRenderer",
]
