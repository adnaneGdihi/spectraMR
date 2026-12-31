"""3D Representations Package
==========================

This package provides various 3D representation systems for the spectraMR
project, including Structured LATent (SLAT) representations from TRELLIS.
"""

from .slat import (
    BaseRenderer,
    RendererOutput,
    SLATConfig,
    TrellisGaussianRenderer,
    TrellisMeshRenderer,
    VolumeRenderer,
)

__all__ = [
    # SLAT representations
    "SLATConfig",
    # Renderers
    "RendererOutput",
    "BaseRenderer",
    "TrellisGaussianRenderer",
    "TrellisMeshRenderer",
    "VolumeRenderer",
]
