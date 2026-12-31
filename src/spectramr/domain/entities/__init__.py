#!/usr/bin/env python
"""Domain Entities Package"""

from .data import DatasetEntity

# 3D Generation Entities
from .entities_3d import (
    GenerationRequest,
    GenerationResult,
    MRIVolume,
    SliceToVolumeRequest,
    VolumeGenerationResponse,
)

# Cached-cascade WS-X: resolved-semantic experiment IR
from .experiment_context import (
    DataProfile,
    PhysicsProfile,
    ResolvedExperimentContext,
)

__all__ = [
    # New SOLID entities
    "DatasetEntity",
    # 3D Generation Entities
    "MRIVolume",
    "GenerationRequest",
    "GenerationResult",
    "SliceToVolumeRequest",
    "VolumeGenerationResponse",
    # Cached-cascade WS-X: resolved experiment IR
    "ResolvedExperimentContext",
    "DataProfile",
    "PhysicsProfile",
]
