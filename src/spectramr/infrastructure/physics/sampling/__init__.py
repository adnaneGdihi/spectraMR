#!/usr/bin/env python
"""K-space acceleration utilities for the cold diffusion pipelines.

This module provides acceleration patterns for k-space undersampling in
cold diffusion models. It generates different sampling masks for each
timestep, progressively increasing the sampling rate as the diffusion
process advances.

### Mask Generation Logic
```mermaid
flowchart TD
    Start[Generate Mask] --> Config{Check Config}
    Config -->|Seed| Seed[Set Random Seed]
    Config -->|Accel Factor| Scale[Calculate Scale]

    Scale --> Type{Mask Type?}

    Type -->|Cartesian| Lines[Generate Phase Encode Lines]
    Lines --> Center[Add Calibration Region]

    Type -->|Variable Density| PDF[Calculate Probability Density]
    PDF --> Sample[Monte Carlo Sampling]

    Type -->|Radial| RadTraj[Generate Radial Spokes]
    RadTraj --> Grid[Gridding / Rasterization]

    Type -->|Spiral| SpirTraj[Generate Spiral Arms]
    SpirTraj --> Grid

    Center --> Final[Final Binary Mask]
    Sample --> Final
    Grid --> Final
```
"""

from .accelerators.base import KSpaceAccelerator
from .accelerators.cold_diffusion import ColdDiffusionAccelerator
from .accelerators.native_lines import (
    DensityNestedKSpaceAccelerator,
    PartialFourierKSpaceAccelerator,
    UniformCartesianKSpaceAccelerator,
    VDCartesian1DAccelerator,
)
from .accelerators.native_planar import (
    FractionalVariableDensityAccelerator,
    LearnedPatternAccelerator,
    LinearKSpaceAccelerator,
    LowPassAccelerator,
    NestedKSpaceAccelerator,
    RandomCartesianKSpaceAccelerator,
    VariableDensityKSpaceAccelerator,
    VDCartesian2DGaussianAccelerator,
    VDCartesianCAVAAccelerator,
)
from .accelerators.native_sweeps import (
    MultiMaskAccelerator,
    PoissonDiskKSpaceAccelerator,
    RadialKSpaceAccelerator,
    SpiralKSpaceAccelerator,
)
from .constants import MAX_ACCELERATION, POISSON_DENSITY_SLOPE
from .factory import create_kspace_accelerator
from .family_queries import (
    FAMILY_KNOBS,
    accelerator_core_kind,
    family_max_acceleration,
    family_nests_by_construction,
    family_reads_density_power,
    family_reads_kwarg,
    family_reads_line_axis,
    family_required_kwargs,
    guaranteed_core_kind,
)
from .mask_generator import MaskGenerator, create_mask_generator
from .mask_type import ACCELERATOR_TO_MASK_TYPE, STATIC_ONLY_MASK_TYPES, MaskType
from .registry import SUPPORTED_ACCELERATION_TYPES

__all__ = [
    "ACCELERATOR_TO_MASK_TYPE",
    "FAMILY_KNOBS",
    "MAX_ACCELERATION",
    "POISSON_DENSITY_SLOPE",
    "STATIC_ONLY_MASK_TYPES",
    "SUPPORTED_ACCELERATION_TYPES",
    "ColdDiffusionAccelerator",
    "DensityNestedKSpaceAccelerator",
    "FractionalVariableDensityAccelerator",
    "KSpaceAccelerator",
    "LearnedPatternAccelerator",
    "LinearKSpaceAccelerator",
    "LowPassAccelerator",
    "MaskGenerator",
    "MaskType",
    "MultiMaskAccelerator",
    "NestedKSpaceAccelerator",
    "PartialFourierKSpaceAccelerator",
    "PoissonDiskKSpaceAccelerator",
    "RadialKSpaceAccelerator",
    "RandomCartesianKSpaceAccelerator",
    "SpiralKSpaceAccelerator",
    "UniformCartesianKSpaceAccelerator",
    "VDCartesian1DAccelerator",
    "VDCartesian2DGaussianAccelerator",
    "VDCartesianCAVAAccelerator",
    "VariableDensityKSpaceAccelerator",
    "accelerator_core_kind",
    "create_kspace_accelerator",
    "create_mask_generator",
    "family_max_acceleration",
    "family_nests_by_construction",
    "family_reads_density_power",
    "family_reads_kwarg",
    "family_reads_line_axis",
    "family_required_kwargs",
    "guaranteed_core_kind",
]
