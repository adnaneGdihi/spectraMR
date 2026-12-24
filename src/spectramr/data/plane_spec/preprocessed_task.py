"""The task a preprocessed record serves."""

from __future__ import annotations

from enum import Enum


class TaskType(str, Enum):  # noqa: UP042
    """Supported task types for preprocessing output loading."""

    RECONSTRUCTION = "reconstruction"
    SUPER_RESOLUTION = "super_resolution"
    FIELD_TRANSLATION = "field_translation"
    DENOISING = "denoising"
    COIL_COMBINATION = "coil_combination"
    KSPACE_GENERATION = "kspace_generation"
    MOTION_CORRECTION = "motion_correction"


_KSPACE_ARTIFACT = "kspace"
