"""Analyses of images, tables and sequences, declared in a YAML and run by ``spectramr analyse``.

``registry`` holds the steps, ``plan`` checks a declared chain without reading a voxel, ``runner``
runs it. Research calculations, not a clinical tool.
"""

from spectramr.infrastructure.analysis import steps  # noqa: F401  registers every step
from spectramr.infrastructure.analysis.registry import (
    ANALYSIS_STEPS,
    AnalysisOptions,
    get_analysis,
    register_analysis,
)

__all__ = ["ANALYSIS_STEPS", "AnalysisOptions", "get_analysis", "register_analysis"]
