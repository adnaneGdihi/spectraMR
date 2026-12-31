"""The registered analysis steps, one module per family; importing the package registers them."""

from spectramr.infrastructure.analysis.steps import (
    cleanup,
    diffusion,
    elastography,
    fmri,
    fmri_models,
    measures,
    sequences,
    spatial,
    tracking,
)

__all__ = [
    "cleanup",
    "diffusion",
    "elastography",
    "fmri",
    "fmri_models",
    "measures",
    "sequences",
    "spatial",
    "tracking",
]
