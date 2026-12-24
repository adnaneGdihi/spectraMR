"""The flattening-grid companions a cortical-surface volume may carry, in lookup order."""

from __future__ import annotations

#: ``(companion suffix, kind, spectramr_io function)`` of each surface companion, in precedence order.
SURFACE_READS = (
    ("_cortex_flatten.gii", "GIFTI", "read_gifti"),
    ("_cortex_flatten.dscalar.nii", "CIFTI", "read_cifti"),
    ("_cortex_flatten.curv", "FreeSurfer", "read_morph_data"),
)

SURFACE_SUFFIXES = tuple(suffix for suffix, _, _ in SURFACE_READS)
