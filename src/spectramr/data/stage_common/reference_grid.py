"""How ``_ResampleToReferenceTransform`` picks its reference image and decides two affines are
registered, shared by the plane step and its torchio twin."""

from __future__ import annotations

import numpy as np

#: Keys tried in order to find the reference image.
REFERENCE_PRIORITY = ("image", "input", "kspace")

#: Maximum affine origin offset (mm) before two volumes count as unregistered.
AFFINE_TOLERANCE_MM = 10.0


def affine_origins_close(self, affine_a, affine_b) -> bool:
    """Check if two affines have similar origins (translation component)."""
    origin_a = np.array(affine_a[:3, 3], dtype=np.float64)
    origin_b = np.array(affine_b[:3, 3], dtype=np.float64)
    offset = float(np.linalg.norm(origin_a - origin_b))
    return offset < self._AFFINE_TOLERANCE_MM
