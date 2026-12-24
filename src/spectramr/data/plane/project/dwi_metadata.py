"""``LoadDWIMetadata``: a Python step by design (it reads the ``.bval``/``.bvec`` siblings);
the read and the attach are ``data/scan_sidecars.py``.

``b_values`` are consumed by the ``dwi_adc_monoexp`` loss and the ``adc_mae`` metric,
``b_vectors`` by ``QSpaceDiffusionStrategy``. No dataset in the corpus emits multi-b DWI images
yet, so no training arm exercises this path (roadmap)."""

from __future__ import annotations

from spectramr.data.plane.transform import Transform
from spectramr.data.scan_sidecars import attach_dwi_metadata


class LoadDWIMetadata(Transform):
    """``needs_vectors``: the arm declares ``bvec``, so a record's own b-values do not suffice."""

    def __init__(self, strict: bool = False, needs_vectors: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.strict = strict
        self.needs_vectors = needs_vectors

    apply_transform = attach_dwi_metadata
