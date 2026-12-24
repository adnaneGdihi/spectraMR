"""``_ResampleToReferenceTransform`` on the plane.

The walk over the images is here and the branch choice is ``stage_common.reference_grid``, shared
with the owner; an affine-aware resample is the plane ``Resample`` called as the owner calls
``tio.Resample`` (so its history entry is written first, with the reference image as its target),
and the two branches that rebuild an image run the Rust stage ``transforms::project::resample_ref``.
In a chain the transform is a Python step, since each branch needs the walk. Bitwise on both
backends."""

from __future__ import annotations

import numpy as np

from spectramr.data.plane._native import native
from spectramr.data.plane.resample import Resample
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import Transform
from spectramr.data.stage_common import reference_grid


class _ReplaceImage(Transform):
    """The stage that rebuilds one image on the reference grid (not a transform of its own)."""

    _plane_stage = "_ResampleToReferenceTransform"

    def apply_transform(self, subject: Subject) -> Subject:
        raise TypeError("_ReplaceImage runs only through _ResampleToReferenceTransform")


_REPLACE = _ReplaceImage()


class _ResampleToReferenceTransform(Transform):
    _REFERENCE_PRIORITY = reference_grid.REFERENCE_PRIORITY
    _AFFINE_TOLERANCE_MM = reference_grid.AFFINE_TOLERANCE_MM
    _affine_origins_close = reference_grid.affine_origins_close

    def apply_transform(self, subject: Subject) -> Subject:
        names = subject.get_images_names()
        if len(names) < 2:
            return subject
        ref_name = next((c for c in self._REFERENCE_PRIORITY if c in names), names[0])
        ref = subject[ref_name]
        ref_shape, ref_affine = ref.spatial_shape, ref.affine
        for name in names:
            if name == ref_name:
                continue
            other = subject[name]
            close = self._affine_origins_close(ref_affine, other.affine)
            if other.spatial_shape == ref_shape:
                if not close:
                    self._replace(subject, name, ref_name, crop_pad=False)
            elif close:
                subject = Resample(target=ref, include=[name])(subject)
            else:
                self._replace(subject, name, ref_name, crop_pad=True)
        return subject

    def _plane_keeps(self, images: dict) -> bool:
        """Whether the walk leaves these images (``{name: ((C, X, Y, Z), affine)}``) as they are."""
        names = list(images)
        if len(names) < 2:
            return True
        ref_name = next((c for c in self._REFERENCE_PRIORITY if c in names), names[0])
        ref_shape, ref_affine = images[ref_name]
        ref_affine = np.asarray(ref_affine)
        return all(
            tuple(shape[1:]) == tuple(ref_shape[1:])
            and self._affine_origins_close(ref_affine, np.asarray(affine))
            for shape, affine in images.values()
        )

    # Every branch replaces images and writes into none, so the call needs no deep copy.
    _plane_native_apply = apply_transform

    @staticmethod
    def _replace(subject: Subject, name: str, ref_name: str, crop_pad: bool) -> None:
        overrides = {"name": name, "reference": ref_name, "crop_pad": crop_pad}
        native.plane_stage_apply(_REPLACE, subject, overrides)
