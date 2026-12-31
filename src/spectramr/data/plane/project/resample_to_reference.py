"""``_ResampleToReferenceTransform`` on the plane.

``stage_common.reference_grid`` decides per image from the positions in the files. A resample is the
plane ``Resample`` with the reference image as its target; the chain gives every image the affine of
the reference afterwards (``EnsureSpatialConsistency``). In a chain the transform is a Python step,
since the walk needs every image."""

from __future__ import annotations

from spectramr.data.plane.resample import Resample
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import Transform
from spectramr.data.stage_common import reference_grid


class _ResampleToReferenceTransform(Transform):
    _REFERENCE_PRIORITY = reference_grid.REFERENCE_PRIORITY

    def _steps(self, grids: dict) -> tuple[str, dict[str, str]]:
        """The reference image, and what each other image needs (``reference_grid.grid_step``)."""
        ref = next((c for c in self._REFERENCE_PRIORITY if c in grids), next(iter(grids)))
        return ref, {n: reference_grid.grid_step(ref, n, grids) for n in grids if n != ref}

    def apply_transform(self, subject: Subject) -> Subject:
        names = subject.get_images_names()
        if len(names) < 2:
            return subject
        ref_name, steps = self._steps(
            {n: (subject[n].spatial_shape, subject[n].affine) for n in names}
        )
        ref = subject[ref_name]
        for name, step in steps.items():
            if step == "resample":
                subject = Resample(target=ref, include=[name])(subject)
        return subject

    def _plane_keeps(self, images: dict) -> bool:
        """Whether the walk leaves these images (``{name: ((C, X, Y, Z), affine)}``) as they are."""
        if len(images) < 2:
            return True
        _, steps = self._steps({n: (tuple(shape[1:]), a) for n, (shape, a) in images.items()})
        return set(steps.values()) == {"keep"}

    # Every branch replaces images and writes into none, so the call needs no deep copy.
    _plane_native_apply = apply_transform
