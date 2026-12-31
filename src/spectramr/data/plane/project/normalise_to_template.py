"""``normalise_to_template``: a head carried to a template the user supplies.

``spectramr_io.spatial.to_template``: rigid, affine, then a deformation by local correlation. Every
image of the sample moves together, or the step refuses.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.core.native_extension import extension_submodule
from spectramr.data.chain.registry import register_transform
from spectramr.data.encodings import read_nifti
from spectramr.data.plane.project.volume_frame import grid_of, real_volume
from spectramr.data.plane.project.volume_options import names_of, one_of, positive, whole
from spectramr.data.plane.project.volume_step import VolumeItem, VolumeStep
from spectramr.data.stage_common.reference_grid import same_grid

__all__ = ["NormaliseToTemplate"]

_USER = "normalise_to_template"


@register_transform(
    _USER,
    randomness="none",
    placement="head_augmentation",
    modifies=("input", "target"),
)
class NormaliseToTemplate(VolumeStep):
    """``image`` is fitted to the template; it and the images of ``apply_to`` end on its grid."""

    user = _USER
    regrids = True

    def __init__(
        self,
        template: str,
        image: str = "input",
        apply_to: Sequence[str] = ("target",),
        template_mask: str | None = None,
        mask: str | None = None,
        interpolation: str = "linear",
        iterations: Sequence[int] = (100, 100, 50),
        smoothing_mm: float | None = None,
        radius: int = 2,
    ) -> None:
        super().__init__()
        self.template, self.template_mask = str(template), template_mask
        self.image, self.mask = image, mask
        self.apply_to = names_of(_USER, "apply_to", apply_to)
        # `resample_to` takes no bspline along with a displacement.
        self.interpolation = one_of(_USER, "interpolation", interpolation, ("linear", "nearest"))
        self.iterations, self.smoothing_mm, self.radius = tuple(iterations), smoothing_mm, radius
        if image in self.apply_to:
            raise ValueError(f"{_USER}: apply_to names the image {image!r}, which always moves")
        if mask is not None and template_mask is None:
            raise ValueError(f"{_USER}: mask needs template_mask; both heads are cut to the brain")
        whole(_USER, 0, iterations=self.iterations)
        whole(_USER, 1, radius=radius)
        if smoothing_mm is not None:
            positive(_USER, smoothing_mm=smoothing_mm)
        volume, affine = self._read(self.template)
        self._volume = volume
        self._grid = grid_of(_USER, "template", affine, volume.shape)
        self._affine = np.asarray(affine, dtype=np.float64)
        self._brain = None
        if template_mask is not None:
            brain, at = self._read(template_mask)
            if brain.shape != volume.shape or not same_grid(volume.shape, affine, at):
                raise ValueError(f"{_USER}: {template_mask} is not on the grid of {template}")
            self._brain = brain
        parts = [volume.numpy().tobytes(), self._affine.tobytes()]
        parts += [] if self._brain is None else [self._brain.numpy().tobytes()]
        #: What the transform signature holds: the template's content, not where it lies.
        self.template_digest = hashlib.blake2b(b"".join(parts), digest_size=16).hexdigest()
        self.args_names = [
            "template", "image", "apply_to", "template_mask", "mask", "interpolation",
            "iterations", "smoothing_mm", "radius",
        ]  # fmt: skip

    @staticmethod
    def _read(path: str) -> tuple[Any, Any]:
        if not Path(path).is_file():
            raise FileNotFoundError(f"{_USER}: no file {path}; no template ships with spectraMR")
        data, affine = read_nifti(path)
        return real_volume(_USER, path, data), affine

    @property
    def signature_options(self) -> list[str]:
        """The template by its content, not by where it lies."""
        files = {"template", "template_mask"}
        return ["template_digest", *(o for o in self.args_names if o not in files)]

    def _moving(self, item: VolumeItem) -> list[str]:
        return item.present([self.image, *self.apply_to])

    def check(self, item: VolumeItem) -> None:
        moving = self._moving(item)
        if left := item.left_out(moving):
            raise ValueError(
                f"{_USER}: {left} would stay on the scan's grid; name them in apply_to"
            )
        item.refuse_directions()
        item.real(self.image)
        for name in moving:
            item.grid(name)
            if item.images[name].data.is_complex():
                raise ValueError(f"{_USER}: {name!r} is complex; it takes real channels")
        if self.mask is not None:
            item.mask(self.mask, self.image)

    def places_after(self, places: Mapping[str, Any]) -> Mapping[str, Any]:
        there = (tuple(self._volume.shape), self._affine)
        return {**places, **dict.fromkeys((self.image, *self.apply_to), there)}

    def outline(self, item: VolumeItem) -> None:
        for name in self._moving(item):
            data = item.images[name].data
            zeros = data.new_zeros((data.shape[0], *self._volume.shape))
            item.write(name, zeros, self._affine)

    def run(self, item: VolumeItem) -> None:
        lib = extension_submodule(_USER, "spatial", ("to_template", "resample_to"))
        scan, grid = item.real(self.image), item.grid(self.image)
        brain = None if self._brain is None else self._brain.to(scan.device)
        fit = lib.to_template(
            scan, grid, self._volume.to(scan.device), self._grid,
            scan_mask=None if self.mask is None else item.mask(self.mask, self.image).float(),
            template_mask=brain, iterations=self.iterations, smoothing_mm=self.smoothing_mm,
            radius=self.radius,
        )  # fmt: skip
        for name in self._moving(item):
            image = item.image(name, label=True)
            how = "nearest" if image.label else self.interpolation
            laid = lib.resample_to(
                image.data.float(), item.grid(name), self._grid, fit.matrix,
                displacement=fit.displacement, interpolation=how,
            )  # fmt: skip
            item.write(name, laid, self._affine)
