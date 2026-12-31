"""``diffusion_motion_correction``: head motion and linear eddy distortion of a diffusion series.

``spectramr_io.cleanup.correct_diffusion`` lays every volume over the reference and turns the
gradient directions with it. The directions travel as ``b_vectors`` in the axes of a ``.bvec`` file.
"""

from __future__ import annotations

import numpy as np
import torch

from spectramr.core.native_extension import extension_submodule
from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.project.series_target import (
    check_reference,
    follow,
    series_of,
    target_mode,
)
from spectramr.data.plane.project.volume_options import one_of, whole
from spectramr.data.plane.project.volume_step import VolumeItem, VolumeStep

__all__ = ["DiffusionMotionCorrection"]

_USER = "diffusion_motion_correction"


@register_transform(
    _USER,
    randomness="none",
    placement="head_augmentation",
    requires=("input", "b_values", "b_vectors"),
    modifies=("input", "target", "b_vectors"),
)
class DiffusionMotionCorrection(VolumeStep):
    """``image`` ``(N, X, Y, Z)`` on the reference volume's positions, with ``b_vectors`` turned."""

    user = _USER

    def __init__(
        self,
        image: str = "input",
        target: str | None = None,
        kind: str = "affine",
        reference: int | None = None,
        interpolation: str = "linear",
    ) -> None:
        super().__init__()
        self.image, self.reference = image, reference
        if reference is not None:
            whole(_USER, 0, reference=reference)
        self.target = one_of(_USER, "target", target, (None, "follow", "keep"))
        self.kind = one_of(_USER, "kind", kind, ("affine", "rigid"))
        self.interpolation = one_of(
            _USER, "interpolation", interpolation, ("linear", "nearest", "bspline")
        )
        self.args_names = ["image", "target", "kind", "reference", "interpolation"]

    def check(self, item: VolumeItem) -> None:
        if any(item.entries.get(k) is None for k in ("b_values", "b_vectors")):
            raise ValueError(
                f"{_USER}: the sample carries no b_values and b_vectors; declare "
                "data.acquisition_metadata.fields: [b_value, bvec] and put the .bval and .bvec "
                "files beside each image"
            )
        item.grid(self.image)
        check_reference(item, self.image, self.reference)
        target_mode(item, self.image, self.target)

    def run(self, item: VolumeItem) -> None:
        lib = extension_submodule(_USER, "cleanup", ("correct_diffusion",))
        table = extension_submodule(_USER, "diffusion", ("fsl_to_lps", "lps_to_fsl"))
        series, grid = series_of(item, self.image), item.grid(self.image)
        follows = target_mode(item, self.image, self.target) == "follow"
        given = item.entries["b_vectors"]
        b_values, b_vectors = (
            np.asarray(v.cpu(), dtype=np.float64) for v in (item.entries["b_values"], given)
        )
        done = lib.correct_diffusion(
            series, grid, b_values, table.fsl_to_lps(b_vectors, grid), reference=self.reference,
            kind=self.kind, interpolation=self.interpolation,
        )  # fmt: skip
        item.write(self.image, done.series)
        if follows:
            follow(item, self.image, done.matrices, self.interpolation)
        item.put["b_vectors"] = torch.as_tensor(table.lps_to_fsl(done.bvecs, grid)).to(given)
