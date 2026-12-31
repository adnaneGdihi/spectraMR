"""``n4_bias_correction``: the smooth multiplicative shading of an image, divided out.

``spectramr_io.cleanup.n4`` (Tustison et al., IEEE TMI 2010), on the device of the voxels.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from spectramr.core.native_extension import extension_submodule
from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.project.volume_options import names_of, not_negative, positive, whole
from spectramr.data.plane.project.volume_step import VolumeItem, VolumeStep

__all__ = ["N4BiasFieldCorrection"]

_USER = "n4_bias_correction"


def _head(x: Any) -> Any:
    """What is brighter than air: a tenth of the way from the 2nd to the 98th percentile, the rule
    of BET (Smith, 2002)."""
    percentile = extension_submodule(_USER, "quantiles", ("percentile",)).percentile
    low, high = percentile(x, (2.0, 98.0)).unbind()
    return x > low + 0.1 * (high - low)


@register_transform(
    _USER,
    randomness="none",
    placement="head_augmentation",
    modifies=("input", "target"),
)
class N4BiasFieldCorrection(VolumeStep):
    """Each image of ``images`` divided by its own field, or all by the field of ``field_from``."""

    user = _USER

    def __init__(
        self,
        images: Sequence[str] = ("input",),
        field_from: str | None = None,
        mask: str | None = "head",
        shrink: int = 4,
        mesh: Sequence[int] = (1, 1, 1),
        iterations: Sequence[int] = (50, 50, 50, 50),
        tolerance: float = 0.001,
        fwhm: float = 0.15,
        noise: float = 0.01,
        bins: int = 200,
    ) -> None:
        super().__init__()
        self.images, self.field_from = names_of(_USER, "images", images, some=True), field_from
        self.mask, self.shrink, self.bins = mask, shrink, bins
        self.mesh, self.iterations = tuple(mesh), tuple(iterations)
        self.tolerance, self.fwhm, self.noise = tolerance, fwhm, noise
        whole(_USER, 1, shrink=shrink, mesh=self.mesh)
        whole(_USER, 0, iterations=self.iterations)
        whole(_USER, 8, bins=bins)
        not_negative(_USER, tolerance=tolerance)
        positive(_USER, fwhm=fwhm, noise=noise)
        if len(self.mesh) != 3:
            raise ValueError(f"{_USER}: mesh holds one count per voxel axis, got {list(mesh)}")
        self.args_names = [
            "images", "field_from", "mask", "shrink", "mesh", "iterations", "tolerance", "fwhm",
            "noise", "bins",
        ]  # fmt: skip

    def check(self, item: VolumeItem) -> None:
        for name in item.present(self.images):
            item.real(name)
            if self.field_from is not None:
                item.same_grid(name, self.field_from)

    def run(self, item: VolumeItem) -> None:
        shared = None if self.field_from is None else self._field(item, self.field_from)
        fields = {}
        for name in item.present(self.images):
            fields[name] = self._field(item, name) if shared is None else shared
        for name, bias in fields.items():
            item.write(name, item.image(name).data / bias)

    def _field(self, item: VolumeItem, name: str) -> Any:
        x = item.real(name)
        if self.mask == "head":
            mask = _head(x)
        else:
            mask = None if self.mask is None else item.mask(self.mask, name)
        n4 = extension_submodule(_USER, "cleanup", ("n4",)).n4
        return n4(
            x, mask, shrink=self.shrink, mesh=self.mesh, iterations=self.iterations,
            tolerance=self.tolerance, fwhm=self.fwhm, noise=self.noise, bins=self.bins,
        ).field  # fmt: skip
