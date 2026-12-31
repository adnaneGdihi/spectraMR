"""``gibbs_unringing``: Gibbs ringing removed by local subvoxel shifts (Kellner et al., 2016),
``spectramr_io.cleanup.unring`` on the device of the voxels."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr.core.native_extension import extension_submodule
from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.project.volume_options import names_of, whole
from spectramr.data.plane.project.volume_step import VolumeItem, VolumeStep

__all__ = ["GibbsUnringing"]

_USER = "gibbs_unringing"


@register_transform(
    _USER,
    randomness="none",
    placement="head_augmentation",
    modifies=("input", "target"),
)
class GibbsUnringing(VolumeStep):
    """Every channel of each image of ``images``, in the plane of the voxel ``axes``."""

    user = _USER

    def __init__(
        self,
        images: Sequence[str] = ("input",),
        axes: Sequence[int] = (0, 1),
        shifts: int = 20,
        window: Sequence[int] = (1, 3),
    ) -> None:
        super().__init__()
        self.images = names_of(_USER, "images", images, some=True)
        self.axes, self.shifts, self.window = tuple(axes), shifts, tuple(window)
        whole(_USER, 0, axes=self.axes)
        whole(_USER, 1, shifts=shifts, window=self.window)
        if len(self.axes) != 2 or len({*self.axes} & {0, 1, 2}) != 2:
            raise ValueError(
                f"{_USER}: axes are the two in-plane voxel axes, out of 0, 1 and 2; got {axes}"
            )
        if len(self.window) != 2 or self.window[0] > self.window[1]:
            raise ValueError(
                f"{_USER}: window is [first, last] with 1 <= first <= last, got {window}"
            )
        self.args_names = ["images", "axes", "shifts", "window"]

    def check(self, item: VolumeItem) -> None:
        for name in item.present(self.images):
            item.image(name)

    def run(self, item: VolumeItem) -> None:
        unring = extension_submodule(_USER, "cleanup", ("unring",)).unring
        axes = (self.axes[0] + 1, self.axes[1] + 1)
        for name in item.present(self.images):
            data = item.image(name).data
            item.write(name, unring(data, axes=axes, shifts=self.shifts, window=self.window))
