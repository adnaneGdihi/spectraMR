"""``susceptibility_unwarp``: the distortion of an echo-planar pair with opposite phase encoding.

``spectramr_io.cleanup`` fits one field to the two images (Andersson et al., NeuroImage 2003) and
corrects both by it. ``dataset_type: fmri`` serves such a pair (a run and its ``sibling`` target),
and so does ``nifti_paired``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from spectramr.core.native_extension import extension_submodule
from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.project.volume_options import names_of, not_negative, one_of
from spectramr.data.plane.project.volume_step import VolumeItem, VolumeStep

__all__ = ["SusceptibilityUnwarp"]

_USER = "susceptibility_unwarp"


@register_transform(
    _USER,
    randomness="none",
    placement="head_augmentation",
    requires=("input", "target"),
    produces=("susceptibility_field",),
    modifies=("input", "target"),
)
class SusceptibilityUnwarp(VolumeStep):
    """``up`` and ``down`` on the undistorted geometry, the images of ``like_up`` and ``like_down``
    with them, and the field (voxels along the phase-encode axis, the shift of ``up``)."""

    user = _USER

    def __init__(
        self,
        up: str = "input",
        down: str = "target",
        axis: int | None = None,
        like_up: Sequence[str] = (),
        like_down: Sequence[str] = (),
        smooth: float = 0.02,
    ) -> None:
        super().__init__()
        self.up, self.down, self.smooth = up, down, smooth
        self.axis = one_of(_USER, "axis", axis, (None, 0, 1, 2))
        self.like_up = names_of(_USER, "like_up", like_up)
        self.like_down = names_of(_USER, "like_down", like_down)
        every = [up, down, *self.like_up, *self.like_down]
        if len(set(every)) != len(every):
            raise ValueError(f"{_USER}: an image has one phase-encode direction; got {every}")
        not_negative(_USER, smooth=smooth)
        self.args_names = ["up", "down", "axis", "like_up", "like_down", "smooth"]

    def check(self, item: VolumeItem) -> None:
        self._axis(item)
        for name in (self.up, *self.like_up, self.down, *self.like_down):
            item.real(name)
            item.same_grid(name, self.up)

    def outline(self, item: VolumeItem) -> None:
        zeros = torch.zeros_like(item.real(self.up))
        item.add("susceptibility_field", zeros[None], self.up)

    def run(self, item: VolumeItem) -> None:
        lib = extension_submodule(_USER, "cleanup", ("estimate_susceptibility", "unwarp"))
        axis = self._axis(item)
        # The root mean square over the frames, so two runs of unequal length keep one scale.
        up, down = (item.real(n) / item.image(n).data.shape[0] ** 0.5 for n in (self.up, self.down))
        field = lib.estimate_susceptibility(up, down, axis=axis, smooth=self.smooth).field
        for names, polarity in (((self.up, *self.like_up), 1), ((self.down, *self.like_down), -1)):
            for name in names:
                data = item.image(name).data.float()
                item.write(name, lib.unwarp(data, field, axis=axis, polarity=polarity))
        item.add("susceptibility_field", field[None], self.up)

    def _axis(self, item: VolumeItem) -> int:
        """The declared voxel axis, or the one the loader stamps (``data.fmri.phase_encode_axis``,
        an index into ``(T, X, Y, Z)``)."""
        stamped: Any = item.entries.get("phase_encode_axis")
        found = None if stamped is None else int(stamped) % 4 - 1
        if self.axis is None and found is None:
            raise ValueError(
                f"{_USER}: the sample carries no phase_encode_axis; declare axis (0, 1 or 2)"
            )
        if self.axis is not None and found is not None and self.axis != found:
            raise ValueError(
                f"{_USER}: axis {self.axis} contradicts the loader's phase_encode_axis {stamped}, "
                f"voxel axis {found}"
            )
        axis = found if self.axis is None else self.axis
        if axis not in (0, 1, 2):
            raise ValueError(f"{_USER}: phase_encode_axis {stamped} is the frame axis")
        return axis
