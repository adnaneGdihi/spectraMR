"""``SlabToChannel`` and ``SelectMiddleSlice`` as Rust stages (``transforms::project::layout``).

The owner flattens an image when its first spatial axis, not its depth, exceeds one voxel; that
choice is named for the stage (``_flatten_when``: ``width_above_one``, or ``depth_above_one``)
and handed to it in ``_plane_options()``, where it is derived, not a user knob.
"""

from __future__ import annotations

from collections.abc import Sequence

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.transform import NativeStage, Transform


@register_transform(
    "slab_to_channel",
    randomness="none",
    placement="declared",
    modifies=("input", "target"),
)
class SlabToChannel(NativeStage, Transform):
    _plane_stage = "SlabToChannel"
    _flatten_when = "width_above_one"

    def __init__(
        self,
        include: Sequence[str] = ("input", "target"),
        exclude: Sequence[str] | None = None,
        copy: bool = True,
        **kwargs,
    ):
        super().__init__(include=include, exclude=exclude, copy=copy, **kwargs)

    def _plane_options(self) -> dict[str, object]:
        return {"include": self.include, "flatten_when": self._flatten_when}


@register_transform(
    "select_middle_slice",
    randomness="none",
    placement="declared",
    modifies=("target",),
)
class SelectMiddleSlice(NativeStage, Transform):
    _plane_stage = "SelectMiddleSlice"

    def __init__(
        self,
        include: Sequence[str] = ("target",),
        exclude: Sequence[str] | None = None,
        copy: bool = True,
        **kwargs,
    ):
        super().__init__(include=include, exclude=exclude, copy=copy, **kwargs)
