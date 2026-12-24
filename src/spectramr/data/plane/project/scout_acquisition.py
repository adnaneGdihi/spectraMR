"""``ScoutAcquisitionTransform`` as a Rust stage (``transforms::project::scout``). Not registered: the owner keeps the registry name.

The constructor's checks run in Rust (``plane_project_check``) with the owner's messages. The
k-space window is bitwise; the image-domain scout agrees with the owner's FFTs to rounding.
"""

from __future__ import annotations

from collections.abc import Sequence

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform


@register_transform(
    "scout_acquisition",
    randomness="none",
    placement="declared",
    produces=("scout",),
)
class ScoutAcquisitionTransform(NativeStage, Transform):
    _plane_stage = "ScoutAcquisitionTransform"

    def __init__(
        self,
        scout_resolution: tuple[int, int] = (32, 32),
        domain: str = "kspace",
        keys: Sequence[str] = ("input",),
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(
            "ScoutAcquisitionTransform",
            {"scout_resolution": scout_resolution, "domain": domain},
        )
        self.scout_resolution = tuple(scout_resolution)
        self.domain = domain
        self.keys = tuple(keys)
