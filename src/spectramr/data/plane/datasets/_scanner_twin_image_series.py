"""The scanner of the items whose protocol is the readout of one image, repeated over several images. All
data is SIMULATED."""

from __future__ import annotations

from typing import Any

from spectramr.data.plane.datasets._scanner_twin_frames import frame_plays
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

__all__ = ["ImagesScanner"]


class ImagesScanner(TwinScanner):
    """Its lines are the ``(image, ky)`` positions, the image outer."""

    def images(self) -> int:
        """How many images the scan of the config has."""
        raise NotImplementedError

    def plays(self, anatomy: str, protocol: str, preset: str, item_seed: int) -> Any:
        kind = self.config.item
        own = getattr(self.config, kind).line_sampling == "per_image"
        return frame_plays(
            self.config, protocol, preset, item_seed, frames=self.images(),
            own=f"{kind}.lines" if own else None,
        )  # fmt: skip
