"""``KSpaceTruncation`` as a Rust stage (``transforms::project::truncation``).

The constructor's check is the owner's. The k-space window is cut bitwise; image-domain
resampling agrees with the owner's FFTs to rounding.
"""

from __future__ import annotations

from spectramr.data.plane.transform import NativeStage, Transform


class KSpaceTruncation(NativeStage, Transform):
    _plane_stage = "KSpaceTruncation"

    def __init__(self, size: tuple[int, int], kspace_dataset: bool, **kwargs) -> None:
        super().__init__(**kwargs)
        self.size = (int(size[0]), int(size[1]))
        self.kspace_dataset = bool(kspace_dataset)
        if min(self.size) < 1:
            raise ValueError(f"kspace_truncation must be two positive integers, got {size}")
