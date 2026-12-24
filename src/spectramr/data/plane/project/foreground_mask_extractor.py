"""``ForegroundMaskExtractor`` on the plane.

The sidecar lookup reads files next to the source image, so it runs here, as the owner's, and
adds a lazily read ``LabelMap``; the in-memory threshold is a Rust stage
(``transforms::project::foreground``). The stage is named per instance, not on the class, so a
native chain calls this ``apply_transform`` (sidecar first) instead of the stage alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from spectramr.data.chain.registry import register_transform
from spectramr.data.index.file_lookup import _find_sidecar_mask
from spectramr.data.plane._native import native
from spectramr.data.plane.image import LabelMap
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import Transform


@register_transform(
    "foreground_mask",
    randomness="none",
    placement="declared",
    produces=("foreground_mask",),
)
class ForegroundMaskExtractor(Transform):
    def __init__(
        self,
        source_image: str = "input",
        mask_name: str = "foreground_mask",
        threshold: float = 0.05,
        allow_lazy: bool = True,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        copy: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(include=include, exclude=exclude, copy=copy, **kwargs)
        self._plane_stage = "ForegroundMaskExtractor"
        self.source_image = source_image
        self.mask_name = mask_name
        self.threshold = float(threshold)
        self.allow_lazy = allow_lazy

    def _plane_options(self) -> dict[str, object]:
        return {
            "source_image": self.source_image,
            "mask_name": self.mask_name,
            "threshold": self.threshold,
        }

    def apply_transform(self, subject: Subject) -> Subject:
        if self.source_image not in subject or self.mask_name in subject:
            return native.plane_stage_apply(self, subject)
        image = subject[self.source_image]
        path = getattr(image, "path", None)
        if path is not None:
            sidecar = _find_sidecar_mask(Path(path))
            if sidecar is not None:
                subject.add_image(LabelMap(str(sidecar)), self.mask_name)
                return subject
        if self.allow_lazy:
            return native.plane_stage_apply(self, subject)
        raise ValueError(
            f"ForegroundMaskExtractor: no sidecar mask for {getattr(image, 'path', '<in-memory>')} "
            "and the lazy fallback is disabled (allow_lazy=false); no mask can be attached."
        )
