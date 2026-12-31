"""``brain_extraction``: the brain mask of an image, and the images it is applied to.

The mask is ``spectramr_io.spatial.brain_mask``, a surface grown in the volume without a trained
network, on the device of the voxels.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.project.volume_frame import spatial
from spectramr.data.plane.project.volume_options import names_of, positive, whole
from spectramr.data.plane.project.volume_step import VolumeItem, VolumeStep

__all__ = ["BrainExtraction"]

_USER = "brain_extraction"


@register_transform(
    _USER,
    randomness="none",
    placement="head_augmentation",
    produces=("brain_mask",),
    modifies=("input", "target"),
)
class BrainExtraction(VolumeStep):
    """Adds the mask of ``image`` as ``brain_mask`` and clears what lies outside it in ``apply_to``,
    images on the grid of ``image``."""

    user = _USER

    def __init__(
        self,
        image: str = "input",
        apply_to: Sequence[str] = (),
        threshold: float = 0.5,
        smoothness: float = 2.0,
        iterations: int = 1000,
        height_mm: float | None = 150.0,
    ) -> None:
        super().__init__()
        self.image, self.apply_to = image, names_of(_USER, "apply_to", apply_to)
        positive(_USER, threshold=threshold, smoothness=smoothness)
        whole(_USER, 1, iterations=iterations)
        if threshold >= 1:
            raise ValueError(f"{_USER}: threshold must be in (0, 1), got {threshold}")
        if height_mm is not None:
            positive(_USER, height_mm=height_mm)
        self.threshold, self.smoothness = float(threshold), float(smoothness)
        self.iterations, self.height_mm = iterations, height_mm
        self.args_names = [
            "image", "apply_to", "threshold", "smoothness", "iterations", "height_mm",
        ]  # fmt: skip

    def check(self, item: VolumeItem) -> None:
        item.grid(self.image)
        for name in item.present(self.apply_to):
            item.same_grid(name, self.image)

    def run(self, item: VolumeItem) -> None:
        mask = spatial(_USER).brain_mask(
            item.real(self.image), item.grid(self.image), threshold=self.threshold,
            smoothness=self.smoothness, iterations=self.iterations, height_mm=self.height_mm,
        )[None]  # fmt: skip
        for name in item.present(self.apply_to):
            item.write(name, item.image(name, label=True).data.masked_fill(~mask, 0))
        item.add("brain_mask", mask, self.image, label=True)

    def outline(self, item: VolumeItem) -> None:
        item.add(
            "brain_mask", torch.zeros_like(item.real(self.image))[None], self.image, label=True
        )
