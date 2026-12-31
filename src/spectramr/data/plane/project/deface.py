"""``deface``: what lies in front of and below the brain cleared from head images.

``spectramr_io.cleanup.deface``, a plane laid against the brain mask. Not a certified anonymisation.
"""

from __future__ import annotations

from collections.abc import Sequence

from spectramr.core.native_extension import extension_submodule
from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.project.volume_options import names_of, not_negative
from spectramr.data.plane.project.volume_step import VolumeItem, VolumeStep

__all__ = ["Deface"]

_USER = "deface"
#: What other steps add that holds no anatomy of a face.
_FACELESS = {"brain_mask", "motion_covered", "susceptibility_field"}


@register_transform(
    _USER,
    randomness="none",
    placement="head_augmentation",
    modifies=("input", "target"),
)
class Deface(VolumeStep):
    """The face of ``image`` cleared in every image of ``apply_to``, which share its grid. An image
    of the sample that would keep its face is refused by name."""

    user = _USER
    #: A debug snapshot shows nothing of the sample before this step (``withheld``).
    removes_face = True

    def __init__(
        self,
        image: str = "input",
        apply_to: Sequence[str] = ("input", "target"),
        mask: str | None = None,
        margin_mm: float = 5.0,
        angle_deg: float = 20.0,
        fill: float = 0.0,
    ) -> None:
        super().__init__()
        self.image, self.apply_to = image, names_of(_USER, "apply_to", apply_to)
        not_negative(_USER, margin_mm=margin_mm, angle_deg=angle_deg)
        self.mask, self.margin_mm = mask, float(margin_mm)
        self.angle_deg, self.fill = float(angle_deg), float(fill)
        if not {"input", "target", image} <= {*self.apply_to}:
            raise ValueError(
                f"{_USER}: apply_to must hold 'input', 'target' and the image {image!r}: a face "
                f"left in one of them is still there; got {list(apply_to)}"
            )
        if self.angle_deg >= 90 or not abs(self.fill) < float("inf"):
            raise ValueError(
                f"{_USER}: angle_deg must be below 90 and fill finite, got {angle_deg}, {fill}"
            )
        self.args_names = ["image", "apply_to", "mask", "margin_mm", "angle_deg", "fill"]

    def check(self, item: VolumeItem) -> None:
        item.grid(self.image)
        names = item.present(self.apply_to)
        if left := [n for n in item.left_out(names) if n not in _FACELESS]:
            raise ValueError(f"{_USER}: {left} would keep the face; name them in apply_to")
        for name in names:
            item.same_grid(name, self.image)
        if self.mask is not None:
            item.mask(self.mask, self.image)

    def run(self, item: VolumeItem) -> None:
        deface = extension_submodule(_USER, "cleanup", ("deface",)).deface
        volume = item.real(self.image)
        grid = item.grid(self.image)
        brain = None if self.mask is None else item.mask(self.mask, self.image)
        removed = deface(
            volume, grid, brain, margin_mm=self.margin_mm, angle_deg=self.angle_deg
        ).removed
        for name in item.present(self.apply_to):
            item.write(name, item.image(name, label=True).data.masked_fill(removed, self.fill))
