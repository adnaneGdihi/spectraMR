"""``register_to_reference``: images of a sample laid over another image of it.

``spectramr_io.spatial`` finds the transform and resamples, on the device of the voxels. The step
is mounted before the chain gives every image one affine, which would hide where the scans lie.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.project.volume_frame import content_digest, spatial
from spectramr.data.plane.project.volume_options import names_of, one_of
from spectramr.data.plane.project.volume_step import VolumeItem, VolumeStep

__all__ = ["RegisterToReference"]

_USER = "register_to_reference"
_CHOICES = {
    "kind": ("translation", "rigid", "affine"),
    "metric": ("mutual_information", "mean_squares"),
    "interpolation": ("linear", "nearest", "bspline"),
}


@register_transform(
    _USER,
    randomness="none",
    placement="head_augmentation",
    requires=("input", "target"),
    modifies=("input",),
)
class RegisterToReference(VolumeStep):
    """Each image of ``moving`` gets its own fit to ``reference`` and ends on its grid."""

    user = _USER
    regrids = True

    def __init__(
        self,
        reference: str = "target",
        moving: str | Sequence[str] = ("input",),
        kind: str = "rigid",
        metric: str = "mutual_information",
        interpolation: str = "linear",
    ) -> None:
        super().__init__()
        self.reference = reference
        self.moving = (
            (moving,) if isinstance(moving, str) else names_of(_USER, "moving", moving, some=True)
        )
        self.kind, self.metric, self.interpolation = kind, metric, interpolation
        for option, known in _CHOICES.items():
            one_of(_USER, option, getattr(self, option), known)
        if reference in self.moving:
            raise ValueError(
                f"{_USER}: moving must name images other than the reference {reference!r}, got "
                f"{list(self.moving)}"
            )
        self.args_names = ["reference", "moving", *_CHOICES]
        #: The matrix found for each pair of volumes, by their content: a fit takes seconds and every
        #: epoch serves the same pair again.
        self._found: dict[bytes, Any] = {}

    def check(self, item: VolumeItem) -> None:
        for name in (self.reference, *item.present(self.moving)):
            item.real(name)
            item.grid(name)
            if self.reference in item.twins(name):
                raise ValueError(
                    f"{_USER}: {name!r} is another name of the reference {self.reference!r}"
                )

    def run(self, item: VolumeItem) -> None:
        for name in item.present(self.moving):
            item.write(name, self._laid_over(item, name), item.images[self.reference].affine)

    def places_after(self, places: Mapping[str, Any]) -> Mapping[str, Any]:
        if self.reference not in places:
            return places
        return {**places, **dict.fromkeys(self.moving, places[self.reference])}

    def outline(self, item: VolumeItem) -> None:
        for name in item.present(self.moving):
            data = item.images[name].data
            size = item.images[self.reference].data.shape[1:]
            zeros = data.new_zeros((data.shape[0], *size))
            item.write(name, zeros, item.images[self.reference].affine)

    def _laid_over(self, item: VolumeItem, name: str) -> Any:
        """Image ``name`` on the grid of the reference."""
        to, own = item.grid(self.reference), item.grid(name)
        pair = [item.images[n] for n in (self.reference, name)]
        key = content_digest(*(part for v in pair for part in (v.data, v.affine)))
        if (matrix := self._found.get(key)) is None:
            matrix = self._found[key] = self._fit(item, name, to, own)
        data = item.images[name].data.float()
        return spatial(_USER).resample_to(data, own, to, matrix, interpolation=self.interpolation)

    def _fit(self, item: VolumeItem, name: str, to: Any, own: Any) -> Any:
        """The matrix that lays image ``name`` over the reference."""
        lib = spatial(_USER)
        fixed, moving = item.real(self.reference), item.real(name)
        first = None
        if self.kind == "affine":  # a stretch is found reliably only from a rigid fit
            first = lib.register(fixed, to, moving, own, kind="rigid", metric=self.metric).matrix
        return lib.register(
            fixed, to, moving, own, kind=self.kind, metric=self.metric, initial=first
        ).matrix
