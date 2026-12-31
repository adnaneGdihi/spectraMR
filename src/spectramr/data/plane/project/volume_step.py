"""A step on whole volumes, written once for one item: ``VolumeStep.run`` gets a :class:`VolumeItem`,
of a subject on the host or of row ``i`` of a device batch, and changes it."""

from __future__ import annotations

import copy
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch

from spectramr.data.plane.compose import Compose
from spectramr.data.plane.constants import INTENSITY, LABEL
from spectramr.data.plane.image import LabelMap, ScalarImage
from spectramr.data.plane.image_names import names_of_batch, names_of_subject
from spectramr.data.plane.project.volume_frame import grid_of, host_affine, real_volume
from spectramr.data.plane.transform import Transform
from spectramr.data.stage_common.reference_grid import same_grid

__all__ = ["Volume", "VolumeItem", "VolumeStep", "outlined_chain", "regridding_steps"]

#: ``((X, Y, Z), affine)``
Place = tuple[tuple[int, ...], Any]


@dataclass(frozen=True)
class Volume:
    """``data`` ``(C, X, Y, Z)`` with its RAS ``affine`` on the host."""

    data: Any
    affine: np.ndarray
    label: bool = False


@dataclass
class VolumeItem:
    """The images and other entries of one sample; ``new`` and ``put`` hold what a step wrote."""

    user: str
    images: dict[str, Volume]
    entries: Mapping[str, Any]
    new: dict[str, Volume] = field(default_factory=dict)
    put: dict[str, Any] = field(default_factory=dict)
    #: Name -> the other names the loader gave its image (``image_names``).
    names: Mapping[str, Sequence[str]] = field(default_factory=dict)

    def twins(self, name: str) -> list[str]:
        """The other names of image ``name``; one a step gave another shape is an image apart."""
        x = self.images[name].data
        others = (n for n in self.names.get(name, ()) if n in self.images)
        return [n for n in others if _form(self.images[n].data) == _form(x)]

    def left_out(self, names: Sequence[str]) -> list[str]:
        """The voxels of the sample that a step on ``names`` does not reach, by name."""
        reached = {*names, *(t for n in names for t in self.twins(n))}
        size = self.images[names[0]].data.shape[1:]
        arrays = (k for k, v in self.entries.items() if torch.is_tensor(v) and v.shape[-3:] == size)
        return sorted({*self.images, *arrays} - reached)

    def image(self, name: str, *, label: bool = False) -> Volume:
        """Image ``name``; a label map is refused unless ``label``."""
        if name not in self.images:
            raise ValueError(f"{self.user}: no image {name!r}; the sample has {list(self.images)}")
        if self.images[name].label and not label:
            raise ValueError(
                f"{self.user}: {name!r} is a label map; its values are not intensities"
            )
        return self.images[name]

    def present(self, names: Sequence[str]) -> list[str]:
        """``names``, less a ``target`` the sample lacks (inference serves none) and a second name
        of an image already named."""
        out: list[str] = []
        for n in names:
            if n == "target" and n not in self.images:
                continue
            self.image(n, label=True)
            if not any(t in out for t in self.twins(n)):
                out.append(n)
        return out

    def write(self, name: str, data: Any, affine: Any = None) -> None:
        """New voxels of image ``name``, under every name it has, in the dtype it had."""
        old = self.images[name]
        at = old.affine if affine is None else affine
        volume = replace(old, data=data.to(old.data.dtype), affine=at)
        for n in (name, *self.twins(name)):
            self.images[n] = self.new[n] = volume

    def add(self, name: str, data: Any, like: str, *, label: bool = False) -> None:
        """A new image on the grid of ``like``."""
        self.images[name] = self.new[name] = Volume(data.float(), self.images[like].affine, label)

    def refuse_directions(self) -> None:
        """Refuse gradient directions, which a step that turns the images would leave behind."""
        if "b_vectors" in self.entries:
            raise ValueError(
                f"{self.user}: the gradient directions (b_vectors) would keep the scan's axes"
            )

    def real(self, name: str) -> Any:
        """Image ``name`` as one real ``(X, Y, Z)``, the magnitude over its channels."""
        return real_volume(self.user, name, self.image(name).data)

    def grid(self, name: str, *, fewest: int = 8) -> Any:
        image = self.images[name]
        return grid_of(self.user, name, image.affine, image.data.shape[1:], fewest=fewest)

    def mask(self, name: str, of: str) -> Any:
        """Image ``name`` as a boolean ``(X, Y, Z)`` for the image ``of``."""
        self.same_grid(name, of)
        return self.image(name, label=True).data[0] > 0.5

    def same_grid(self, name: str, other: str) -> None:
        """Refuse when the two images do not lie on one grid."""
        a, b = self.image(name, label=True), self.image(other, label=True)
        size = b.data.shape[1:]
        if a.data.shape[1:] != size or not same_grid(size, b.affine, a.affine):
            raise ValueError(
                f"{self.user}: {name!r} is not on the grid of {other!r}; declare "
                "register_to_reference before it"
            )


class VolumeStep(Transform):
    """The base of a step on whole volumes; a subclass writes :meth:`run`."""

    #: The YAML name, which every refusal starts with.
    user: str
    #: Whether the step may put an image on another grid (:meth:`places_after`).
    regrids = False

    @abstractmethod
    def run(self, item: VolumeItem) -> None:
        """Change ``item``."""

    def check(self, item: VolumeItem) -> None:
        """Refuse a sample :meth:`run` cannot serve, before any voxel is computed."""

    def outline(self, item: VolumeItem) -> None:
        """The names, grids and shapes :meth:`run` leaves, without its voxels."""

    def places_after(self, places: Mapping[str, Place]) -> Mapping[str, Place]:
        """Where the named images lie once the step ran, from ``((X, Y, Z), affine)`` before it. A step
        that sets :attr:`regrids` states it, so that slices are counted without loading a voxel."""
        return places

    def outlined(self) -> VolumeStep:
        """This step with :meth:`outline` in place of :meth:`run`, for what only reads shapes."""
        one = copy.copy(self)
        one.run = self.outline
        return one

    @property
    def signature_options(self) -> Sequence[str]:
        """The attributes that the transform signature records."""
        return self.args_names

    def _change(self, item: VolumeItem) -> VolumeItem:
        self.check(item)
        self.run(item)
        return item

    def apply_transform(self, subject: Any) -> Any:
        held = {k: v for k, v in subject.items() if hasattr(v, "affine")}
        images = {
            k: Volume(v.data, host_affine(v.affine), v["type"] == LABEL) for k, v in held.items()
        }
        names = names_of_subject(subject)
        item = self._change(VolumeItem(self.user, images, subject, names=names))
        made: dict[int, Any] = {}
        for name, volume in item.new.items():
            if id(volume) not in made:
                holders = [k for k, v in held.items() if v is held.get(name)]
                if name in held and all(item.new.get(k) is volume for k in holders):
                    held[name].set_data(volume.data)
                    held[name].affine = volume.affine
                    made[id(volume)] = held[name]
                else:
                    kind = LabelMap if volume.label else ScalarImage
                    made[id(volume)] = kind(tensor=volume.data, affine=volume.affine)
            subject.add_image(made[id(volume)], name)
        for key, value in item.put.items():
            subject[key] = value
        return subject

    def apply_device_batch(self, batch: Mapping[str, Any], source: Any) -> dict[str, Any]:
        """The step on every row of a collated batch, on its device; affines stay on the host.
        ``source`` is the host batch the chain began with, which tells the names of each image."""
        held = {k: v for k, v in batch.items() if isinstance(v, Mapping) and "affine" in v}
        rest = {k: v for k, v in batch.items() if k not in held}
        names = names_of_batch(source)
        items = []
        for i in range(len(next(iter(held.values()))["data"])):
            images = {
                k: Volume(v["data"][i], host_affine(v["affine"][i]), v["type"][i] == LABEL)
                for k, v in held.items()
            }
            row = {k: v[i] for k, v in rest.items()}
            items.append(self._change(VolumeItem(self.user, images, row, names=names)))
        out = {**batch}
        stacked: dict[tuple, Any] = {}
        for name in self._in_every_row([item.new for item in items]):
            like = held.get(name) or {**next(iter(held.values()))}
            rows = [item.new[name] for item in items]
            one = tuple(map(id, rows))
            if one not in stacked:
                stacked[one] = torch.stack([r.data for r in rows])
            out[name] = {
                **like,
                "data": stacked[one],
                "affine": torch.stack([torch.as_tensor(r.affine) for r in rows]),
                "type": [LABEL if r.label else INTENSITY for r in rows],
            }
        for key in self._in_every_row([item.put for item in items]):
            out[key] = torch.stack([item.put[key] for item in items])
        return out

    def _in_every_row(self, rows: Sequence[Mapping[str, Any]]) -> list[str]:
        """The names written in the rows of a batch; one written in some rows only is refused."""
        some = {n for row in rows for n in row} - set.intersection(*(set(row) for row in rows))
        if some:
            raise ValueError(f"{self.user}: {sorted(some)} in some rows of the batch only")
        return list(rows[0])


def _form(x: Any) -> tuple:
    return x.shape, x.dtype


def regridding_steps(chain: Any) -> list[VolumeStep]:
    """The steps of ``chain``, in order, that may put an image on another grid."""
    members = chain if isinstance(chain, Compose) else ()
    return [m for m in members if isinstance(m, VolumeStep) and m.regrids]


def outlined_chain(chain: Any) -> Any:
    """``chain`` with its volume steps :meth:`~VolumeStep.outlined`, or None when it holds none."""
    if not isinstance(chain, Compose) or not any(isinstance(m, VolumeStep) for m in chain):
        return None
    out = copy.copy(chain)
    out.transforms = [m.outlined() if isinstance(m, VolumeStep) else m for m in chain]
    return out
