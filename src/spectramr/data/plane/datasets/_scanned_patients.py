"""Patients of ``brain/scan`` and ``knee/scan``: a real magnitude scan as the object the twin scans
again. The image is measured; what else the maps hold, and every acquisition of them, is SIMULATED."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import torch
import torch.nn.functional as F

from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.core.native_extension import extension_submodule
from spectramr.core.seeding import SeedPlan, generator_from_seed
from spectramr.data.plane.datasets._head_patients import HEAD_CLASSES
from spectramr.data.plane.datasets._labelled_patients import LABELLED_CLASSES
from spectramr.data.plane.datasets._measured_images import resample
from spectramr.data.plane.datasets._measured_patients import MEASURED_CLASSES
from spectramr.data.plane.datasets._scanned_labels import LABEL_SOURCES
from spectramr.data.plane.datasets._scanned_sources import people_of, read_slice
from spectramr.data.plane.datasets._scanner_twin_implants import with_implants

__all__ = [
    "OBJECT_MODES",
    "SCAN_CLASSES",
    "VOLUNTEER_CLASSES",
    "ScannedPatients",
    "volunteer_maps",
    "volunteer_slab",
]

#: Class name to (anatomy, pathology, stage), as the other patient classes are spelled.
SCAN_CLASSES = {"brain/scan": ("brain", "scan", None), "knee/scan": ("knee", "scan", None)}
#: The classes whose patient is a real person.
VOLUNTEER_CLASSES = {**MEASURED_CLASSES, **SCAN_CLASSES, **LABELLED_CLASSES, **HEAD_CLASSES}
_OVERSAMPLE = 2
_MAPS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")
#: Object mode name to ``method(patients, drawn, anatomy, preset_field)``.
OBJECT_MODES: dict[str, Callable] = {}


def _object_mode(name: str) -> Callable[[Callable], Callable]:
    def add(method: Callable) -> Callable:
        OBJECT_MODES[name] = method
        return method

    return add


def _library(name: str, member: str) -> Any:
    user = "data.scanner_twin.scan needs a spectramr_io with measured objects"
    return extension_submodule(user, name, (member,))


def volunteer_maps(
    scanner: Any,
    patient_class: str,
    seed: int,
    volunteer: str,
    field_t: float,
    *,
    disease: bool,
) -> Any:
    """The maps of a person read from files, for :meth:`TwinScanner.render`."""
    if patient_class in LABELLED_CLASSES:
        return scanner.labelled.render(seed, volunteer, field_t, scanner.device)
    if patient_class in HEAD_CLASSES:
        return scanner.heads.render(seed, volunteer, field_t, scanner.device)
    if patient_class in SCAN_CLASSES:
        return scanner.scans.render(patient_class, seed, volunteer, scanner.device, field_t)
    stage = scanner.classes[patient_class][2]
    maps = scanner.measured.render(stage, seed, volunteer, scanner.device, disease=disease)
    return replace(maps, record={**maps.record, "patient_seed": seed})  # for its tensors


def volunteer_slab(
    scanner: Any, patient_class: str, seed: int, volunteer: str | None, count: int, slice_mm: float,
    field_t: float,
) -> list[Any] | None:  # fmt: skip
    """The maps of ``count`` neighbouring slices of a person read from files; None for a simulated one."""
    if patient_class in LABELLED_CLASSES:
        layers = scanner.labelled.slices(cast(str, volunteer), seed, field_t, scanner.device)
        return with_implants(scanner.config, patient_class, layers)
    if patient_class not in MEASURED_CLASSES:
        return None
    return scanner.measured.partitions(
        scanner.classes[patient_class][2], seed, cast(str, volunteer), count, slice_mm, scanner.device
    )


class ScannedPatients:
    """The people, label maps and objects of ``config.scan``."""

    def __init__(self, config: Any) -> None:
        self.config, self.scan = config, config.scan
        self.build = OBJECT_MODES[self.scan.object]
        self.signal = _library("contrast_signal", "Contrast")
        self.labeller: Any = None
        if self.scan.labels is not None:
            self.labeller = LABEL_SOURCES[self.scan.labels.source](self.scan.labels)
        self._people: dict[str, dict[str, list]] = {}
        self._files: dict[tuple[str, str], dict[str, str]] = {}
        self._labels: dict[tuple[str, str], torch.Tensor] = {}
        #: (undetermined share of the head, share of voxels checked by a spare contrast) per object.
        self._shares: list[tuple[torch.Tensor, torch.Tensor]] = []

    def volunteer(self, patient_class: str, split: str, plan: SeedPlan, index: int) -> str:
        """The subject behind patient ``index`` of ``split``; a subject is in one set."""
        anatomy = SCAN_CLASSES[patient_class][0]
        if anatomy not in self._people:
            seed = plan.split_seed("scanner_twin.scan", anatomy)
            self._people[anatomy] = people_of(self.config, anatomy, seed)
            for people in self._people[anatomy].values():
                self._files.update({(anatomy, who): files for who, files in people})
        people = self._people[anatomy][split]
        return people[index % len(people)][0]

    def render(
        self,
        patient_class: str,
        seed: int,
        volunteer: str,
        device: torch.device | str,
        field_t: float,
    ) -> Any:
        """The tissue maps of one slice of ``volunteer`` on the twin's object grid."""
        anatomy = SCAN_CLASSES[patient_class][0]
        gen = generator_from_seed(seed)
        first, last = self.scan.slices
        index = first + int(torch.randint(last - first + 1, (1,), generator=gen))
        maps, undetermined, checked = self.build(
            self, (anatomy, volunteer, index, gen), device, field_t
        )
        self._shares.append((undetermined, checked))
        record = {**maps.record, "patient_seed": seed, "subject": volunteer, "slice": index}
        return replace(maps, record=record)

    def record(self) -> dict[str, Any]:
        """What provenance says of the objects rendered so far."""
        out = {
            **stated(self.scan),
            "people": {
                anatomy: {name: [who for who, _ in rows] for name, rows in sides.items()}
                for anatomy, sides in self._people.items()
            },
            "objects_rendered": len(self._shares),
            "contrast_b_validated_on_real_data": False,
        }
        if self._shares:
            undetermined, checked = torch.stack(
                [torch.stack(pair) for pair in self._shares]
            ).mean(0).tolist()  # fmt: skip
            out |= {"undetermined_share_of_head": undetermined, "checked_share_of_head": checked}
        if self.labeller is not None and hasattr(self.labeller, "weights"):
            out["weights"] = self.labeller.weights.stamp()
        return out

    def _image(
        self, anatomy: str, who: str, contrast: str, index: int
    ) -> tuple[torch.Tensor, tuple[float, float], torch.Size]:
        """The slice on the ``matrix`` grid of the twin, its voxel and its shape in the file."""
        image, voxel = read_slice(self._files[anatomy, who][contrast], index)
        return self._on_grid(image, anatomy, voxel), voxel, image.shape

    def _on_grid(
        self, image: torch.Tensor, anatomy: str, voxel: tuple[float, float]
    ) -> torch.Tensor:
        n, fov = self.config.matrix, self.config.fov_mm[anatomy]
        fine = resample(image, voxel, n * _OVERSAMPLE, fov, "bilinear")
        return F.avg_pool2d(fine[None, None], _OVERSAMPLE)[0, 0]

    def _geometry(self, anatomy: str) -> dict[str, Any]:
        fov = self.config.fov_mm[anatomy]
        return {"fov_mm": (fov, fov), "slice_mm": self.scan.slice_mm}

    def _contrast(self, anatomy: str, name: str) -> Any:
        declared = self.scan.sources[anatomy].contrasts[name]
        return self.signal.Contrast(**declared.model_dump(exclude_none=True))

    @_object_mode("frozen")
    def _frozen(self, drawn: tuple, device: Any, field_t: float) -> tuple:
        anatomy, who, index, _ = drawn
        (name,) = self.scan.sources[anatomy].contrasts
        image = self._image(anatomy, who, name, index)[0].to(device)
        made = _library("measured_object", "object_from_image").object_from_image(
            image, contrast=self._contrast(anatomy, name), field_t=self.scan.field_t,
            oversample=_OVERSAMPLE, **self._geometry(anatomy),
        )  # fmt: skip
        return made.maps, image.new_zeros(()), image.new_zeros(())

    def _segmented(self, anatomy: str, who: str, index: int) -> torch.Tensor:
        """The label map of slice ``index``, from the labelled volume of the subject."""
        first, last = self.scan.slices
        if (anatomy, who) not in self._labels:
            path = self._files[anatomy, who][self.scan.labels.contrast]
            images = torch.stack([read_slice(path, k)[0] for k in range(first, last + 1)])
            self._labels[anatomy, who] = self.labeller.labels(path, who, first, images)
        return self._labels[anatomy, who][index - first]

    @_object_mode("labels")
    def _labelled(self, drawn: tuple, device: Any, field_t: float) -> tuple:
        anatomy, who, index, gen = drawn
        names = self.labeller.names
        contrasts = sorted(self.scan.sources[anatomy].contrasts)
        name = contrasts[int(torch.randint(len(contrasts), (1,), generator=gen))]
        image, voxel, read_shape = self._image(anatomy, who, name, index)
        labels = self._segmented(anatomy, who, index)
        if labels.shape != read_shape:
            raise ValueError(
                f"scanner_twin.scan: the images of {name} and of the labelled contrast of {who} "
                "differ in shape, so they are not registered"
            )
        shares = [self._on_grid((labels == k).float(), anatomy, voxel) for k in range(len(names))]
        hard = torch.stack(shares).argmax(0).to(torch.uint8)
        if "background" in names:  # outside the source's field of view no share is set
            hard[torch.stack(shares).sum(0) < 0.5] = names.index("background")
        values = self.scan.tissue_values
        made = _library("measured_labels", "object_from_labels").object_from_labels(
            image.to(device), hard.to(device), label_names=names,
            contrast=self._contrast(anatomy, name), field_t=self.scan.field_t,
            target_field_t=field_t, oversample=_OVERSAMPLE, unresolved="tissue_pd",
            tissue_values=None if values is None else {
                k: v.model_dump() for k, v in values.items()
            },
            **self._geometry(anatomy),
        )  # fmt: skip
        head = (made.maps.pd > 0)[::_OVERSAMPLE, ::_OVERSAMPLE]
        share = (made.ill_conditioned & head).sum() / head.sum().clamp_min(1)
        return made.maps, share.float(), share.new_zeros(()).float()

    @_object_mode("fit")
    def _fitted(self, drawn: tuple, device: Any, field_t: float) -> tuple:
        anatomy, who, index, _ = drawn
        names = sorted(self.scan.sources[anatomy].contrasts)
        images = [self._image(anatomy, who, k, index)[0].to(device) for k in names]
        noise = [
            self.scan.fit_noise_fraction * float(torch.quantile(image, 0.99)) for image in images
        ]
        given = self.scan.fit_limits
        limits = {} if given is None else given.model_dump(exclude_none=True)
        fitted = _library("measured_fit", "fit_contrasts").fit_contrasts(
            images, [self._contrast(anatomy, k) for k in names], field_t=self.scan.field_t,
            noise_std=noise, **self._geometry(anatomy), **limits,
        )  # fmt: skip
        fine = {
            k: getattr(fitted.maps, k)
            .repeat_interleave(_OVERSAMPLE, -2)
            .repeat_interleave(_OVERSAMPLE, -1)
            for k in _MAPS
        }
        head = fitted.maps.labels > 0
        inside = head.sum().clamp_min(1)
        undetermined = (fitted.undetermined & head).sum() / inside
        if float(undetermined) > self.scan.fit_max_undetermined:
            raise ValueError(
                f"scanner_twin.scan: the fit leaves {float(undetermined):.3f} of the head of {who} "
                f"(slice {index}) undetermined, above fit_max_undetermined "
                f"{self.scan.fit_max_undetermined}"
            )
        checked = (fitted.checked & head).sum() / inside
        maps = replace(fitted.maps, oversample=_OVERSAMPLE, **fine)
        return maps, undetermined.float(), checked.float()
