"""The tissue labels of a scanned object: a label file, brain clustering, or a segmentation model."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import ndimage

from spectramr.core.frozen_weights_port import frozen_loader
from spectramr.data.encodings import read_nifti
from spectramr.models.registry import get_model_class

__all__ = ["LABEL_SOURCES", "register_label_source"]

#: Source name to class; ``labels(path, subject, first, images)`` gives names and uint8 maps.
LABEL_SOURCES: dict[str, type] = {}
_TISSUES = ("background", "white_matter", "cortical_grey", "csf", "fat", "muscle")


def register_label_source(name: str) -> Callable[[type], type]:
    def add(cls: type) -> type:
        LABEL_SOURCES[name] = cls
        return cls

    return add


@register_label_source("files")
class _LabelFiles:
    """A NIfTI ``(row, column, slice)`` of whole numbers per subject or file."""

    def __init__(self, choice: Any) -> None:
        self.choice, self.names = choice, tuple(choice.names)

    def labels(self, path: str, subject: str, first: int, images: torch.Tensor) -> torch.Tensor:
        file = self.choice.pattern.format(subject_id=subject, file_id=Path(path).stem)
        volume = read_nifti(file)[0][0]
        if volume.shape[:2] != images.shape[1:] or volume.shape[-1] < first + len(images):
            raise ValueError(
                f"scanner_twin.scan.labels: {file} is {tuple(volume.shape)}, the images are "
                f"{tuple(images.shape[1:])} from slice {first}"
            )
        out = volume[..., first : first + len(images)].movedim(-1, 0)
        if bool((out != out.round()).any()) or not 0 <= float(out.min()) <= float(out.max()) < len(
            self.names
        ):
            raise ValueError(f"scanner_twin.scan.labels: {file} holds values without a name")
        return out.to(torch.uint8)


@register_label_source("clustering")
class _Clustering:
    """Head by Otsu's level, brain by its largest soft region, CSF, grey and white matter by fuzzy
    c-means with a cubic bias field; bright tissue outside the brain is fat, the rest muscle."""

    names = _TISSUES

    def __init__(self, choice: Any) -> None:
        self.order = tuple(choice.order)

    def labels(self, path: str, subject: str, first: int, images: torch.Tensor) -> torch.Tensor:
        image = images.double().numpy()
        head = _head(image)
        brain = _brain(image, head)
        shares = _fuzzy(image, brain, self.order)
        out = np.zeros((len(_TISSUES), *image.shape))
        for name, share in shares.items():
            out[_TISSUES.index(name)] = share
        bright = image > np.median(image[brain])
        out[_TISSUES.index("fat")] = head & ~brain & bright
        out[_TISSUES.index("muscle")] = head & ~brain & ~bright
        out[0] = ~head
        return torch.from_numpy(out.argmax(0).astype(np.uint8))


def _largest(mask: np.ndarray) -> np.ndarray:
    parts, count = ndimage.label(mask)
    if not count:
        raise ValueError("scanner_twin.scan.labels: no head or brain was found in these slices")
    return parts == 1 + np.argmax(np.bincount(parts.ravel())[1:])


def _each(mask: np.ndarray, op: Callable, **options: Any) -> np.ndarray:
    return np.stack([op(m, **options) for m in mask])


def _head(image: np.ndarray) -> np.ndarray:
    counts, edges = np.histogram(image, bins=256, range=(0, np.quantile(image, 0.99)))
    mid = 0.5 * (edges[:-1] + edges[1:])
    below, mass = np.cumsum(counts), np.cumsum(counts * mid)
    between = (mass[-1] * below - mass * below[-1]) ** 2 / np.maximum(
        below * (below[-1] - below), 1
    )
    mask = _largest(ndimage.gaussian_filter(image, (0, 1, 1)) > 0.6 * mid[between.argmax()])
    return _each(_each(mask, ndimage.binary_closing, iterations=4), ndimage.binary_fill_holes)


def _brain(image: np.ndarray, head: np.ndarray) -> np.ndarray:
    inner = _each(head, ndimage.binary_erosion, iterations=11)
    if not inner.any():
        raise ValueError("scanner_twin.scan.labels: the head is too small to hold a brain")
    middle = np.quantile(image[inner], 0.5)
    core = inner & (image > 0.45 * middle) & (image < 1.7 * middle)
    core = _largest(_each(core, ndimage.binary_opening, iterations=3))
    grown = _each(core, ndimage.binary_dilation, iterations=4)
    grown = _each(grown, ndimage.binary_closing, iterations=4)
    return _each(grown, ndimage.binary_fill_holes) & inner


def _fuzzy(image: np.ndarray, brain: np.ndarray, order: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Memberships of the three tissues; ``order`` lists them from dim to bright."""
    axes = np.meshgrid(*(np.linspace(-1, 1, n) for n in image.shape), indexing="ij")
    z, y, x = (a[brain] for a in axes)
    basis = np.stack(
        [
            z**a * y**b * x**c
            for a in range(3)
            for b in range(4)
            for c in range(4)
            if a + b + c <= 3
        ],
        axis=1,
    )
    values = image[brain]
    bias = np.ones_like(values)
    centres = np.quantile(values, (0.08, 0.45, 0.85))
    for _ in range(30):
        corrected = values / bias
        u = (np.abs(corrected[None] - centres[:, None]) + 1e-9) ** -2.0
        u /= u.sum(0)
        weight = u**2
        centres = (weight @ corrected) / weight.sum(1)
        model = (weight * centres[:, None]).sum(0) / weight.sum(0)
        good = values > 0
        log_ratio = np.log(values[good] / model[good]).clip(-1, 1)
        bias = np.exp(basis @ np.linalg.lstsq(basis[good], log_ratio, rcond=None)[0])
        bias /= bias.mean()
    out = {}
    for place, name in enumerate(order):
        share = np.zeros(image.shape)
        share[brain] = u[np.argsort(centres)[place]]
        out[name] = share
    return out


@register_label_source("model")
class _Model:
    """A registered segmentation model with a frozen checkpoint; a slice over its 99th percentile
    goes in, one channel per name comes out."""

    def __init__(self, choice: Any) -> None:
        self.names = tuple(choice.names)
        self.model = get_model_class(choice.model_type)()
        self.weights = frozen_loader()(
            self.model, Path(choice.checkpoint), "generator", torch.device("cpu"),
            training_people=choice.training_people, sha256=choice.sha256,
        )  # fmt: skip
        self.trained_on = set(choice.training_people)

    def labels(self, path: str, subject: str, first: int, images: torch.Tensor) -> torch.Tensor:
        if subject in self.trained_on:
            raise ValueError(
                f"scanner_twin.scan.labels: the segmentation model was trained on {subject}"
            )
        scale = images.flatten(1).quantile(0.99, dim=1).clamp_min(1e-12)
        with torch.no_grad():
            out = self.model((images / scale[:, None, None])[:, None])
        if out.shape[1] != len(self.names) or out.shape[-2:] != images.shape[-2:]:
            raise ValueError(
                f"scanner_twin.scan.labels: the model returns {tuple(out.shape)} for images "
                f"{tuple(images.shape)}, names list {len(self.names)} channels"
            )
        return out.argmax(1).to(torch.uint8)
