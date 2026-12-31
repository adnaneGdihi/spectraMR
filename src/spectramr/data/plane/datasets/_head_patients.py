"""Patients of ``brain/head``: the head of a person's T1-weighted volume as the object the twin scans. The
outlines are measured; the split into tissues, their values and every acquisition are SIMULATED."""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_draw_patient import drawn_fields
from spectramr.config.schemas.data.scanner_twin_head import HEAD_CLASS, HEAD_TISSUES
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.core.seeding import generator_from_seed
from spectramr.data.affine_ops import canonical_tensor
from spectramr.data.encodings import read_nifti
from spectramr.data.nifti_export import zooms_from_affine
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.infrastructure.physics.bounded_cache import BoundedLRUCache

__all__ = ["HEAD_CLASSES", "HeadPatients", "head_facts", "require_head"]

#: Class name to (anatomy, pathology, stage), as the other patient classes are spelled.
HEAD_CLASSES = {HEAD_CLASS: ("brain", "head", None)}
_OVERSAMPLE = 2
#: Loader threads share a scanner; of a module, because a scanner is pickled.
_KEEPING = threading.Lock()


def _library() -> Any:
    return part("head", "measured_head", ("SHARE_NAMES", "head_from_t1w", "object_from_shares"))


def _object(config: Any, shares: torch.Tensor, field_t: float) -> Any:
    """Layers of one tissue each, whose signals add up in a voxel."""
    fov = float(config.fov_mm["brain"])
    maps = _library().object_from_shares(
        shares, field_t=field_t, fov_mm=(fov, fov), slice_mm=config.head.slice_mm, oversample=_OVERSAMPLE,
        tissue_values={name: value.given() for name, value in config.head.values.items()},
    )  # fmt: skip
    # The player stacks layers without an anatomy through the slice; tissues all fill it.
    layers = (replace(one, record={**one.record, "anatomy": "brain"}) for one in maps.layers)
    return replace(maps, layers=tuple(layers))


class HeadPatients:
    """The subjects of ``config.head``. The volumes last asked for are kept in memory."""

    _SIZE = 8

    def __init__(self, config: Any) -> None:
        self.config, self.row = config, config.head
        self._kept: BoundedLRUCache = BoundedLRUCache(self._SIZE)

    def _head(self, subject: str, device: Any) -> Any:
        key = (subject, str(device))
        with _KEEPING:
            made = self._kept.get(key)
        if made is None:
            made = self._read(subject, device)
            with _KEEPING:
                self._kept[key] = made
        return made

    def __getstate__(self) -> dict[str, Any]:
        # A volume is about 0.1 GB: each loader process reads its own.
        return {**self.__dict__, "_kept": BoundedLRUCache(self._SIZE)}

    def _read(self, subject: str, device: Any) -> Any:
        path = self.row.pattern.format(subject=subject)
        volume, affine = read_nifti(path)
        if len(volume) != 1:
            raise ValueError(f"scanner_twin.head: {path} holds {len(volume)} volumes, not one")
        # To the right, front and top; the library reads to the top, the back and the left.
        volume, affine = canonical_tensor(volume[0].to(device, torch.float32), affine)
        image = volume.permute(2, 1, 0).flip(1, 2).contiguous()
        try:
            return _library().head_from_t1w(
                image, tuple(zooms_from_affine(affine)[::-1]), grey=self.row.grey, fluid=self.row.fluid
            )  # fmt: skip
        except ValueError as exc:
            raise ValueError(f"scanner_twin.head: {path}: {exc}") from exc

    def render(self, seed: int, subject: str, field_t: float, device: Any) -> Any:
        """The maps of the slice that the patient ``seed`` draws."""
        low, high = self.row.below_top_mm
        depth = low + (high - low) * float(torch.rand((), generator=generator_from_seed(seed)))
        cells, fov = self.config.matrix * _OVERSAMPLE, float(self.config.fov_mm["brain"])
        shares = self._head(subject, device).shares(
            depth, slice_mm=self.row.slice_mm, fov_mm=(fov, fov), shape=(cells, cells)
        )
        maps = _object(self.config, shares, field_t)
        own = {"patient_seed": seed, "subject": subject, "below_top_mm": depth}
        return replace(maps, record={**maps.record, **own})


def require_head(config: Any) -> None:
    """Ask the library for the values of every tissue at every field of the run, before a file is read."""
    if config.head is None:
        return
    if (names := tuple(_library().SHARE_NAMES)) != HEAD_TISSUES:
        raise ValueError(f"scanner_twin.head: the library splits a head into {names}")
    for field_t in drawn_fields(config):
        try:
            _object(config, torch.zeros(len(HEAD_TISSUES), 2, 2), field_t)
        except ValueError as exc:
            raise ValueError(f"scanner_twin.head: {exc}") from exc


def head_facts(config: Any) -> dict[str, Any]:
    """What provenance says of the block; empty without it."""
    if config.head is None:
        return {}
    given = (
        "scanner_twin.head.values; the others: tissue table of spectramr_io, one value per tissue"
    )
    split = "shares of five tissues from the brightness of a T1-weighted volume"
    return {"head": {**stated(config.head), "tissue_values": given, "object": split}}
