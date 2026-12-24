"""``NonCartesianSamplesDataset``: one slice sampled off the grid, with its geometry and reference.

Rust reads the samples, the reference and the coil maps (family ``preprocessed``). The trajectory and
the density weights are read and checked once, at construction, so a wrong unit stops the run before
the first batch; they are kept, being two orders of magnitude smaller than the samples and maps.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.encodings import read_nifti
from spectramr.data.index.noncartesian_index import read_geometry
from spectramr.data.plane.datasets._source import dataset_index
from spectramr.data.plane.datasets.flow_synthetic import _Fields
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane_spec.noncartesian_options import ROUTE
from spectramr.data.precision import active_precision, precision_options
from spectramr.data.splits.split_guard import file_records
from spectramr.data.staging.plane_sources import PLANE_SOURCES

__all__ = ["NonCartesianSamplesDataset"]


class NonCartesianSamplesDataset(torch.utils.data.Dataset):
    """Plain dicts of ``input`` ``(C, M)``, ``trajectory`` ``(2, M)`` in radians per voxel, ``dcf``
    ``(M,)``, ``coil_maps`` ``(C, H, W)`` and the reference ``target`` ``(1, H, W)``."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = list(records)
        self._geometry = [read_geometry(record) for record in self.records]
        entries = [
            (
                r["primary_path"],
                None,
                r["file_id"],
                [("target", r["target_path"]), ("sensitivity", r["sensitivity_path"])],
                [],
            )
            for r in self.records
        ]
        options = [("kspace_roles", []), *precision_options(active_precision())]
        self._core = dataset_index(PLANE_SOURCES[ROUTE], entries, options)

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def split_records(self) -> list[dict[str, Any]]:
        """The records this split serves, for the split guard."""
        return file_records(self.records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not -len(self) <= index < len(self):
            raise IndexError(f"index {index} of {len(self)} slices")
        index %= len(self)
        record, (trajectory, density) = self.records[index], self._geometry[index]
        item = self._core.get(index, ScalarImage, _Fields, read_nifti)
        samples = item["input"].data[0, ..., 0]
        maps = item["sensitivity_complex"].data[..., 0]
        target = item["target"].data[..., 0]
        _check(record, samples, trajectory, maps, target)
        return {
            "input": samples,
            "target": target,
            "coil_maps": maps,
            "trajectory": trajectory,
            "dcf": density,
            "file_id": record["file_id"],
            "subject_id": record["subject_id"],
        }


def _check(
    record: dict[str, Any],
    samples: torch.Tensor,
    trajectory: torch.Tensor,
    maps: torch.Tensor,
    target: torch.Tensor,
) -> None:
    """Raise when the files of one slice do not belong together."""
    path = record["primary_path"]
    if not (samples.is_complex() and maps.is_complex()):
        raise ValueError(
            f"{path}: samples and coil maps are complex, got {samples.dtype} and {maps.dtype}."
        )
    if samples.shape[-1] != trajectory.shape[-1]:
        raise ValueError(
            f"{path}: {samples.shape[-1]} samples per coil on a trajectory of {trajectory.shape[-1]}."
        )
    if samples.shape[0] != maps.shape[0]:
        raise ValueError(f"{path}: {samples.shape[0]} coils and {maps.shape[0]} coil maps.")
    if target.shape != (1, *maps.shape[1:]):
        raise ValueError(
            f"{path}: coil maps of {tuple(maps.shape[1:])} and a reference of {tuple(target.shape)}."
        )
