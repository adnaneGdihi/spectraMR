"""Fixture and collate hooks for the M4Raw epoch-hash parity test (forkserver workers)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from spectramr.data.collation.strategies import ImageCollateStrategy
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from tests.fixtures import m4raw_slice_volumes as vols


def build_dataset(root: Path) -> M4RawRepetitionDataset:
    """Two patients, slice records, coil maps, alternate input: the profiled loader, without its mask."""
    files = []
    for g, patient in enumerate(("2022061001", "2022061002")):
        files += vols.write_group(root / "data", patient, seed=g + 1)
    vols.write_maps(root / "maps", files)
    return M4RawRepetitionDataset(
        files,
        single_contrast=True,
        coil_processing_mode="none",
        coil_maps_root=root / "maps",
        coil_maps_missing="raise",
        slice_level_records=True,
        target_mode="phase_aligned_mean",
        nex_target_exclude_input=True,
        emit_alternate_input=True,
    )


def current_collate(batch):
    return ImageCollateStrategy().collate(batch)


def previous_collate(batch):
    from tests.unit.data.collation._collate_oracle import OracleImageCollate

    return OracleImageCollate().collate(batch)


def batch_digest(batch: dict) -> str:
    """SHA-256 over every key, tensor shape, dtype and byte, and every non-tensor value."""
    h = hashlib.sha256()
    for key, value in batch.items():
        h.update(key.encode())
        if isinstance(value, torch.Tensor):
            h.update(f"{tuple(value.shape)}{value.dtype}".encode())
            h.update(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        else:
            h.update(repr(value).encode())
    return h.hexdigest()
