"""Loaders of session files: for inference, and beside simulated sessions in training."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from spectramr.data.builders.real_sessions import held_loader, loader_beside
from spectramr.data.plane.datasets.session_files import SessionFileDataset, find_session_files
from spectramr.data.plane.loader import SubjectsLoader
from spectramr.data.session_slots import session_slots

__all__ = ["session_file_loader", "session_inference_loader"]


def session_inference_loader(
    data: Any, paths: Sequence[str | Path], *, allow_missing: bool
) -> SubjectsLoader:
    """Every slice of ``paths`` in order, one an item. ``data``: the arm's data block."""
    dataset = SessionFileDataset(paths, session_slots(data), allow_missing=allow_missing)
    return held_loader(data, dataset, 1)


def session_file_loader(data: Any, simulated: Any) -> tuple[SubjectsLoader, dict[str, Any]]:
    """``(loader, stamp)``: shuffled whole batches of the files of ``data.mixed.session_files``,
    collated as ``simulated``'s."""
    config = data.mixed.session_files
    dataset = SessionFileDataset(
        find_session_files(config.folder),
        session_slots(data),
        # Only an arm with contrast_sets has a network and losses checked for absent contrasts.
        allow_missing=data.scanner_twin.contrast_sets is not None,
    )
    dataset.refuse_unlike()
    axes = dataset.line_axes()
    if (other := axes - {data.scanner_twin.phase_encode_axis}) and (
        not data.mixed.allow_different_line_axes
    ):
        raise ValueError(
            f"lines of files of {config.folder} step along axis {sorted(other)}, the simulated ones "
            f"along {data.scanner_twin.phase_encode_axis}: set data.scanner_twin.phase_encode_axis, "
            "or allow it with data.mixed.allow_different_line_axes: true"
        )
    if len(dataset) < data.loader.batch_size:
        raise ValueError(
            f"data.mixed.session_files.folder holds {len(dataset)} slice(s), fewer than one batch "
            f"of {data.loader.batch_size}"
        )
    loader = loader_beside(simulated, dataset, data.loader.batch_size, config.num_workers)
    return loader, {"folder": config.folder, "line_axes": sorted(axes), **dataset.provenance()}
