"""Utilities for loading MRI slice stacks and shared dataset helpers.

These helpers centralize the repeated logic that was previously duplicated
across the TRELLIS dataset variants so that future datasets can reuse
consistent preprocessing behaviour.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch

from spectramr.data.index.png_paired_index import list_png_files
from spectramr.data.io_native_routes import load_luma_native
from spectramr.data.precision import active_precision


def load_grayscale_png(path: Path) -> torch.Tensor:
    """Load a single-channel PNG image as a normalized float tensor."""

    gray = load_luma_native(Path(path))
    return (active_precision().as_float(gray) / 255.0).unsqueeze(0)


def load_grayscale_stack(slice_paths: Sequence[Path]) -> torch.Tensor:
    """Stack a sequence of PNG slices into a (C, H, W, D) tensor."""

    slices = [load_grayscale_png(path) for path in slice_paths]
    return torch.stack(slices, dim=3)


def group_slices_by_prefix(
    directory: Path,
    *,
    min_depth: int,
    prefix_parts: int = 2,
    delimiter: str = "_",
) -> list[list[Path]]:
    """Group PNG slices belonging to the same volume via filename prefix."""

    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in list_png_files(directory):
        parts = path.stem.split(delimiter)
        key = delimiter.join(parts[:prefix_parts]) if parts else path.stem
        grouped[key].append(path)

    volumes = [sorted(paths) for paths in grouped.values() if len(paths) >= min_depth]
    return sorted(volumes, key=lambda paths: paths[0].name if paths else "")
