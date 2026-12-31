"""``label_measures`` of an output channel: volume, surface and extents of every label ``infer`` wrote."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.core.native_extension import extension_submodule
from spectramr.data.analysis.files import write_json

__all__ = ["measured_channels", "write_label_measures"]

_USER = "data.modes.infer.output label_measures"
_NOTE = "Research calculations from a network's labels, not clinical measurements."


def measured_channels(output: Any) -> list[int]:
    """The channels of ``data.modes.infer.output`` that declare ``label_measures``."""
    if not output.multi_channel.enabled:
        return []
    return [i for i, c in enumerate(output.multi_channel.channels) if c.label_measures]


def write_label_measures(
    config: Any,
    volumes: Mapping[str, np.ndarray],
    paths: Mapping[str, list[Path]],
    affines: Mapping[str, np.ndarray | None],
    device: torch.device,
    extension: str,
) -> list[Path]:
    """One ``<label map>_measures.json`` per written label map, from the array that was saved.

    ``volumes`` holds ``(C, X, Y, Z)`` per file id, ``paths`` its file per channel,
    whose name ends in ``extension``. The rows carry
    ``training.segmentation.class_names`` when the arm declares them.

    Raises:
        ValueError: a volume has no affine, so its voxel size is unknown.
    """
    channels = measured_channels(config.data.modes.infer.output)
    if not channels:
        return []
    measure = extension_submodule(_USER, "measures", ("organ_measures",)).organ_measures
    block = config.training.segmentation if config.training is not None else None
    names = None if block is None else block.class_names
    out = []
    for fid, files in paths.items():
        affine = affines.get(fid)
        if affine is None:
            raise ValueError(f"{_USER}: {fid} has no affine, so its voxel size is unknown")
        for c in channels:
            labels = torch.from_numpy(volumes[fid][c]).to(device).round().long()
            rows = [
                {
                    "label": label,
                    "name": names[label] if names is not None and label < len(names) else None,
                    "voxels": o.voxels,
                    "volume_ml": o.volume_ml,
                    "surface_mm2": o.surface_mm2,
                    "centroid_ras_mm": o.centroid_mm,
                    "extents_ras_mm": o.extents_mm,
                    "principal_mm": o.principal_mm,
                }
                for label, o in measure(labels, affine).items()
            ]
            stem = files[c].name.removesuffix(extension)
            path = files[c].with_name(f"{stem}_measures.json")
            write_json(path, {"file": files[c].name, "note": _NOTE, "labels": rows})
            out.append(path)
    return out
