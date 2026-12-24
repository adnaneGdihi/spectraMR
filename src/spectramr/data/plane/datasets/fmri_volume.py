"""``FMRIVolumeDataset`` on the plane: the owner's constructor over a Rust index and item core
(``spectramr_io/.../datasets/fmri_volume.rs``, kind ``volume``, ``layout="fmri"``).

The shell lists the volumes with the owner's ``_list_volumes``, less the CIFTI surface companions
its ``*.nii`` pattern also matches. Rust reads each one as row 11's
``_read_volume`` does (a NIfTI file ``.to(float32)``, an ``.npy`` file as stored), fits it to
``target_shape`` as ``_center_fit`` does, holds it ``as_float`` and serves the owner's plain dict:
``image`` (``(T, H, W, D)`` for a 4-D volume, any other rank as read), then ``source_path``,
``tr`` and ``phase_encode_axis``, GIL released. ``target_shape`` on a volume that is not 4-D
raises ``NotImplementedError`` by name (the owner's numpy broadcast raises or broadcasts).
No production route builds this class, so it has no ``build_plane_spec`` derivation.
Equivalence: bitwise; ``image`` is contiguous where the owner's is a permuted view.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from spectramr.data.encodings import read_nifti
from spectramr.data.index.cortical_companions import SURFACE_SUFFIXES
from spectramr.data.index.file_lookup import _list_volumes
from spectramr.data.plane.datasets._source import dataset_index
from spectramr.data.plane.datasets.flow_synthetic import _Fields
from spectramr.data.plane.image import ScalarImage
from spectramr.data.precision import active_precision, precision_options
from spectramr.data.staging.plane_sources import FMRI_VOLUMES

SOURCE = FMRI_VOLUMES


def volume_entries(files: list[Path], tr_seconds: float, phase_encode_axis: int) -> list[tuple]:
    """One ``DatasetIndex`` entry per volume, stamped as the owner's dict."""
    return [
        (
            str(path),
            None,
            path.name,
            [],
            [
                ("source_path", str(path)),
                ("tr", float(tr_seconds)),
                ("phase_encode_axis", int(phase_encode_axis)),
            ],
        )
        for path in files
    ]


class FMRIVolumeDataset(torch.utils.data.Dataset):
    """4-D BOLD volume dataset."""

    def __init__(
        self,
        root: str | Path,
        *,
        target_shape: tuple[int, int, int, int] | None = None,
        tr_seconds: float = 0.72,
        phase_encode_axis: int = -2,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.files = [
            f for f in _list_volumes(self.root) if not f.name.endswith(SURFACE_SUFFIXES)
        ]
        self.target_shape = target_shape
        self.tr_seconds = tr_seconds
        self.phase_encode_axis = phase_encode_axis
        entries = volume_entries(self.files, tr_seconds, phase_encode_axis)
        options = precision_options(active_precision())
        if target_shape is not None:
            options.append(("target_shape", [int(n) for n in target_shape]))
        self._core = dataset_index(SOURCE, entries, options)

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def __len__(self) -> int:
        return len(self._core)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx < 0:
            idx += len(self)
        return self._core.get(idx, ScalarImage, _Fields, read_nifti)
