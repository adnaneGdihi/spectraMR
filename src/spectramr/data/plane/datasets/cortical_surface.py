"""``CorticalSurfaceDataset`` on the plane: the owner's constructor as a configuration of the ``volume`` kind's
``fmri`` member (``spectramr_io/.../datasets/fmri_volume.rs``), not a family of its own.

The shell lists the volumes as the owner's inner ``FMRIVolumeDataset`` does and finds each one's
flattening grid companion in the owner's order (``<base><grid_suffix>``, then ``.gii``,
``.dscalar.nii``, ``.curv``) once at construction. A ``.npy``, GIFTI or CIFTI companion is a
``grid`` link that Rust reads by suffix as float32 in the file's own shape and serves after the
stamps as ``_cortex_flatten_grid_override``. A FreeSurfer companion raises ``NotImplementedError``
by name at construction: it holds one scalar per vertex, not grid coordinates. No production route
builds this class, so it has no ``build_plane_spec`` derivation. Equivalence: bitwise, as row 12.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from spectramr.data.encodings import read_nifti
from spectramr.data.index.cortical_companions import SURFACE_SUFFIXES
from spectramr.data.plane.datasets._source import dataset_index, refuse
from spectramr.data.plane.datasets.flow_synthetic import _Fields
from spectramr.data.plane.datasets.fmri_volume import SOURCE, FMRIVolumeDataset, volume_entries
from spectramr.data.plane.image import ScalarImage
from spectramr.data.precision import active_precision, precision_options


def _base(path: Path) -> Path:
    """The owner's companion stem: the volume path without ``.nii.gz`` or its last suffix."""
    if path.name.endswith(".nii.gz"):
        return path.with_suffix("").with_suffix("")
    return path.with_suffix("")


class CorticalSurfaceDataset(torch.utils.data.Dataset):
    """BOLD volumes paired with a precomputed conformal flattening grid."""

    SURFACE_SUFFIXES = SURFACE_SUFFIXES

    def __init__(self, root: str | Path, *, grid_suffix: str = "_cortex_flatten.npy") -> None:
        super().__init__()
        self.volume_ds = FMRIVolumeDataset(root)
        self.grid_suffix = grid_suffix
        entries = volume_entries(
            self.volume_ds.files, self.volume_ds.tr_seconds, self.volume_ds.phase_encode_axis
        )
        for path, _, _, links, _ in entries:
            grid = self._companion(_base(Path(path)))
            if grid is not None:
                links.append(("grid", str(grid)))
        self._core = dataset_index(SOURCE, entries, precision_options(active_precision()))

    def _companion(self, base: Path) -> Path | None:
        """The first companion present; a FreeSurfer one is refused by name."""
        npy_path = Path(str(base) + self.grid_suffix)
        if npy_path.exists():
            return npy_path
        for suffix in self.SURFACE_SUFFIXES:
            candidate = Path(str(base) + suffix)
            if candidate.exists():
                if candidate.suffix == ".curv":
                    refuse(SOURCE, [("grid_format", ".curv")])
                return candidate
        return None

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
