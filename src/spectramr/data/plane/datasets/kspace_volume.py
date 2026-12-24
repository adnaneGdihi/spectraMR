"""``load_kspace_volume`` on the plane: the owner's function
with its k-space reads and NEX merge in Rust: the reads in ``datasets/kspace_volume.rs``, the merge
in the source's head stage ``RepetitionAverage`` (``transforms/project/repetition.rs``), both under
``crates/spectramr_io/src/`` of spectramr_io.

Python keeps the owner's order and its configuration: the volume-content checks, every
repetition's header voxel (``content_header_voxel``, before any k-space read), the recon matrix,
and the torch physics (ESPIRiT, SENSE, p99: ``pseudo_gt_from_kspace``). Rust reads each repetition
whole, holds it as complex in the plan's dtype, keeps the shape-consistent subset (the owner's
warning, logged here), and the head merges it into the phase-aligned mean ``(S, C, H, W)``, which
every item read serves. ``KspaceVolumeDataset``
serves that merge per content key. Equivalence: the merged k-space allclose (the phase inner
products are summed in float64); given the same merge the ``KspaceVolume`` is the owner's.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from spectramr.data.encodings import read_nifti
from spectramr.data.index.contrast_grid import ContentKey
from spectramr.data.kspace_volume_stack import KspaceVolume, _to_5d, content_header_voxel
from spectramr.data.plane.datasets._source import dataset_index
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.precision import active_precision, precision_options
from spectramr.data.readers.acquisition_metadata import read_header_tags
from spectramr.data.staging.plane_sources import MERGED_KSPACE
from spectramr.infrastructure.physics import m4raw_pseudo_gt as physics

SOURCE = MERGED_KSPACE


class KspaceVolumeDataset(torch.utils.data.Dataset):
    """One item per content key: ``kspace`` (its NEX-merged ``(S, C, H, W)``) and ``n_reps``."""

    def __init__(self, keys: Sequence[ContentKey]) -> None:
        self.keys = list(keys)
        entries = []
        for key in self.keys:
            paths = [str(p) for p in key.paths]
            first = paths[0] if paths else ""
            entries.append((first, None, key.content_id, [("rep", p) for p in paths], []))
        self._core = dataset_index(SOURCE, entries, precision_options(active_precision()))

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def __len__(self) -> int:
        return len(self._core)

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        return self._core.get(idx, ScalarImage, Subject, read_nifti, _warn)


def _warn(notes: list[str]) -> None:
    for note in notes:
        physics.logger.warning(note)


def load_kspace_volume(key: ContentKey, device: torch.device | None = None) -> KspaceVolume:
    """The owner's ``load_kspace_volume``, its reads and NEX merge served by the plane."""
    if key.slice_index is not None:
        raise ValueError(
            f"{key.content_id}: a volume content takes every slice; got slice_index="
            f"{key.slice_index}"
        )
    paths = key.paths
    if not paths:
        raise ValueError(f"{key.content_id}: no files")
    header = content_header_voxel(key)
    item = KspaceVolumeDataset([key])[0]
    y, n_reps = item["kspace"].data, item["n_reps"]
    physics.logger.info(
        "Synthesizing pseudo-GT from %d repetitions (SNR boost √%d = %.2f)",
        n_reps,
        n_reps,
        n_reps**0.5,
    )
    if y.shape[0] < 2:
        raise ValueError(f"{key.content_id}: a volume needs >= 2 slices; got {y.shape[0]}")
    if device is not None:
        y = y.to(device)
    recon_matrix = read_header_tags(paths[0]).get("recon_matrix")
    coil_images, smaps, mag, p99 = physics.pseudo_gt_from_kspace(y, recon_matrix=recon_matrix)  # type: ignore[arg-type]
    return KspaceVolume(
        key=key,
        coil_images=_to_5d(coil_images),
        smaps=_to_5d(smaps),
        magnitude=_to_5d(mag),
        p99=float(p99),
        header=header,
        n_reps=n_reps,
    )
