"""``GridSampler`` and ``GridAggregator``: sliding-window tiling and its reassembly.

Locations, padding and patches are native (``plane_grid_locations``, :class:`Pad`, :class:`Crop`);
the aggregator pastes (crop mode) or accumulates (average, Hann) whole batches in Rust, patches in
order, so its output is the owner's bit for bit. As in torchio 1.2.1, crop mode places patches
at ``location // downsampling_factor`` and the other modes at the unscaled location. Average and
Hann accumulate float32 or float64 batches (Hann: float32); other dtypes raise.
"""

from __future__ import annotations

import warnings
from collections.abc import Generator

import numpy as np
import torch

from spectramr.data.plane._native import native
from spectramr.data.plane.samplers import PatchSampler
from spectramr.data.plane.spatial import Pad
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.spatial_args import (
    OVERLAP_MODES,
    check_padding_mode,
    hann_window,
    to_triplet,
)


class GridSampler(PatchSampler):
    def __init__(
        self,
        subject: Subject,
        patch_size,
        patch_overlap=(0, 0, 0),
        padding_mode: str | float | None = None,
    ):
        super().__init__(patch_size)
        self.patch_overlap = np.array(to_triplet(patch_overlap, "patch_overlap"))
        if padding_mode is not None:
            check_padding_mode(padding_mode)
        self.padding_mode = padding_mode
        self.subject = self._pad(subject)
        self.locations = self._compute_locations(self.subject)

    def __len__(self) -> int:
        return len(self.locations)

    def __getitem__(self, index: int) -> Subject:
        return self.extract_patch(self.subject, self.locations[index][:3])

    def __call__(
        self, subject: Subject | None = None, num_patches: int | None = None
    ) -> Generator[Subject]:
        return super().__call__(self.subject if subject is None else subject, num_patches)

    def _pad(self, subject: Subject) -> Subject:
        if self.padding_mode is None:
            return subject
        border = [int(v) // 2 for v in self.patch_overlap]
        bounds = tuple(v for b in border for v in (b, b))
        return Pad(bounds, padding_mode=self.padding_mode).apply_transform(
            subject._plane_copy(False)
        )

    def _compute_locations(self, subject: Subject) -> np.ndarray:
        overlap = [int(v) for v in self.patch_overlap]
        image = [int(v) for v in subject.spatial_shape]
        found = native.plane_grid_locations(image, self._size(), overlap)
        return np.array(found, dtype=np.int64).reshape(-1, 6)

    def _generate_patches(self, subject: Subject, num_patches: int | None = None):
        if num_patches is not None:
            raise ValueError("GridSampler does not support limiting the number of patches")
        subject = self._pad(subject)
        for location in self._compute_locations(subject):
            yield self.extract_patch(subject, location[:3])


class GridAggregator:
    def __init__(
        self, sampler: GridSampler, overlap_mode: str = "crop", downsampling_factor: int = 1
    ):
        if overlap_mode not in OVERLAP_MODES:
            raise ValueError(
                f'Overlap mode must be "crop", "average" or "hann" but "{overlap_mode}" was passed'
            )
        self.volume_padded = sampler.padding_mode is not None
        self.patch_overlap = sampler.patch_overlap
        self.patch_size = sampler.patch_size
        self.overlap_mode = overlap_mode
        self._downsampling_factor = downsampling_factor
        self.spatial_shape = tuple(
            int(v) // downsampling_factor for v in sampler.subject.spatial_shape
        )
        self._output_tensor: torch.Tensor | None = None
        self._avgmask_tensor: torch.Tensor | None = None
        self._hann_window: torch.Tensor | None = None

    def _zeros(self, batch: torch.Tensor) -> torch.Tensor:
        return torch.zeros(batch.shape[1], *self.spatial_shape, dtype=batch.dtype)

    def add_batch(self, batch_tensor: torch.Tensor, locations: torch.Tensor) -> None:
        batch = batch_tensor.detach().cpu().contiguous()
        unscaled = locations.cpu()
        locs = unscaled // self._downsampling_factor
        shapes = locs[:, 3:] - locs[:, :3]
        assert bool((shapes == shapes[0]).all())  # one patch size per batch
        target = tuple(shapes[0].tolist())
        if tuple(batch.shape[-3:]) != target:
            raise RuntimeError(
                f"The shape of the input batch, {tuple(batch.shape[-3:])}, does not match"
                f" the shape of the target location, which is {target}"
            )
        if self._output_tensor is None:
            self._output_tensor = self._zeros(batch)
        if self.overlap_mode == "crop":
            overlap = [int(v) for v in self.patch_overlap]
            native.plane_aggregate_paste(
                self._output_tensor.numpy(),
                batch.numpy(),
                locs.tolist(),
                overlap,
                self.volume_padded,
            )
            return
        if self._avgmask_tensor is None:
            self._avgmask_tensor = self._zeros(batch)
        window = None
        if self.overlap_mode == "hann":
            if batch.dtype != torch.float32:
                raise TypeError(f"hann mode accumulates float32 patches, not {batch.dtype}")
            if self._hann_window is None:
                self._hann_window = hann_window(self.patch_size).contiguous()
            window = self._hann_window.numpy()
            self._output_tensor = self._output_tensor.float()
            self._avgmask_tensor = self._avgmask_tensor.float()
        native.plane_aggregate_add(
            self._output_tensor.numpy(),
            self._avgmask_tensor.numpy(),
            batch.numpy(),
            unscaled.tolist(),
            window,
        )

    def get_output_tensor(self) -> torch.Tensor:
        assert self._output_tensor is not None, "add_batch must be called first"
        if self._output_tensor.dtype == torch.int64:
            warnings.warn(
                "ITK does not support int64. Casting to int32...", RuntimeWarning, stacklevel=2
            )
            self._output_tensor = self._output_tensor.type(torch.int32)
        output = self._output_tensor
        if self.overlap_mode in ("average", "hann"):
            output = torch.true_divide(output, self._avgmask_tensor)
        if self.volume_padded:
            b = [int(v) // 2 for v in self.patch_overlap]
            x, y, z = output.shape[1:]
            output = output[:, b[0] : x - b[0], b[1] : y - b[1], b[2] : z - b[2]]
        return output
