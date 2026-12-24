"""``PatchSampler`` and ``UniformSampler``: torchio's signatures, corners drawn from the plane's streams.

A patch is every image of the subject cut by the native gather of :class:`Crop` (no history
entry, as the owner's ``crop_subject``) plus a ``location`` int64 tensor ``(i0, j0, k0, i1, j1,
k1)``. Each corner is one stream draw keyed by the active
:func:`~spectramr.data.plane.draws.draw_scope` and the subject's draw counter, so within one
scope two fresh subjects draw the same corners; the queue opens one scope per subject visit.
As in the owner, ``.data`` reads each image whole before the crop.
"""

from __future__ import annotations

from collections.abc import Generator

import numpy as np
import torch

from spectramr.data.plane import draws
from spectramr.data.plane._native import native
from spectramr.data.plane.constants import LOCATION
from spectramr.data.plane.spatial import Crop
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.spatial_args import to_triplet


class PatchSampler:
    """Base class: validates ``patch_size`` and turns a start index into a located patch."""

    def __init__(self, patch_size):
        size = np.array(to_triplet(patch_size, "patch_size"))
        for n in size:
            if n < 1 or not isinstance(n, (int, np.integer)):
                raise ValueError(f"Patch dimensions must be positive integers, not {size}")
        self.patch_size = size.astype(np.uint16)

    def _size(self) -> list[int]:
        return [int(v) for v in self.patch_size]

    def extract_patch(self, subject: Subject, index_ini) -> Subject:
        return self.crop(subject, index_ini, tuple(self._size()))

    def crop(self, subject: Subject, index_ini, patch_size) -> Subject:
        ini = [int(v) for v in index_ini]
        fin = [i + int(s) for i, s in zip(ini, patch_size, strict=True)]
        shape = subject.spatial_shape
        bounds = [v for a in range(3) for v in (ini[a], int(shape[a]) - fin[a])]
        patch = Crop(bounds).apply_transform(subject)
        patch[LOCATION] = torch.tensor(ini + fin)
        patch.update_attributes()
        return patch

    def __call__(self, subject: Subject, num_patches: int | None = None) -> Generator[Subject]:
        subject.check_consistent_spatial_shape()
        subject.check_consistent_orientation()
        subject.check_consistent_affine()
        if np.any(self.patch_size > np.array(subject.spatial_shape)):
            raise RuntimeError(
                f"Patch size {tuple(self._size())} cannot be larger than image size"
                f" {tuple(subject.spatial_shape)}"
            )
        kwargs = {} if num_patches is None else {"num_patches": num_patches}
        return self._generate_patches(subject, **kwargs)

    def _generate_patches(self, subject: Subject, num_patches: int | None = None):
        raise NotImplementedError

    def get_probability_map(self, subject: Subject):
        raise NotImplementedError


class UniformSampler(PatchSampler):
    def get_probability_map(self, subject: Subject) -> torch.Tensor:
        return torch.ones(1, *subject.spatial_shape)

    def _generate_patches(
        self, subject: Subject, num_patches: int | None = None
    ) -> Generator[Subject]:
        valid = [int(s) - p for s, p in zip(subject.spatial_shape, self._size(), strict=True)]
        left = num_patches if num_patches is not None else True
        while left:
            seed = draws.stream_seed("UniformSampler", subject)
            yield self.extract_patch(subject, native.plane_patch_corner(seed, valid))
            if num_patches is not None:
                left -= 1
