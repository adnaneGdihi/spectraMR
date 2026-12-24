"""The patches of one volume for the device patch queue: cut on the device, or by the host chain.

Equivalence: ``corners_of`` gives the host sampler's corners for the same draws, and ``host_visit``
the host queue's patches. Peak memory: the patches cut; no patch keeps its volume alive.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from spectramr.data.plane._native import native
from spectramr.data.plane.device_batch import is_image
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.patch_schedule import Visit
from spectramr.data.plane.subject import Subject

__all__ = ["corners_of", "cut", "host_visit", "nbytes", "own"]


def nbytes(values: Mapping[str, Any]) -> int:
    """The bytes of the distinct device storages behind ``values``."""
    tensors = (v["data"] if is_image(v) else v for v in values.values())
    storages = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for t in tensors
        if isinstance(t, torch.Tensor) and t.device.type != "cpu"
    }
    return sum(storages.values())


def cut(volume: Mapping[str, Any], corners: Sequence[Sequence[int]], size: Sequence[int]):
    """The patches of ``size`` at ``corners`` of a one-item chain batch. Images are copied out, and
    so is every other tensor once, so no patch keeps the volume's storage alive."""
    shared = {
        k: v.clone() if isinstance(v, torch.Tensor) else v
        for k, v in volume.items()
        if not is_image(v)
    }
    patches = []
    for corner in corners:
        where = (..., *(slice(i, i + n) for i, n in zip(corner, size, strict=True)))
        made: dict[tuple, torch.Tensor] = {}
        patch = {}
        for key, v in volume.items():
            if not is_image(v):
                patch[key] = shared[key]
                continue
            data = v["data"]
            buffer = (data.data_ptr(), data.shape, data.stride(), data.dtype)
            if buffer not in made:
                made[buffer] = data[where].clone(memory_format=torch.contiguous_format)
            patch[key] = made[buffer]
        patches.append(patch)
    return patches


def own(patch: Mapping[str, Any]) -> dict[str, Any]:
    """``patch`` with its own copy of the tensors it shares with its volume's other patches; its
    images are its own already."""
    made: dict[int, torch.Tensor] = {}
    out = dict(patch)
    for key, v in patch.items():
        if isinstance(v, torch.Tensor):
            out[key] = made.setdefault(id(v), v.clone())
    return out


def host_visit(queue: Any, visit: Visit) -> list[Any]:
    """Every patch of ``visit`` as the host queue cuts it, made on the calling thread."""
    alone = copy.copy(queue)
    alone._subjects_iterable, alone.device_visits = None, None
    alone.num_workers, alone.subject_prefetch = 0, None
    live = iter(alone._subject_loader(visit.pass_index, sampler=[visit.subject]))
    try:
        return next(live)
    finally:
        live.close()


def corners_of(
    sampler: Any, volume: Any, visit: Visit, wanted: list[int], root: int
) -> list[list[int]]:
    """The host sampler's corners for the draws ``wanted``, after its own checks of the item."""
    images = {
        # One element behind each extent: the checks read shapes and affines only.
        k: ScalarImage(
            tensor=torch.zeros(1).expand(tuple(v["data"].shape[1:])), affine=v["affine"][0]
        )
        for k, v in volume.items()
        if is_image(v)
    }
    item = Subject(images)
    sampler(item)
    valid = [int(s) - n for s, n in zip(item.spatial_shape, sampler._size(), strict=True)]
    first, sample = volume.draws[0], f"patch:{visit.subject}"
    name = type(sampler).__name__
    return [
        native.plane_patch_corner(
            native.plane_draw_seed(root, visit.pass_index, sample, name, str(first + k)), valid
        )
        for k in wanted
    ]
