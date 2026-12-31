"""``SliceVolumeDataset`` on the plane: the owner's wrapper
over a plane base dataset, serving depth-``slab_depth`` windows of each base item.

The owner's control flow is kept: the window map from each record's ``shape`` (canonicalised) or
the on-disk header shape (``shape[slice_axis]``, read by the Rust NIfTI header parse, no voxel
read), else one base load; the per-volume LRU with ``redraw``; the depth-last canonicalisation;
every image key windowed and copied on its own (the base's aliases are not kept), then the base's
non-image keys, then ``slice_index``; the history is dropped. The window is a copy of the base
item's tensor, which torch's ``index_select`` already does; no Rust is added for it.

Plane differences: the cache is shared by the loader's threads, so its bookkeeping is locked and a
base load runs outside the lock (a thread asking for a volume being loaded waits); the redraw quota
counts one worker (``get_worker_info`` is None under threads); a base load inside a draw scope
draws under ``volume<base_idx>`` in the scope's pass and seed, so the volume a window sees does not
depend on which window loaded it (the owner's draws follow the worker's generator). A header of
another nibabel format (``.mgz``, ``.img``, ...) is refused by name.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import Counter, OrderedDict
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from spectramr.data.index.file_lookup import _canonical_depth_index, header_depth
from spectramr.data.plane import draws
from spectramr.data.plane.compose import Compose
from spectramr.data.plane.crop_or_pad import CropOrPad
from spectramr.data.plane.datasets._refusal import planned
from spectramr.data.plane.image import Image, ScalarImage
from spectramr.data.plane.project.canonical_orientation import turns_to_canonical
from spectramr.data.plane.project.volume_step import regridding_steps
from spectramr.data.plane.subject import Subject
from spectramr.data.readers.records import Place
from spectramr.data.readers.volume_geometry import VolumeKey, volume_places

logger = logging.getLogger(__name__)

_OTHER_HEADERS = (".mgz", ".mgh", ".img", ".hdr", ".nia", ".mnc", ".par", ".rec")


def _padded_shape(chain: Any) -> tuple[int, ...] | None:
    """The one shape ``chain`` crops or pads every volume to, None where the files decide."""
    steps = [m for m in chain if isinstance(m, CropOrPad)] if isinstance(chain, Compose) else []
    if not steps:
        return None
    last, shape = steps[-1], steps[-1].target_shape
    if last.mask_name or last.only_crop or last.only_pad or last.units != "voxels":
        return None
    return None if shape is None or None in shape else tuple(int(n) for n in shape)


def _volumes_of(record: Any) -> dict[str, VolumeKey]:
    """The files a record reads, by the name of the image each becomes."""
    if not isinstance(record, dict):
        return {}
    input_ = record.get("primary_path") or record.get("path")
    named = {
        "input": (input_, record.get("volume")),
        "target": (record.get("target_path"), record.get("target_volume")),
    }
    return {name: (str(path), volume) for name, (path, volume) in named.items() if path is not None}


class SliceVolumeDataset(torch.utils.data.Dataset):
    """Each depth-``slab_depth`` window of a volumetric plane dataset as one sample.

    ``slab_depth=None`` serves each volume whole, whatever its depth.
    """

    def __init__(
        self,
        base: Any,
        slice_axis: int = -1,
        slab_depth: int | None = 1,
        cache_size: int = 2,
        canonicalize_axes: bool = True,
        redraw: bool = False,
        min_depth: int | None = None,
    ) -> None:
        if slab_depth is not None and slab_depth < 1:
            raise ValueError(f"slab_depth must be >= 1, got {slab_depth}.")
        self.base = base
        self.slice_axis = slice_axis
        self.slab_depth = None if slab_depth is None else int(slab_depth)
        #: The base serves RAS+ volumes, whose last axis runs foot to head whatever their sizes.
        self.turned = turns_to_canonical(getattr(base, "transform", None))
        self.canonicalize_axes = bool(canonicalize_axes) and not self.turned
        self._padded = _padded_shape(getattr(base, "transform", None))
        self._regrids = regridding_steps(getattr(base, "transform", None))
        self._cache_size = max(1, int(cache_size))
        self._cache: OrderedDict[int, Subject] = OrderedDict()
        self.redraw = bool(redraw)
        self._served: dict[int, int] = {}
        self._lock = threading.RLock()
        self._loaded = threading.Condition(self._lock)
        self._loading: set[int] = set()
        index = getattr(base, "index", None)
        if index is None:
            raise AttributeError(
                "SliceVolumeDataset requires the base dataset to expose `.index` "
                "(the record list) so per-volume depth can be resolved."
            )
        self._index_map: list[tuple[int, int]] = []
        volumes = (v for r in index if not self._stated(r) for v in _volumes_of(r).values())
        places = volume_places(v for v in volumes if not v[0].lower().endswith(_OTHER_HEADERS))
        dropped = 0
        for base_idx in range(len(index)):
            needed = self.slab_depth or min_depth
            depth = 0 if needed is None else self._depth_of(base_idx, places)
            if needed is not None and depth < needed:
                raise ValueError(
                    f"SliceVolumeDataset: record {base_idx} has depth {depth} < slab_depth "
                    f"{needed}; cannot form a window."
                )
            if self.slab_depth is None:
                self._index_map.append((base_idx, 0))
                continue
            n_windows = depth // self.slab_depth
            dropped += depth - n_windows * self.slab_depth
            self._index_map += [(base_idx, w * self.slab_depth) for w in range(n_windows)]
        self._windows_per_volume = dict(Counter(b for b, _ in self._index_map))
        logger.info(
            "[DATASET] SliceVolumeDataset: %d volumes -> %d windows "
            "(slab_depth=%s, axis=%d, dropped %d trailing slices)",
            len(index),
            len(self._index_map),
            self.slab_depth,
            slice_axis,
            dropped,
        )

    def _stated(self, record: Any) -> tuple[int, ...] | None:
        """The ``shape`` a record states, where that is the shape served."""
        shape = record.get("shape") if isinstance(record, dict) else None
        return None if shape is None or len(shape) < 3 or self._regrids else tuple(shape)

    def _depth_of(self, base_idx: int, places: Mapping[VolumeKey, Place | None]) -> int:
        if self._padded is not None:
            return header_depth(self._padded, self.slice_axis, self.canonicalize_axes)
        rec = self.base.index[base_idx]
        if (shape := self._stated(rec)) is not None:
            if self.canonicalize_axes:
                spatial = tuple(int(x) for x in shape[-3:])
                return spatial[_canonical_depth_index(spatial)]
            return int(shape[self.slice_axis])
        files = _volumes_of(rec)
        if (volume := files.get("input")) is not None:
            if volume[0].lower().endswith(_OTHER_HEADERS):
                kind = Path(volume[0]).suffix
                raise planned("SliceVolumeDataset", "slice_dataset.py", f"a {kind!r} header")
            known = {name: at for name, v in files.items() if (at := places.get(v)) is not None}
            if len(known) == len(files):
                disk = self._served_shape(known) if self._regrids else known["input"][0]
                return header_depth(tuple(disk), self.slice_axis, self.canonicalize_axes)
        subject = self._load_volume(base_idx)
        return int(
            next(iter(subject.get_images_dict(intensity_only=False).values())).data.shape[
                self.slice_axis
            ]
        )

    def _served_shape(self, known: Mapping[str, Place]) -> tuple[int, ...]:
        """The ``(X, Y, Z)`` of the input once the steps that move it to another grid have run."""
        at: Mapping[str, Any] = {
            n: ((*shape, 1)[:3], affine) for n, (shape, affine) in known.items()
        }
        for step in self._regrids:
            at = step.places_after(at)
        return at["input"][0]

    def _load_volume(self, base_idx: int) -> Subject:
        with self._lock:
            quota = max(1, math.ceil(self._windows_per_volume.get(base_idx, 1)))
            while True:
                if base_idx in self._cache and not (
                    self.redraw and self._served[base_idx] >= quota
                ):
                    self._cache.move_to_end(base_idx)
                    self._served[base_idx] += 1
                    return self._cache[base_idx]
                if base_idx not in self._loading:
                    break
                self._loaded.wait()  # another thread decodes this volume; serve its copy
            self._cache.pop(base_idx, None)
            self._loading.add(base_idx)
        try:
            key = draws.stage_key()
            scope = (
                nullcontext()
                if key is None
                else draws.draw_scope(f"volume{base_idx}", pass_index=key[1], seed=key[0])
            )
            with scope:
                subject = self.base[base_idx]
            if self.canonicalize_axes:
                subject = self._canonicalize_subject(subject)
        except BaseException:
            with self._lock:
                self._loading.discard(base_idx)
                self._loaded.notify_all()
            raise
        with self._lock:
            self._loading.discard(base_idx)
            self._cache[base_idx] = subject
            self._served[base_idx] = 1
            while len(self._cache) > self._cache_size:
                evicted, _ = self._cache.popitem(last=False)
                self._served.pop(evicted, None)
            self._loaded.notify_all()
            return subject

    @staticmethod
    def _rebuilt(subject: Subject, images: dict[str, Image]) -> Subject:
        out = dict(images)
        out.update(
            (k, v) for k, v in subject.items() if k not in images and not isinstance(v, Image)
        )
        return Subject(**out)

    def _canonicalize_subject(self, subject: Subject) -> Subject:
        target = self.slice_axis
        images: dict[str, Image] = {}
        moved = False
        for key, image in subject.get_images_dict(intensity_only=False).items():
            tensor = image.data
            spatial = tuple(int(x) for x in tensor.shape[-3:])
            depth_axis = tensor.ndim - 3 + _canonical_depth_index(spatial)
            tgt = target if target >= 0 else tensor.ndim + target
            if depth_axis != tgt:
                tensor = torch.movedim(tensor, depth_axis, tgt).contiguous()
                moved = True
            images[key] = type(image)(tensor=tensor, affine=image.affine)
        if not moved:
            return subject
        logger.warning(
            "[DATASET] SliceVolumeDataset: canonicalised a transposed volume to depth-last (the "
            "slice axis was permuted into an in-plane position — e.g. the sub-0011 T1w stored "
            "[C, D, H, W])."
        )
        return self._rebuilt(subject, images)

    def dry_iter(self) -> list[Subject]:
        """Per-window shells for the Queue's epoch length, as the owner's."""
        stub = torch.zeros(1, 1, 1, 1)
        out = []
        for base_idx, start in self._index_map:
            rec = self.base.index[base_idx]
            if isinstance(rec, dict):
                path = str(rec.get("primary_path", rec.get("path", "unknown")))
                file_id = rec.get("file_id", Path(path).stem)
            else:
                path, file_id = "unknown", "unknown"
            out.append(
                Subject(
                    input=ScalarImage(tensor=stub), path=path, file_id=file_id, slice_index=start
                )
            )
        return out

    def __len__(self) -> int:
        return len(self._index_map)

    def __getitem__(self, idx: int) -> Subject:
        base_idx, start = self._index_map[idx]
        subject = self._load_volume(base_idx)
        axis = self.slice_axis
        images = {
            key: type(image)(
                tensor=image.data.narrow(
                    axis, start, self.slab_depth or image.data.shape[axis]
                ).clone(),
                affine=image.affine,
            )
            for key, image in subject.get_images_dict(intensity_only=False).items()
        }
        new = self._rebuilt(subject, images)
        new["slice_index"] = start
        return new
