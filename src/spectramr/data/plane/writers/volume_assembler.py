"""``assemble_volume`` and ``VolumeAssembler`` on the native kernels.

The slices are stacked by ``spectramr_io.stack_into`` into one ``(D, *slice)`` buffer, and the
volume is that buffer's ``(*slice, D)`` view: the writers and the cast read any strides, so the
slice axis is never moved in memory here. Peak memory of a write: the slices the caller handed
over, one volume buffer, and the writer's output per channel.

``write_all`` releases a volume's slices once it is written, so ``volume``, ``add`` and a second
``write_all`` for that ``file_id`` raise instead of reading or rewriting them; ``written`` holds the
writer's own arrays and does not need them.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.data.affine_ops import from_canonical
from spectramr.data.plane._native import native
from spectramr.data.plane.writers.output_writer import OutputWriter
from spectramr.data.plane.writers.service import WRITER
from spectramr.data.readers.dicom_volumes import DicomSource


def stack_last(arrays: list[np.ndarray], dtype: np.dtype) -> np.ndarray:
    """``np.stack(arrays, axis=-1)`` as a view of one ``(D, *shape)`` buffer; any dtype, as bytes."""
    shape = arrays[0].shape
    buf = np.empty((len(arrays), *shape), dtype)
    rows = buf.reshape(len(arrays), -1).view(np.uint8) if buf.size else None
    if rows is not None:
        # A slice of another dtype is converted alone (numpy's promotion), so no volume is copied.
        parts = [np.ascontiguousarray(a, dtype).reshape(-1).view(np.uint8) for a in arrays]
        native.stack_into(parts, rows)
    return np.moveaxis(buf, 0, -1)


def assemble_volume(slices: Mapping[int, Any]) -> np.ndarray:
    """Stack ``{slice_index: (C, H, W)}`` into ``(C, H, W, D)`` in slice order.

    Raises:
        ValueError: The indices are not exactly ``0 .. D-1``, or the slice shapes differ.
    """
    arrays = ordered_slices(slices)
    return stack_last(arrays, np.result_type(*arrays))


def ordered_slices(slices: Mapping[int, Any]) -> list[np.ndarray]:
    """The slices in index order, with ``assemble_volume``'s checks and messages."""
    if not slices:
        raise ValueError("assemble_volume: no slices.")
    order = sorted(slices)
    if order != list(range(len(order))):
        missing = sorted(set(range(order[-1] + 1)) - set(order))
        raise ValueError(
            f"assemble_volume: slice indices must be 0..{len(order) - 1} with no gap or repeat; "
            f"got {order} (missing {missing})."
        )
    arrays = [_as_array(slices[i]) for i in order]
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays):
        raise ValueError("assemble_volume: slices disagree on shape.")
    return arrays


def _as_array(value: Any) -> np.ndarray:
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _stack_first(arrays: list[np.ndarray]) -> np.ndarray:
    """``np.stack(arrays)`` into one buffer through the native stack."""
    return np.moveaxis(stack_last(arrays, arrays[0].dtype), -1, 0)


class VolumeAssembler:
    """Collects slices per ``file_id`` and writes every complete volume once.

    Args:
        writer: The config-driven writer that owns format, naming and scaling.
    """

    def __init__(self, writer: OutputWriter) -> None:
        self._writer = writer
        self._slices: dict[str, dict[int, np.ndarray] | None] = {}  # None: written, released
        self._written: dict[str, np.ndarray] = {}

    def add(self, file_id: str, slice_index: int, prediction: Any) -> None:
        bucket = self._slices.setdefault(file_id, {})
        if bucket is None:
            raise ValueError(_released(file_id))
        if slice_index in bucket:
            raise ValueError(f"{file_id}: slice {slice_index} was predicted twice.")
        bucket[slice_index] = _as_array(prediction)

    def discard(self, file_id: str) -> None:
        """Drop every slice of ``file_id`` so it is neither written nor re-added as a repeat."""
        del self._slices[file_id]

    @property
    def file_ids(self) -> list[str]:
        return sorted(self._slices)

    def volume(self, file_id: str) -> np.ndarray:
        """The assembled ``(C, H, W, D)`` volume for ``file_id``, before the writer."""
        slices = self._slices[file_id]
        if slices is None:
            raise ValueError(_released(file_id))
        return assemble_volume(slices)

    def written(self, file_id: str) -> np.ndarray:
        """What was saved for ``file_id``: the arrays after the writer's per-channel scale and dtype.

        A multi-channel output stacks its channels on the first axis, as the files hold them.
        """
        return self._written[file_id]

    def write_all(
        self,
        affines: Mapping[str, np.ndarray | None],
        sources: Mapping[str, DicomSource | None] | None = None,
        *,
        turned: bool = False,
    ) -> dict[str, list[Path]]:
        """Write each volume with its source affine; returns the paths per ``file_id``.

        Every affine is checked before the first write, so a missing one leaves no partial
        output behind. A NIfTI or DICOM output with no affine raises; h5 and npy carry none.
        ``sources`` gives the DICOM volume an input came from, for a DICOM output. ``turned``: the
        predictions are RAS+, and each is written in the axis order of its input.
        """
        named = {"nifti": "NIfTI", "dicom": "DICOM"}.get(self._writer.config.format)
        if named is not None:
            absent = [fid for fid in self.file_ids if affines.get(fid) is None]
            if absent:
                raise ValueError(
                    f"{named} output needs the source affine, and none is known for {absent}. "
                    "Write h5 or npy, or give the input an affine."
                )
        done = [fid for fid in self.file_ids if self._slices[fid] is None]
        if done:
            raise ValueError(_released(done))
        if turned and (lost := [fid for fid in self.file_ids if affines.get(fid) is None]):
            raise ValueError(f"no affine is known for {lost}, so they cannot be turned back")
        written: dict[str, list[Path]] = {}
        multi = self._writer.config.multi_channel.enabled
        for fid in self.file_ids:
            volume = assemble_volume(self._slices[fid])
            if turned and (affine := affines.get(fid)) is not None:
                volume = np.ascontiguousarray(from_canonical(volume, affine))
            emitted = self._writer.emit(
                tensor=volume,
                subject_id=fid,
                file_id=fid,
                affine=affines.get(fid),
                source=(sources or {}).get(fid),
            )
            arrays = [_float32(a) for _, a in emitted]
            self._written[fid] = _stack_first(arrays) if multi else arrays[0]
            written[fid] = [path for path, _ in emitted]
            self._slices[fid] = None
        return written


def _released(file_id: Any) -> str:
    return f"{file_id}: already written; its slices were released by write_all"


def _float32(a: np.ndarray) -> np.ndarray:
    """``np.asarray(a, dtype=np.float32)``: the array itself when it is float32, else the cast."""
    return WRITER.cast(a, "float32")


__all__ = ["VolumeAssembler", "assemble_volume", "ordered_slices", "stack_last"]
