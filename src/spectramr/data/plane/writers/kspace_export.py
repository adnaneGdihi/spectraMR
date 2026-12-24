"""Complex k-space volumes of the held-out test pass: prediction, scored target and mask.

One HDF5 file per volume and per scored rung, ``<rung>/<file_id>.h5``, holding ``pred`` and
``target`` (complex64 ``(C, H, W, D)``) and ``mask`` (uint8 ``(H, W, D)``, 1 = measured), with
``kspace_export.json`` beside the rung directories. ``OutputWriter`` casts to float32 and so drops
the imaginary part; complex volumes are written here.

Each volume's ``pred``, ``target`` and ``mask`` are stacked straight into their file dtypes
(complex64, uint8; a slice of another dtype is converted alone), then ``write_h5`` gathers the
slice-last view chunk by chunk into gzip level 1 datasets and publishes the file atomically.
Peak memory of a flush: the held slices, one buffer per array, and ``threads`` gzip chunks.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.data.plane._native import native
from spectramr.data.plane.writers.volume_assembler import ordered_slices, stack_last
from spectramr.shared.utils.safe_io import atomic_publish

KSPACE_EXPORT_SUBDIR = "kspace_export"
KSPACE_EXPORT_MANIFEST = "kspace_export.json"
PRED_KEY, TARGET_KEY, MASK_KEY = "pred", "target", "mask"
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")

__all__ = [
    "KSPACE_EXPORT_MANIFEST",
    "KSPACE_EXPORT_SUBDIR",
    "MASK_KEY",
    "PRED_KEY",
    "TARGET_KEY",
    "KSpaceVolumeExporter",
    "is_kspace_export_dir",
    "read_kspace_volume",
    "write_kspace_volume",
]

_KEYS = (PRED_KEY, TARGET_KEY, MASK_KEY)
_DTYPES = {PRED_KEY: np.dtype(np.complex64), TARGET_KEY: np.dtype(np.complex64)}
_DTYPES[MASK_KEY] = np.dtype(np.uint8)


def is_kspace_export_dir(directory: str | Path) -> bool:
    """Whether ``directory`` is one rung of an export (its parent holds the manifest)."""
    return (Path(directory).parent / KSPACE_EXPORT_MANIFEST).is_file()


def _as(a: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """The array in its file dtype: itself when it has it (the encoder borrows it)."""
    return a if a.dtype == dtype else a.astype(dtype)


def _check(name: str, shapes: tuple[tuple[int, ...], ...], complex_: tuple[bool, bool]) -> None:
    pred, target, mask = shapes
    if not all(complex_):
        raise ValueError(f"{name}: pred and target must be complex k-space.")
    if pred != target or len(pred) != 4 or mask != pred[1:]:
        raise ValueError(
            f"{name}: pred {pred}, target {target} and mask {mask} must "
            "be (C, H, W, D), (C, H, W, D) and (H, W, D)."
        )


def _write(path: Path, arrays: dict[str, np.ndarray], attrs: Mapping[str, Any]) -> None:
    native.write_h5(Path(path), arrays, compression="gzip", compression_opts=1, attrs=dict(attrs))


def write_kspace_volume(
    path: Path,
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    attrs: Mapping[str, Any],
) -> None:
    """Write one volume; ``pred``/``target`` ``(C, H, W, D)`` complex, ``mask`` ``(H, W, D)``.

    Raises:
        ValueError: An array is not complex, or the three disagree on shape.
    """
    complex_ = (np.iscomplexobj(pred), np.iscomplexobj(target))
    _check(path.name, (np.shape(pred), np.shape(target), np.shape(mask)), complex_)
    arrays = {
        k: _as(np.asarray(a), _DTYPES[k]) for k, a in zip(_KEYS, (pred, target, mask), strict=True)
    }
    _write(path, arrays, attrs)


def read_kspace_volume(path: str | Path) -> dict[str, np.ndarray]:
    """``{pred, target, mask}`` of one exported volume, each read by its exact key.

    Raises:
        KeyError: A dataset is missing; no other dataset is read in its place.
    """
    got: dict[str, np.ndarray] = {}
    missing = []
    for key in _KEYS:
        try:
            got[key] = native.read_hdf5(Path(path), key)[0]
        except KeyError:
            missing.append(key)
    if missing:
        raise KeyError(f"{path}: no {missing} dataset; not a k-space export volume.")
    return got


class KSpaceVolumeExporter:
    """Collects slices per rung and volume and writes each volume once it is complete.

    The test loader serves one volume's slices together, so a volume is flushed when the next
    ``file_id`` arrives, which bounds host memory to one volume per rung. A volume met again
    after its flush raises instead of overwriting the file.

    Args:
        out_dir: The export root; rungs land in subdirectories.
        provenance: Stamped into the manifest and into every file's attributes.
    """

    def __init__(self, out_dir: str | Path, provenance: Mapping[str, Any]) -> None:
        self.out_dir = Path(out_dir)
        self.provenance = dict(provenance)
        self._current: str | None = None
        self._slices: dict[str, dict[str, dict[int, tuple[np.ndarray, ...]]]] = {}
        self._flushed: set[str] = set()
        self._files: dict[str, list[str]] = {}
        self._shape: dict[str, tuple[int, ...]] = {}
        self._bytes: dict[str, int] = {}
        self._applied: dict[str, dict[str, Any]] = {}
        self._disk: dict[str, int] = {}

    def add(
        self,
        rung: str,
        file_id: str,
        slice_index: int,
        pred: np.ndarray,
        target: np.ndarray,
        mask: np.ndarray,
        applied: Mapping[str, Any],
    ) -> None:
        """One slice: ``pred``/``target`` ``(C, H, W)`` complex, ``mask`` ``(H, W)``."""
        seen = self._applied.setdefault(rung, dict(applied))
        if seen != dict(applied):
            raise ValueError(
                f"{rung}: scoring applied {dict(applied)} to {file_id} slice {slice_index}, "
                f"but {seen} to earlier slices; one rung cannot be exported under both."
            )
        if file_id in self._flushed:
            raise ValueError(
                f"{file_id} was already written; the test loader served its slices apart."
            )
        if file_id != self._current:
            self._flush()
            self._current = file_id
        bucket = self._slices.setdefault(rung, {}).setdefault(file_id, {})
        if slice_index in bucket:
            raise ValueError(f"{rung}/{file_id}: slice {slice_index} was exported twice.")
        bucket[slice_index] = (pred, target, mask)

    def finish(self) -> dict[str, Any]:
        """Write what is left and the manifest; returns the manifest."""
        self._flush()
        manifest = {
            **self.provenance,
            "layout": {
                PRED_KEY: "C,H,W,D complex64",
                TARGET_KEY: "C,H,W,D complex64",
                MASK_KEY: "H,W,D uint8 (1 = measured)",
            },
            "rungs": {rung: sorted(files) for rung, files in sorted(self._files.items())},
            "applied": dict(sorted(self._applied.items())),
            "first_volume_shape": {rung: list(s) for rung, s in sorted(self._shape.items())},
            "bytes_written": dict(sorted(self._bytes.items())),
            "bytes_on_disk": dict(sorted(self._disk.items())),
        }
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / KSPACE_EXPORT_MANIFEST
        atomic_publish(path, lambda tmp: Path(tmp).write_text(json.dumps(manifest, indent=2)))
        return manifest

    def _flush(self) -> None:
        fid = self._current
        if fid is None:
            return
        for rung, volumes in self._slices.items():
            slices = volumes.pop(fid, None)
            if not slices:
                continue
            # Each assembly's checks first, then the complex and shape checks.
            parts = [ordered_slices({i: s[k] for i, s in slices.items()}) for k in range(3)]
            kinds = [np.result_type(*p) for p in parts]
            name = f"{_UNSAFE.sub('-', fid)}.h5"
            _check(
                name,
                tuple((*p[0].shape, len(p)) for p in parts),
                (kinds[0].kind == "c", kinds[1].kind == "c"),
            )
            arrays = {k: stack_last(p, _DTYPES[k]) for k, p in zip(_KEYS, parts, strict=True)}
            pred, mask = arrays[PRED_KEY], arrays[MASK_KEY]
            attrs = {
                **{k: str(v) for k, v in self.provenance.items()},
                "rung": rung,
                "file_id": fid,
                "applied": json.dumps(self._applied[rung], sort_keys=True),
            }
            _write(self.out_dir / rung / name, arrays, attrs)
            self._disk[rung] = self._disk.get(rung, 0) + (self.out_dir / rung / name).stat().st_size
            self._files.setdefault(rung, []).append(name)
            self._shape.setdefault(rung, tuple(pred.shape))
            self._bytes[rung] = self._bytes.get(rung, 0) + 16 * pred.size + mask.size
        self._flushed.add(fid)
        self._current = None
