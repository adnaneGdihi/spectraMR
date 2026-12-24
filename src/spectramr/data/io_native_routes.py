"""IO routes that go through the reader facade: DICOM, TWIX, luma images and ITK volumes.

Kept out of ``io_strategies`` so that file does not grow; the strategies there call these.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.data.precision import active_precision, torch_dtype
from spectramr.data.readers.registry import registered_readers, slice_index_tuple

_ITK_READERS = registered_readers()
ITK_VOLUME_SUFFIXES = (
    *_ITK_READERS["metaimage"]["extensions"],
    *_ITK_READERS["nrrd"]["extensions"],
)


def float_plan(stored: np.dtype) -> tuple[type, torch.dtype]:
    """For samples stored as ``stored``: the NumPy float to compute in and the dtype to hold.

    The stored dtype is the header's (NIfTI datatype, DICOM BitsAllocated, HDF5 dataset type).
    float16 is a holding format only, so its arithmetic (a rescale) runs in float32.
    """
    kind = stored if stored.kind == "f" else np.dtype(np.int16)
    held = active_precision().float_dtype(torch_dtype(kind))
    return (np.float64 if held == torch.float64 else np.float32), held


def load_dicom_native(p: Path, metadata: dict | None) -> dict[str, Any]:
    """One file or one series through the Rust reader, rescaled by it in the compute float.

    Slices are ordered along the slice normal, the affine is the header's LPS affine, the
    metadata is the reader's acquisition attributes (no patient fields), and a multi-frame
    file is ``(1, F, H, W)``; ``core/dicom_plan.rs``.
    """
    from spectramr.data.readers import Selector, read

    slice_index = (metadata or {}).get("slice_index")
    one_slice = p.is_dir() and slice_index is not None
    index = slice_index_tuple(slice_index if one_slice else None)
    # DICOM samples are integers, so the compute float is known before the header is read.
    compute, held = float_plan(np.dtype(np.int16))
    record = read(p, Selector(index=index, float_dtype=np.dtype(compute).name))
    attrs = dict(record.attrs)
    tensor = record.array.to(held)
    # Layouts: file (1,H,W), series (1,D,H,W), one slice (1,1,H,W).
    tensor = tensor[None, None] if one_slice else tensor[None]
    affine = attrs.pop("affine")
    attrs["affine_from_header"] = affine is not None
    return {
        "data": tensor,
        "affine": np.eye(4) if affine is None else np.asarray(affine),
        "metadata": {k: v for k, v in attrs.items() if v is not None},
    }


def load_luma_native(path: Path) -> torch.Tensor:
    """The ``(H, W)`` uint8 luma of a PNG or JPEG from the Rust reader.

    Equal to PIL's ``convert("L")`` for any PNG kind and within 3 levels of it for a JPEG.
    """
    from spectramr.data.readers import Selector, read

    return read(path, Selector(mode="L")).array


def load_rgb_native(path: Path) -> np.ndarray:
    """An 8-bit PNG as uint8 ``(H, W, 3|4)``: PIL's ``convert("RGBA" if alpha else "RGB")``,
    except that a palette PNG with transparency keeps its alpha (PIL's ``RGB`` drops it)."""
    from spectramr.data.readers import read

    pixels = read(path).array.numpy()
    if pixels.dtype != np.uint8:
        raise ValueError(f"{path}: a {pixels.dtype} PNG; RGB pixels are read from 8-bit files only")
    if pixels.ndim == 2:
        return np.repeat(pixels[..., None], 3, axis=2)
    if pixels.shape[2] == 2:  # grey + alpha
        return np.concatenate([np.repeat(pixels[..., :1], 3, axis=2), pixels[..., 1:]], axis=2)
    return pixels


def load_twix_native(p: Path, metadata: dict | None) -> dict[str, Any]:
    """The imaging measurement's acquisitions and protocol header, both from the Rust reader."""
    from spectramr.data.readers import read
    from spectramr.data.readers.headers import twix_header

    header = twix_header(p)
    if header["version"] != "vd":
        raise NotImplementedError(
            f"TWIX {p.name}: VB k-space decoding is not enabled; re-export as VD/VE."
        )
    record = read(p)
    kspace = active_precision().cast(record.array)
    counters = np.asarray(record.attrs["line_counters"])
    lines = counters[:, 0].astype(np.int64)
    out_meta = dict(metadata or {})
    out_meta.update(
        format="twix",
        twix_version=header["version"],
        n_measurements=header["n_measurements"],
        source_path=str(p),
    )
    return {
        "data": kspace,
        "kspace": kspace,
        "line_indices": torch.from_numpy(lines),
        "loop_counters": {
            n: counters[:, i] for i, n in enumerate(record.attrs["line_counter_names"])
        },
        "header": header,
        "metadata": out_meta,
    }


class ItkVolumeStrategy:
    """MetaImage (``.mha``/``.mhd``) and NRRD (``.nrrd``/``.nhdr``) volumes through ``readers.read``.

    The facade returns ``(z, y, x)`` for a 3-D file and ``metadata['slice_index']`` selects one z
    plane. A 4-D NRRD is ``(list, z, y, x)`` (SimpleITK put the list axis last) and the index then
    selects along ``list``.
    """

    def load(self, path: str, metadata: dict | None = None) -> dict[str, Any]:
        from spectramr.data.readers import Selector, read

        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"volume not found: {p}")
        index = slice_index_tuple((metadata or {}).get("slice_index"))
        record = read(p, Selector(index=index))
        attrs = dict(record.attrs)
        array = record.array
        if array.is_floating_point() or array.is_complex():
            tensor = active_precision().cast(array)
        else:
            tensor = array.to(float_plan(array.numpy().dtype)[1])
        affine = attrs.pop("affine")
        return {
            "data": tensor[None],
            "affine": np.asarray(affine),
            "metadata": {k: v for k, v in attrs.items() if v is not None},
        }


__all__ = [
    "ITK_VOLUME_SUFFIXES",
    "ItkVolumeStrategy",
    "float_plan",
    "load_dicom_native",
    "load_luma_native",
    "load_twix_native",
]
