"""Digests of the files the plane writers produce for fixed inputs, one entry per writer and
case. ``python -m tests.unit.data.plane.writers._writer_digest`` prints the JSON that
``writer_digests.json`` holds; regenerate it only for a change meant to alter the files."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

AFFINE = np.array([[-1.0, 0, 0, 5], [0, 0, 2, 0], [0, 1.5, 0, -7], [0, 0, 0, 1]])


def _inputs() -> dict[str, np.ndarray]:
    r = np.random.default_rng(1234)
    vol = (r.standard_normal((12, 10, 6)) * 50).astype(np.float32)
    return {
        "f4": vol,
        "f4_strided": vol[::2, ::-1],
        "i2_fortran": np.asfortranarray((vol * 10).astype(np.int16)),
        "c8": (vol + 1j * vol[::-1]).astype(np.complex64),
        "u1_scalar": np.asarray(np.uint8(7)),
    }


def _cases(native):
    for name, a in _inputs().items():
        yield f"npy[{name}]", lambda p, a=a: native.write_npy(p, a), ".npy"
        if a.ndim:
            yield f"nifti[{name}]", lambda p, a=a: native.write_nifti(p, a, AFFINE), ".nii"
            yield (
                f"nifti_gz[{name}]",
                lambda p, a=a: native.write_nifti(p, a, AFFINE, gzip_level=1),
                ".nii.gz",
            )
    arrays = _inputs()
    yield "npz[deflated]", lambda p: native.write_npz(p, arrays), ".npz"
    yield "npz[stored]", lambda p: native.write_npz(p, arrays, compressed=False), ".npz"
    yield "h5[contiguous]", lambda p: native.write_h5(p, arrays), ".h5"
    attrs = {"rung": "R4", "applied": '{"a": 1}', "empty": ""}
    kspace = {"pred": arrays["c8"], "mask": (arrays["f4"] > 0).astype(np.uint8)}
    yield (
        "h5[gzip1_attrs]",
        lambda p: native.write_h5(p, kspace, compression="gzip", compression_opts=1, attrs=attrs),
        ".h5",
    )
    yield (
        "h5[slice_chunks_shuffle]",
        lambda p: native.write_h5(
            p,
            {"k": arrays["c8"]},
            chunks={"k": (1, 10, 6)},
            compression="gzip",
            compression_opts=1,
            shuffle=True,
            threads=3,
        ),
        ".h5",
    )
    vol = _inputs()["f4"]
    yield (
        "nifti[zooms_units]",
        lambda p: native.write_nifti(p, vol, AFFINE, zooms=(0.5, 0.6, 3.0), units="mm"),
        ".nii",
    )
    yield (
        "nifti[scanner_vector]",
        lambda p: native.write_nifti(
            p, vol[..., None, None].repeat(2, -1), AFFINE, recipe="scanner", vector=True
        ),
        ".nii",
    )


def compute(root: Path) -> dict[str, str]:
    import spectramr_io as native

    out = {}
    for i, (key, write, suffix) in enumerate(_cases(native)):
        path = root / f"case{i}{suffix}"
        write(path)
        out[key] = hashlib.blake2b(path.read_bytes(), digest_size=8).hexdigest()
    return out


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        print(json.dumps({"digests": compute(Path(d))}, indent=1, sort_keys=True))
