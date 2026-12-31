"""Raw scans of one known 2-D object, written by the library's testing writers in each format."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr_io.testing import bruker, ge, ismrmrd, philips, twix

from spectramr.infrastructure.physics.fft_ops import fft2c

NY, NX, COILS, SLICES = 8, 16, 2, 3


def kspace(seed: int = 0, ny: int = NY, nx: int = NX) -> np.ndarray:
    """``(slice, coil, ky, kx)`` of smooth blobs off the centre, so a flip or a shift shows."""
    y, x = np.meshgrid(np.arange(ny) / ny, np.arange(nx) / nx, indexing="ij")
    image = np.stack(
        [
            [
                np.exp(-((y - 0.3 - 0.1 * s) ** 2 + (x - 0.6) ** 2) / 0.03) * (c + 1j)
                for c in range(COILS)
            ]
            for s in range(SLICES)
        ]
    )
    return fft2c(torch.from_numpy(image.astype(np.complex64) * (1000 + seed))).numpy()


def _lines(k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lines ``(n, coil, kx)`` in a shuffled order, with the slice and the row of each."""
    order = np.random.default_rng(1).permutation(k.shape[0] * k.shape[2])
    s, y = np.divmod(order, k.shape[2])
    return k[s, :, y], s, y


def write_bruker(root, k):
    steps = list(range(-NY // 2, NY // 2))
    acqp = {"NI": SLICES, "NSLICES": SLICES, "ACQ_size": [2 * NX, NY], "ACQ_obj_order": [0, 2, 1]}
    lines = [k[s, :, y] for y in range(NY) for s in (0, 2, 1)]
    method = {"PVM_EncSteps1": steps, "PVM_EncMatrix": [NX, NY], "PVM_Matrix": [NX, NY]}
    return bruker.write_fid(
        root / "7", np.stack(lines), acqp=acqp, method=method, kind="GO_32BIT_FLOAT"
    )


def write_philips(root, k, oversampling: str = "1.0000"):
    vectors = [
        philips.Vectors(v, channels=tuple(range(COILS)), labels={"loca": s, "ky": y - NY // 2})
        for v, s, y in zip(*_lines(k), strict=True)
    ]
    general = [
        (*g[:4], oversampling if g[3] == "kx_oversample_factor" else g[4]) for g in philips.GENERAL
    ]
    return philips.write_list_data(root / "raw_001", vectors, general=general)


def write_ge(root, k):
    return ge.write_pfile(root / "P00512.7", np.round(k.swapaxes(1, 2)[:, None]))


def write_twix(root, k, lines_declared: int = NY, **fields):
    lines = [
        twix.Line(data=v, counters=(y, fields.get("average", 0), s, *(0,) * 11))
        for v, s, y in zip(*_lines(k), strict=True)
    ]
    # The writer has no key for the matrix, so it rides on the last one it prints.
    declared = f"2.9\nsKSpace.lPhaseEncodingLines = {lines_declared}"
    path = root / "meas.dat"
    twix.write_twix(
        path,
        [[*lines, twix.Line(flags=("acqend",))]],
        protocol={"base_resolution": NX, "field_strength": declared},
    )
    return path


def write_ismrmrd(root, k, trajectory: str = "cartesian"):
    data, s, y = _lines(k)
    ny, nx = k.shape[-2:]
    rows = [((), 0, 0)] * len(data)
    heads, _, traj = ismrmrd.acquisitions(
        rows, ns=nx, nc=k.shape[1], channels=range(k.shape[1]), td=0
    )
    heads["idx"]["slice"], heads["idx"]["kspace_encode_step_1"] = s, y
    heads["idx"]["repetition"] = 0
    xml = (
        ismrmrd.XML.replace("<x>20</x><y>12</y>", f"<x>{nx}</x><y>{ny}</y>")
        .replace("<x>10</x><y>12</y>", f"<x>{nx}</x><y>{ny}</y>")
        .replace("<maximum>11</maximum>", f"<maximum>{ny - 1}</maximum>")
        .replace("<center>6</center>", f"<center>{ny // 2}</center>")
        .replace("cartesian", trajectory)
    )
    return ismrmrd.write(root / "scan.h5", heads, list(data), traj, xml=xml)


WRITERS = {
    "bruker": write_bruker,
    "philips": write_philips,
    "ge": write_ge,
    "twix": write_twix,
    "ismrmrd": write_ismrmrd,
}


def write_image(folder: Path, seed: int) -> Path:
    """A Bruker ``2dseq`` of ``(5, 6, 3)``: an image that ``import-scans`` converts."""
    data = np.random.default_rng(seed).integers(0, 200, (5, 6, 3))
    visu = {
        "VisuCoreExtent": [36.0, 25.0],
        "VisuCoreFrameThickness": [1.5],
        "VisuCoreOrientation": np.tile(np.eye(3).reshape(-1), (3, 1)),
        "VisuCorePosition": np.outer(np.arange(3), [0, 0, 1.5]),
    }
    folder.parent.mkdir(parents=True, exist_ok=True)
    return bruker.write_2dseq(folder, data, visu=visu)
