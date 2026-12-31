"""Where the samples of a slab lie: the place of every ``(slice or kz, ky, kx)`` in the play of its sequence,
and the slices of a sequence that excites one or a few at a time. All data is SIMULATED."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from spectramr.config.schemas.data.scanner_twin_families import is_multislice
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.infrastructure.physics.fft_ops import fft1c

__all__ = [
    "bands_of",
    "finer",
    "places_of",
    "read_of",
    "slab_options",
    "slab_timing",
    "slices_encoded",
]


def slab_options(config: Any, row: Any, slice_mm: float) -> dict[str, Any]:
    """What the writer of ``row`` is given of the slab."""
    nz = config.volume.partitions
    if is_multislice(row):
        return {"slices": nz, "slice_mm": slice_mm}
    return {"partitions": nz, "slice_mm": nz * slice_mm}


def _grid(k: np.ndarray, samples: np.ndarray, rows: int, fov: float, n: int, nz: int) -> np.ndarray:
    """``samples`` at their places ``(nz, n, n)`` by their ``k``; -1 in the rows that are not read."""
    library = part("item: volume", "sequence_encoding", ("volume_kspace",))
    read = library.volume_kspace(torch.from_numpy(samples)[None], k, (nz, rows, n))[0].numpy()
    out = np.full((nz, n, n), -1)
    out[:, np.unique(np.rint(k[:, 1] * fov * 1e-3).astype(int)) + n // 2] = read
    return out


def _slices(config: Any, row: Any, code: Any, bands: int) -> np.ndarray:
    """The lowest slice that each readout holds."""
    if (of := code.labels.get("SLC")) is not None:
        return np.asarray(of)
    library = part("protocols.*.family", "sequence_slices", ("slices_of_readout",))
    order = row.sequence.get("slice_order", "interleaved")
    held = library.slices_of_readout(config.volume.partitions, order, code.readouts, bands)
    return np.array([slices[0] for slices in held])


def bands_of(row: Any, whole: bool = False) -> int:
    """The slices that one readout holds; one in the ``whole`` sequence."""
    return 1 if whole or not is_multislice(row) else row.sequence.get("bands", 1)


def places_of(config: Any, anatomy: str, row: Any, code: Any, whole: bool) -> np.ndarray:
    """``(partitions, n, n)``: the sample of the play at every place of the slab; -1 where none is read. A
    readout of a few slices stands at the lowest of them. ``whole``: ``code`` leaves nothing out."""
    nz, n, fov = config.volume.partitions, config.matrix, config.fov_mm[anatomy]
    samples = getattr(code, "samples", None)
    samples = np.arange(len(code.k)) if samples is None else samples[0]
    if not is_multislice(row):
        return _grid(code.k, samples, len(samples) // (nz * n), fov, n, nz)
    of = _slices(config, row, code, bands_of(row, whole))
    out = np.full((nz, n, n), -1)
    flat = code.k * np.array([1.0, 1.0, 0.0])  # kz moves the slices of a group against each other
    for z in range(nz // bands_of(row, whole)):
        mine = (of == z)[code.readout]
        out[z] = _grid(flat[mine], samples[mine], int(mine.sum()) // n, fov, n, 1)[0]
    return out


def read_of(config: Any, row: Any, code: Any, places: np.ndarray) -> np.ndarray:
    """``(kz, ky)``: 1 where the slab, encoded along z, is read. The sum of ``bands`` slices is every
    ``bands``-th kz of the slab, from the one to which the gradient along z moves the line."""
    lines = places[..., 0]
    if (bands := bands_of(row)) == 1:
        return (lines >= 0).astype(np.float32)
    nz, taken = len(lines), lines[0] >= 0
    steps = code.k[lines[0], 2] * nz * config.volume.slice_mm * 1e-3
    if np.abs(steps - np.rint(steps))[taken].max() > 1e-3:
        raise ValueError("protocols.*.sequence.caipi_shift must divide its bands")
    kz = np.arange(nz)[:, None] - nz // 2
    return (taken & ((kz - np.rint(steps)) % bands == 0)).astype(np.float32)


def _thin(value: Any, k: int, axis: int, dims: int) -> Any:
    """The map ``value`` of every layer for ``k`` parts of each; one of all layers as it is."""
    if isinstance(value, torch.Tensor) and value.ndim == dims:
        return value.repeat_interleave(k, axis)
    return value


def _thin_spread(spread: Any, k: int) -> Any:
    """How far the field changes along x, y and z across each of ``k`` parts of every layer."""
    out = _thin(spread, k, 1, 4)
    if out is None or k == 1:
        return out
    return out * out.new_tensor([1.0, 1.0, 1.0 / k]).view(3, *[1] * (out.ndim - 1))


def slab_timing(row: Any, timing: Any) -> Any:
    """``timing`` with the flip angle of a slice where a pulse excites a few, whose sum is not that angle."""
    return timing._replace(flip_deg=row.flip_deg or 90.0) if bands_of(row) > 1 else timing


def finer(image: Callable[..., Any], row: Any) -> Callable[..., Any]:
    """``image``, a play of a slab, with each slice of a multislice sequence in as many parts as its pulses ask
    for, whose signals are those of one slice."""
    if not is_multislice(row):
        return image
    k = max(1, round(row.pulses.slice_bins / row.pulses.slice_extent))

    def play(seq: Any, layers: Any, scanner: Any, **given: Any) -> Any:
        nz = len(layers)
        thin = [replace(m, slice_mm=m.slice_mm / k) for m in layers for _ in range(k)]
        scanner = replace(
            scanner, b0_hz=_thin(scanner.b0_hz, k, 0, 3), b1_scale=_thin(scanner.b1_scale, k, 0, 3),
            coil_maps=_thin(scanner.coil_maps, k, 1, 4), b0_spread_hz=_thin_spread(scanner.b0_spread_hz, k),
        )  # fmt: skip
        out = image(seq, thin, scanner, **given | {"matrix": (1, *given["matrix"][1:])})
        # Signal and noise per voxel of the whole slab, of which a slice is one part.
        return replace(out, signal=out.signal * nz, noise_std=np.asarray(out.noise_std) * nz)

    return play


def slices_encoded(kspace: torch.Tensor, row: Any, whole: bool = False) -> torch.Tensor:
    """``[coil, z, ky, kx]`` with z encoded, as every slab is served. ``whole``: the slices one by one, which are given
    the phases of the pulse that excites them together in the input."""
    if not is_multislice(row):
        return kspace
    if whole and (bands := bands_of(row)) > 1:
        design = part("protocols.*.sequence.bands", "rf_design", ("schroeder_phases",))
        phases = np.exp(-1j * np.asarray(design.schroeder_phases(bands)))
        each = np.repeat(phases, kspace.shape[1] // bands).astype(np.complex64)
        kspace = kspace * torch.from_numpy(each).to(kspace.device)[None, :, None, None]
    return fft1c(kspace, dim=1)
