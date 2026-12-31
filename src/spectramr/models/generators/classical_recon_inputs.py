"""What a solver is handed of a batch: its input domain, measured mask and acquired windows."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

from spectramr.core.acquired_lines import acquirable_bins
from spectramr.core.native_extension import refuse_unknown_parameters
from spectramr.data.volume_types import channel_stacked_to_complex
from spectramr.infrastructure.physics.fft_ops import ifft2c

__all__ = [
    "grid_multiple",
    "measured_mask",
    "plane_inputs",
    "sampled_bins",
    "schema_parameters",
    "solve_in_windows",
    "solver_data",
]


def schema_parameters(meta: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    """Names, required ones and choices against the row; the values are checked at the solve."""
    table, name = meta["parameters"], meta["name"]
    refuse_unknown_parameters(meta, params)
    if missing := sorted(k for k, v in table.items() if v.get("required") and k not in params):
        raise ValueError(f"{name}: parameter(s) {missing} must be set.")
    for key, value in params.items():
        choices = table[key].get("choices")
        if choices and value not in choices:
            raise ValueError(f"{name}: {key} must be one of {choices}, got {value!r}.")
    return {k: params.get(k, v.get("default")) for k, v in table.items()}


def plane_inputs(meta: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Shape-only stand-ins for ``solvers.check``: a fully sampled 256 x 256 plane of two
    coils, the fewest a method that couples them takes."""
    coils = torch.ones((1, 2, 256, 256), dtype=torch.complex64)
    takes = {*meta["required"], *meta["optional"]}
    mask = torch.ones(256, 256)
    if meta["sampling"] == "partial_fourier":
        mask[:, :64] = 0  # one-sided, as the row demands
        mask = mask.T if params.get("pe_axis") == "h" else mask
    given = {"mask": mask, "maps": coils}
    return {"kspace": coils, **{k: v for k, v in given.items() if k in takes}}


def solver_data(
    x: torch.Tensor, meta: Mapping[str, Any], *, complex_series: bool = False
) -> torch.Tensor:
    """``x`` as the method's input domain: an image series for an image method, else
    linear k-space, interleaved or complex, or the coil images it gives. A ``complex_series``
    holds interleaved images of one combined coil."""
    domain = meta["input_domain"]
    if complex_series and domain == "kspace":
        raise ValueError(f"classical_recon: {meta['name']!r} reads k-space, not complex images.")
    if (domain != "image" or complex_series) and not x.is_complex():
        x = channel_stacked_to_complex(x.float())
    x = x.to(torch.complex64)
    if complex_series and domain == "coil_images":
        x = x.unsqueeze(-3)
    coupled = meta["coupled"]
    # The batch dim, the coupled axes, the coil dim of k-space, the plane.
    ndim = 3 + len(coupled) + (domain != "image")
    if coupled and x.ndim != ndim:
        raise ValueError(
            f"classical_recon: {meta['name']!r} solves {coupled} together and needs that axis "
            f"as its own dim of a {ndim}-D input; got {tuple(x.shape)}."
        )
    return ifft2c(x) if domain == "coil_images" and not complex_series else x


def measured_mask(data: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``mask`` without the lines the scan never acquired (zero in the input, not measured),
    and the ``[B, H, W]`` acquired bins."""
    bins = acquirable_bins(data)
    # An all-zero item keeps its mask, so its solve ends as no_signal and does not raise.
    keep = bins | ~bins.flatten(1).any(1)[:, None, None]
    return mask * keep.reshape(len(bins), *[1] * (mask.ndim - 3), *bins.shape[-2:]), bins


def sampled_bins(kspace: torch.Tensor) -> torch.Tensor:
    """``[..., H, W]``: 1 where some coil of ``kspace (..., C, H, W)`` holds a value."""
    return (kspace.abs().sum(-3) > 0).to(torch.float32)


def grid_multiple(params: Mapping[str, Any]) -> int:
    """What the plane's sides must be divisible by: ``2^levels`` for a wavelet of ``levels``."""
    return 2 ** int(params.get("levels") or 0)


def _widened(side: slice, full: int, multiple: int) -> slice:
    """``side`` grown about its middle to a multiple, inside ``full``."""
    lines = side.stop - side.start
    size = -(-lines // multiple) * multiple
    if size > full:
        raise ValueError(
            f"classical_recon: the acquired window of {lines} lines does not fit "
            f"a multiple of {multiple} (2^levels) within {full}: lower solver_params.levels."
        )
    start = side.start - (size - lines) // 2
    start = min(max(start, 0), full - size)
    return slice(start, start + size)


def solve_in_windows(
    reconstruct: Callable[..., Any],
    data: torch.Tensor,
    mask: torch.Tensor,
    windows: list[tuple[slice, slice]],
    multiple: int = 1,
) -> torch.Tensor:
    """k-space solved inside each item's acquired window, zero outside it. Items that share a
    window are one solve; a k-space method takes no maps or arrays. A window whose sides are no
    ``multiple`` is solved with unmeasured lines beside it, which are dropped again."""
    groups: dict[tuple[int, int, int, int], list[int]] = {}
    for i, (rows, cols) in enumerate(windows):
        groups.setdefault((rows.start, rows.stop, cols.start, cols.stop), []).append(i)
    full = (0, data.shape[-2], 0, data.shape[-1])
    if list(groups) == [full]:
        return reconstruct(data, mask=mask).outputs["kspace"]
    out = data.new_zeros(data.shape)
    for (top, bottom, left, right), items in groups.items():
        window = (slice(top, bottom), slice(left, right))
        sides = zip(window, data.shape[-2:], strict=True)
        wide = tuple(_widened(side, full, multiple) for side, full in sides)
        box = (..., *wide)
        at: slice | list[int] = slice(None) if len(groups) == 1 else items
        solved = reconstruct(data[box][at], mask=mask[box][at]).outputs["kspace"]
        inner = tuple(
            slice(w.start - s.start, w.stop - s.start) for w, s in zip(window, wide, strict=True)
        )
        out[(at, ..., *window)] = solved[(..., *inner)]
    return out
