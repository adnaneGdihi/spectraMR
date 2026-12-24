"""Hand the held-out test pass's k-space exporter the complex tensors one rung was scored on."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.metrics.coil_manifold import as_complex_coils
from spectramr.data.batch_types import align_scale_to_batch, read_batch_field
from spectramr.infrastructure.training.validation_rows import identifier_strings

__all__ = ["applied_transforms", "feed_kspace_exporter", "rung_tag"]


def rung_tag(level: float, *, heldout: bool) -> str:
    """The rung's directory name: ``R8``, ``R2.5``, ``heldout_R12``."""
    return f"{'heldout_' if heldout else ''}R{level:g}"


def applied_transforms(
    scale_source: str,
    denom_scale: torch.Tensor,
    batch_data: Any,
    *,
    decompressed: bool,
    unwhitened: bool,
) -> dict[str, Any]:
    """What scoring applied to this rung's tensors, read from the values it used.

    ``scale_source`` is ``none`` (normalization off, unit scale), ``batch_kspace_scale``,
    ``input_quantile_0.99``, or ``caller`` (the step's ``scale_factor``), which is resolved here
    against the batch's ``kspace_scale``: equal values name the batch, anything else the
    quantile fallback the step computed. One host sync, only while exporting.
    """
    if scale_source == "caller":
        published = read_batch_field(batch_data, "kspace_scale")
        same = published is not None and torch.allclose(
            align_scale_to_batch(
                published, denom_scale.shape[0], field="kspace_scale", device=denom_scale.device
            ).to(denom_scale.dtype),
            denom_scale,
        )
        scale_source = "batch_kspace_scale" if same else "input_quantile_0.99"
    return {
        "kspace_scale": scale_source,
        "log_decompressed": bool(decompressed),
        "unwhitened": bool(unwhitened),
    }


def _row_ids(batch_data: Any, rows: int) -> list[tuple[str, int]]:
    ids = identifier_strings(batch_data, rows)
    files, slices = ids["file_id"].split("|"), ids["slice_index"].split("|")
    if len(files) != rows or len(slices) != rows or "" in files or "" in slices:
        raise ValueError(
            f"validation.export_kspace needs a file_id and a slice_index per scored row; the "
            f"batch gave file_id={ids['file_id']!r}, slice_index={ids['slice_index']!r} for "
            f"{rows} row(s)."
        )
    return [(f, int(s)) for f, s in zip(files, slices, strict=True)]


def _mask_plane(mask: torch.Tensor | None, rows: int, height: int, width: int) -> torch.Tensor:
    """``(rows, H, W)`` bool: measured where any channel of the rung's mask is set."""
    if mask is None:
        raise ValueError("validation.export_kspace: the rung stashed no sampling mask.")
    m = mask.detach() != 0
    while m.ndim < 4:
        m = m.unsqueeze(1)
    m = torch.broadcast_to(m, (rows, *m.shape[1:-2], height, width))
    return m.reshape(rows, -1, height, width).any(dim=1)


def feed_kspace_exporter(
    exporter: Any,
    *,
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    batch_data: Any,
    rung: str,
    applied: dict[str, Any],
) -> None:
    """Add every row of one rung: complex coils on the model's grid, one host copy per tensor.

    ``prediction`` and ``target`` are the tensors the metrics grade (raw coils, physical units),
    as ``[B, 2C, H, W]`` real/imag interleaved or ``[B, C, H, W]`` complex. ``applied`` is
    :func:`applied_transforms` for this rung.
    """
    with torch.no_grad():
        pred = as_complex_coils(prediction, name="prediction").to(torch.complex64)
        ref = as_complex_coils(target, name="target").to(torch.complex64)
        if pred.shape != ref.shape:
            raise ValueError(
                f"validation.export_kspace: prediction {tuple(pred.shape)} and target "
                f"{tuple(ref.shape)} are not on one grid."
            )
        rows, _, height, width = pred.shape
        plane = _mask_plane(mask, rows, height, width)
        pred_np, ref_np, mask_np = (t.cpu().numpy() for t in (pred, ref, plane))
    for k, (file_id, slice_index) in enumerate(_row_ids(batch_data, rows)):
        exporter.add(rung, file_id, slice_index, pred_np[k], ref_np[k], mask_np[k], applied)
