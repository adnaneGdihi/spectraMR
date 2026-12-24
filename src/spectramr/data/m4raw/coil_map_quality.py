r"""The ESPIRiT eigenvalue map stored beside M4Raw coil maps, and its per-slice summary.

ESPIRiT keeps a pixel only where the leading eigenvalue :math:`\lambda_1` of
its calibration Gram matrix clears ``eigen_threshold``; below it the soft-SENSE
weight clamps to zero and the map has a hole. A hole inside the body (the acs20
T1 hole that floored the SSL arms) is invisible in the maps alone, so the
precompute stores :math:`\lambda_1` as ``(S, H, W)`` float32 under
:data:`EIGENVALUE_KEY` and a per-slice ``map_hole_fraction`` in the file's
``meta``, which :func:`~spectramr.data.m4raw.coil_maps.read_map_meta`
serves without materialising any tensor. :func:`write_quality_csv` flattens
every file's meta into ``<store>/map_quality.csv`` (one row per slice) for
dashboards; the meta stays the source of truth and the CSV is rebuilt from it.

Additive to format version 1: a file written before this module carries
neither, reads back as absent (``None``), and is never back-filled by guessing.
A file that carries one half of the pair and not the other raises.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from spectramr.data.m4raw.coil_maps import (
    DEFAULT_RECIPE,
    check_map_meta,
    estimate_group_calibration,
    read_map_meta,
    save_coil_maps,
)
from spectramr.data.readers.pt_dict import read_pt_dict
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.shared.utils.safe_io import atomic_publish

__all__ = [
    "BODY_MASK",
    "EIGENVALUE_KEY",
    "EIGENVALUE_META_KEY",
    "QUALITY_COLUMNS",
    "QUALITY_CSV",
    "body_mask",
    "check_eigenvalue_pair",
    "eigenvalue_meta",
    "estimate_group_maps_with_eigenvalue",
    "load_leading_eigenvalue",
    "map_hole_fraction",
    "save_coil_maps_with_eigenvalue",
    "write_quality_csv",
]

#: Payload key of the ``(S, H, W)`` float32 leading-eigenvalue map.
EIGENVALUE_KEY = "leading_eigenvalue"
#: ``meta`` flag saying the payload carries :data:`EIGENVALUE_KEY`.
EIGENVALUE_META_KEY = "has_leading_eigenvalue"
#: How the body mask is drawn, stamped in ``meta`` because it defines the number.
BODY_MASK = "otsu_rss_256"
_BINS = 256
#: File name of the store-level summary :func:`write_quality_csv` rebuilds.
QUALITY_CSV = "map_quality.csv"
QUALITY_COLUMNS: tuple[str, ...] = (
    "patient",
    "contrast",
    "file",
    "slice",
    "has_leading_eigenvalue",
    "map_hole_fraction",
    "eigen_threshold",
    "acs_size",
    "kernel_size",
    "recipe",
    "hole_body_mask",
)


def body_mask(rss: torch.Tensor) -> torch.Tensor:
    """``(S, H, W)`` bool: per-slice Otsu threshold on the coil-RSS magnitude.

    A fixed fraction of the slice maximum admits the low-field noise floor as
    body (on a 4-coil phantom at M4Raw-like SNR, 10% of the max took 60% of the
    background), and its low-eigenvalue pixels then read as holes.
    """
    peak = rss.flatten(1).amax(dim=1)
    scaled = rss.flatten(1) / peak.clamp(min=torch.finfo(rss.dtype).tiny).unsqueeze(1)
    bins = (scaled * (_BINS - 1)).long().clamp_(0, _BINS - 1)
    counts = torch.zeros(rss.shape[0], _BINS, dtype=torch.float64, device=rss.device)
    counts.scatter_add_(1, bins, torch.ones_like(bins, dtype=torch.float64))
    levels = torch.arange(_BINS, dtype=torch.float64, device=rss.device)
    w0 = counts.cumsum(1)
    m0 = (counts * levels).cumsum(1)
    total, sum_total = w0[:, -1:], m0[:, -1:]
    w1 = total - w0
    between = (sum_total * w0 / total - m0).pow(2) * total / (w0 * w1).clamp(min=1.0)
    threshold = between.argmax(dim=1)  # (S,) bin index; body is strictly above it
    body = bins > threshold.unsqueeze(1)
    return (body & (peak > 0).unsqueeze(1)).view_as(rss)


def map_hole_fraction(
    leading_eigenvalue: torch.Tensor, slices: torch.Tensor, eigen_threshold: float
) -> list[float | None]:
    """Per slice, the fraction of in-body pixels whose map ESPIRiT zeroed.

    Args:
        leading_eigenvalue: ``(S, H, W)`` real :math:`\\lambda_1`.
        slices: ``(S, C, H, W)`` complex k-space ESPIRiT calibrated on; the body
            mask is :func:`body_mask` of its coil-RSS image.
        eigen_threshold: the threshold the maps were cut at.

    Returns:
        One entry per slice; ``None`` where the slice has no body pixel, since
        0.0 would read as "no hole".
    """
    if leading_eigenvalue.shape != slices.shape[:1] + slices.shape[2:]:
        raise ValueError(
            f"eigenvalue map {tuple(leading_eigenvalue.shape)} does not match k-space "
            f"{tuple(slices.shape)} on (S, H, W)."
        )
    rss = ifft2c(slices).abs().pow(2).sum(dim=1).sqrt()  # (S, H, W)
    body = body_mask(rss)
    holes = body & (leading_eigenvalue.to(rss.device) < eigen_threshold)
    body_count = body.flatten(1).sum(dim=1)
    fraction = holes.flatten(1).sum(dim=1).double() / body_count.clamp(min=1).double()
    return [
        float(f) if int(n) > 0 else None
        for f, n in zip(fraction.cpu().tolist(), body_count.cpu().tolist(), strict=True)
    ]


def eigenvalue_meta(
    leading_eigenvalue: torch.Tensor, slices: torch.Tensor, eigen_threshold: float
) -> dict[str, Any]:
    """The ``meta`` entries a file carrying :data:`EIGENVALUE_KEY` must have."""
    return {
        EIGENVALUE_META_KEY: True,
        "hole_body_mask": BODY_MASK,
        "map_hole_fraction": map_hole_fraction(leading_eigenvalue, slices, eigen_threshold),
    }


def estimate_group_maps_with_eigenvalue(
    kspace_reps: Sequence[torch.Tensor],
    calibration: dict[str, Any],
    recipe: str = DEFAULT_RECIPE,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """``estimate_group_maps`` plus the ``(S, H, W)`` float32 eigenvalue map and its meta.

    The precompute's path; the loader's ``estimate`` fallback stays on the
    cheaper bare call, which never builds the eigenbasis.
    """
    result, slices, meta = estimate_group_calibration(
        kspace_reps, calibration, recipe, keep_eigenvalue=True
    )
    if result.leading_eigenvalue is None:  # pragma: no cover - keep_eigenvalue=True sets it
        raise RuntimeError("calibrate_scan(keep_eigenvalue=True) returned no eigenvalue map.")
    eigenvalue = result.leading_eigenvalue.to(torch.float32)
    meta.update(eigenvalue_meta(eigenvalue, slices, float(calibration["eigen_threshold"])))
    return result.maps.to(torch.complex64), eigenvalue, meta


def save_coil_maps_with_eigenvalue(
    path: str | Path, maps: torch.Tensor, leading_eigenvalue: torch.Tensor, meta: dict[str, Any]
) -> Path:
    """``save_coil_maps`` with the ``(S, H, W)`` float32 map under :data:`EIGENVALUE_KEY`."""
    extra = {EIGENVALUE_KEY: leading_eigenvalue.to(torch.float32)}
    return save_coil_maps(path, maps, meta, extra=extra)


def check_eigenvalue_pair(path: str | Path, payload: dict[str, Any]) -> torch.Tensor | None:
    """The stored eigenvalue tensor, ``None`` when the file predates it; raises on half a pair."""
    meta = payload.get("meta") or {}
    flagged = bool(meta.get(EIGENVALUE_META_KEY, False))
    tensor = payload.get(EIGENVALUE_KEY)
    if flagged != (tensor is not None):
        raise ValueError(
            f"{path}: meta {EIGENVALUE_META_KEY}={flagged} but the payload "
            f"{'lacks' if flagged else 'carries'} {EIGENVALUE_KEY!r}; the file is inconsistent."
        )
    if tensor is None:
        return None
    maps = payload.get("maps")
    expect = (maps.shape[0], maps.shape[2], maps.shape[3]) if maps is not None else None
    if (
        not isinstance(tensor, torch.Tensor)
        or torch.is_complex(tensor)
        or tuple(tensor.shape) != expect
    ):
        raise ValueError(
            f"{path}: {EIGENVALUE_KEY!r} is not a real tensor of the maps' (S, H, W) {expect}."
        )
    return tensor


def load_leading_eigenvalue(
    path: str | Path,
    *,
    calibration: dict[str, Any],
    recipe: str = DEFAULT_RECIPE,
    slice_index: int | None = None,
) -> torch.Tensor | None:
    """``(S, H, W)`` (or ``(1, H, W)`` with ``slice_index``) float32, or ``None`` if absent.

    Validated by ``check_map_meta`` like the maps: lambda_1 is read against
    ``eigen_threshold``, so a file from another calibration or recipe raises
    ``CoilMapMismatchError``. Memory-mapped and copied out, as ``load_coil_maps``
    does, so one slice never keeps the whole volume's storage alive.
    """
    payload = read_pt_dict(path)
    check_map_meta(path, payload.get("meta") or {}, calibration=calibration, recipe=recipe)
    tensor = check_eigenvalue_pair(path, payload)
    if tensor is None:
        return None
    if slice_index is not None:
        if not 0 <= slice_index < tensor.shape[0]:
            raise ValueError(
                f"{path}: slice {slice_index} is outside the {tensor.shape[0]} slices on file."
            )
        tensor = tensor[slice_index : slice_index + 1]
    return tensor.clone()


def _quality_rows(path: Path) -> list[dict[str, Any]]:
    """One row per slice of one store file, from its meta alone."""
    meta = read_map_meta(path)
    patient, _, contrast = str(meta.get("file_id", path.stem)).rpartition("_")
    flagged = bool(meta.get(EIGENVALUE_META_KEY, False))
    fractions = list(meta.get("map_hole_fraction") or []) if flagged else []
    n_slices = int((meta.get("shape") or [len(fractions)])[0])
    if flagged and len(fractions) != n_slices:
        raise ValueError(f"{path}: {len(fractions)} hole fractions for {n_slices} slices.")
    common = {
        "patient": patient,
        "contrast": contrast,
        "file": path.name,
        "has_leading_eigenvalue": str(flagged).lower(),
        "eigen_threshold": meta.get("eigen_threshold", ""),
        "acs_size": meta.get("acs_size", ""),
        "kernel_size": meta.get("kernel_size", ""),
        "recipe": meta.get("recipe", DEFAULT_RECIPE),  # absent = all_reps_mean, as check_map_meta
        "hole_body_mask": meta.get("hole_body_mask", ""),
    }
    return [
        {
            **common,
            "slice": i,
            "map_hole_fraction": "" if not flagged or fractions[i] is None else fractions[i],
        }
        for i in range(n_slices)
    ]


def write_quality_csv(root: str | Path) -> Path:
    """Rebuild ``<root>/map_quality.csv`` from the meta of every ``*.pt`` file under ``root``.

    Every file is listed, so a resumed or mixed store yields a complete table:
    a file without the eigenvalue map has ``has_leading_eigenvalue=false`` and an
    empty ``map_hole_fraction``, as does a slice with no body pixel.
    """
    store = Path(root)
    rows = [row for path in sorted(store.glob("*.pt")) for row in _quality_rows(path)]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=QUALITY_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    target = store / QUALITY_CSV
    atomic_publish(target, lambda tmp: Path(tmp).write_text(buffer.getvalue()))
    return target
