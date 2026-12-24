"""Validation on the cohort's levels through an adapter's own reverse process, cohort-keyed.

Module functions of the strategy (``host``) rather than a mixin, so the strategy class stays
the one owner of its attributes. For every level the measurement is the input's k-space under
that level's mask, the adapter reconstructs it, and the reconstruction and the zero-filled
measurement are scored against the target under the cohort's ``val_<m>_<R>x`` keys, with one
fingerprinted cascade row per level.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch

from spectramr.core.cascading_validation import build_cascade_row
from spectramr.core.validation_fingerprint import input_checksum
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.training.utils.metric_data_range import physical_unit_data_range
from spectramr_baselines._batch_rows import row_contrasts, row_identities
from spectramr_baselines._cohort_seam import stamp_cohort_means, zf_baseline_metrics
from spectramr_baselines._normalization import to_complex, to_real_stack

__all__ = ["line_dim", "validate"]


def validate(
    host: Any,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    batch_data: Any,
    batch_index: int | None,
) -> dict[str, float]:
    """The flat ``val_*`` metrics of one batch; rows are appended to ``host._last_cascade_rows``."""
    device = getattr(host, "device", target_batch.device)
    input_img = host._ensure_image_domain_target(input_batch.to(device, non_blocking=True))
    target_img = host._ensure_image_domain_target(target_batch.to(device, non_blocking=True))
    kspace = fft2c(to_complex(input_img))
    rows_n = kspace.shape[0]
    ids = row_identities(batch_data, rows_n, batch_index)
    contrasts = row_contrasts(batch_data, rows_n)
    ladder = host.scoring_ladder
    acquired = (
        None
        if ladder is None
        else ladder.acquired(kspace, batch_data, ids=ids, contrasts=contrasts)
    )
    flat: dict[str, float] = {}
    rows: list[dict[str, Any]] = []
    kept: dict[int | float, list[int]] = {}
    host._validation_data_range = None
    for level in host.validation_levels:
        mask, timestep, realised = level_mask(host, kspace, acquired, level)
        level_metrics = score_level(
            host, input_img, target_img, kspace, mask, level, batch_data, ids
        )
        flat.update({f"{k}_{level}x": v for k, v in level_metrics.items()})
        rows.append(
            build_cascade_row(
                acceleration_level=level,
                heldout=False,
                timestep=timestep,
                metrics=level_metrics,
                acceleration_realized=realised,
                input_fingerprint=input_checksum(kspace * mask, mask),
            )
        )
        if not host._ladder_lines_logged:
            kept[level] = kept_lines(host, mask)
    if not host._ladder_lines_logged:
        log_lines_once(host, acquired, kept, contrasts, ids)
    host._last_cascade_rows.extend(rows)
    bases = sorted({k.removeprefix("val_") for k in rows[0] if k.startswith("val_")})
    stamp_cohort_means(flat, list(host.validation_levels), bases)
    return flat


def level_mask(
    host: Any, kspace: torch.Tensor, acquired: torch.Tensor | None, level: int | float
) -> tuple[torch.Tensor, float | None, float]:
    """``(mask [B,1,H,W], cohort timestep or None, realised R)`` for one level.

    On the cohort ladder the realised R is the schedule's; on an adapter's own ladder it is
    grid lines over kept lines of the adapter's mask.
    """
    ladder = host.scoring_ladder
    if ladder is None:
        own = host._adapter().validation_mask(level, tuple(kspace.shape), kspace.device)
        mask = own.to(kspace.device).expand(kspace.shape[0], 1, -1, -1)
        kept = kept_lines(host, mask[:1])[0]
        lines = kspace.shape[-1 if line_dim(host) == -1 else -2]
        return mask, None, lines / kept
    rung = ladder.rungs[ladder.levels.index(level)]
    timesteps = torch.full((kspace.shape[0],), int(rung.timestep), dtype=torch.long)
    return ladder.masks(kspace, acquired, timesteps), rung.timestep, rung.realized


def line_dim(host: Any) -> int:
    """The plane axis lines index: the cohort ladder's, else ``data.acquisition``'s, else -1."""
    if host.scoring_ladder is not None:
        return int(host.scoring_ladder.process.line_dim)
    acquisition = getattr(getattr(host.config, "data", None), "acquisition", None)
    return -1 if acquisition is None else int(acquisition.phase_encode_axis)


def kept_lines(host: Any, mask: torch.Tensor) -> list[int]:
    """Lines each sample's mask keeps (one host read; logged once)."""
    across = (1, -2) if line_dim(host) == -1 else (1, -1)
    return mask.amax(dim=across).sum(-1).long().tolist()


def score_level(
    host: Any,
    input_img: torch.Tensor,
    target_img: torch.Tensor,
    kspace: torch.Tensor,
    mask: torch.Tensor,
    level: int | float,
    batch_data: Any,
    ids: list[str],
) -> dict[str, float]:
    """Reconstruct one level and score it beside its zero-filled measurement, ``val_``-keyed."""
    val_config = getattr(getattr(host, "config", None), "validation", None)
    computer = host.validation_metrics_computer
    output = host._run_reverse_process(
        host._adapter(),
        input_img,
        target_img,
        batch_data,
        mask=mask,
        acceleration=level,
        slice_keys=ids,
    ).to(target_img.device)
    views = host._metric_transform_views(output, target_img, val_config)
    if host._validation_data_range is None:
        # Raw-unit pair: scored with the cohort validation's per-batch peak.
        host._validation_data_range = physical_unit_data_range(views.target).item()
    data_range = host._validation_data_range
    scores = views.compute(computer, data_range=data_range)
    metrics = {f"val_{k}": v for k, v in scores.items()}
    zf = to_real_stack(ifft2c(kspace * mask))
    zf_scores = host._metric_transform_views(zf, target_img, val_config).compute(
        computer, data_range=data_range, only=zf_baseline_metrics()
    )
    for k, v in zf_scores.items():
        metrics[f"val_zf_{k}"] = v
        if k in scores:
            metrics[f"val_zf_delta_{k}"] = scores[k] - v
    if level == host.validation_levels[len(host.validation_levels) // 2]:
        # The image logger shows the middle level, as the cohort's 8x snapshot.
        host._last_visual_pred = views.pred.detach()
        host._last_visual_target = views.target.detach()
    return metrics


def _by_contrast(values: list[int], contrasts: list[str] | None) -> dict[str, list[int]]:
    labels = contrasts or ["all"] * len(values)
    out: dict[str, Counter[int]] = {}
    for label, value in zip(labels, values, strict=True):
        out.setdefault(label, Counter())[value] += 1
    return {label: sorted(c) for label, c in out.items()}


def log_lines_once(
    host: Any,
    acquired: torch.Tensor | None,
    kept: dict[int | float, list[int]],
    contrasts: list[str] | None,
    ids: list[str],
) -> None:
    """Log rows, acquired lines and kept lines per level, per contrast, on the first batch only."""
    host._ladder_lines_logged = True
    counts = "full grid" if acquired is None else _by_contrast(acquired.sum(-1).tolist(), contrasts)
    per_level = {level: _by_contrast(k, contrasts) for level, k in kept.items()}
    host._log_info(
        f"[upstream-process] first validation batch: {len(ids)} rows ({ids[0]} .. {ids[-1]}); "
        f"acquired lines per contrast {counts}; lines kept per level and "
        f"contrast (first batch) {per_level}"
    )
