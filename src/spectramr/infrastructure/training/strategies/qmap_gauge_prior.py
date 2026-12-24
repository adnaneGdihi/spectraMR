"""Gauge prior for tissue maps fitted with a per-image gain (``calibrated_qmap.gain_ratio_prior``).

From weighted contrasts with an unknown gain per image, (rho, T1, T2) leave exactly two
directions free: the T2/T1 and FLAIR/T1 gain ratios (``gi_scbd_rank_gate``). The series-gain
gate (#2614) measured those ratios per subject on M4Raw and found stable medians but a
per-subject spread, so fixing them was rejected. This module turns the measurement into a
soft prior instead: each image's implied log ratio pays its squared z-score against the
measured median and spread. The gauge is closed by data, with the uncertainty the data has.

Expected block, values from the gate's train split::

    gain_ratio_prior:
      weight: 1.0
      T2: {median: 4.2, std_log: 0.16}
      FLAIR: {median: 0.51, std_log: 0.29}
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from spectramr.config.schemas.training.calibrated_qmap import GainRatioPriorSchema

_RATIO_SERIES = ("T2", "FLAIR")  # each relative to T1, series 0


class GainRatioPrior(NamedTuple):
    weight: float
    log_median: torch.Tensor  # (2,) log of T2/T1 and FLAIR/T1
    std_log: torch.Tensor  # (2,)


def gain_ratio_prior(block: GainRatioPriorSchema | None) -> GainRatioPrior | None:
    """The validated block as tensors; ``None`` when the arm declares none."""
    if block is None:
        return None
    ratios = [getattr(block, s) for s in _RATIO_SERIES]
    log_median = torch.tensor([r.median for r in ratios]).log()
    return GainRatioPrior(float(block.weight), log_median, torch.tensor([r.std_log for r in ratios]))


def projected_gains(
    renders: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    masks: Sequence[torch.Tensor],
) -> torch.Tensor:
    """``(B, 3)`` least-squares gain of each series per image, differentiable in the renders."""
    out = []
    for r, y, m in zip(renders, targets, masks, strict=True):
        w = m.to(r.dtype)
        num = (r * y * w).flatten(1).sum(1)
        out.append(num / (r * r * w).flatten(1).sum(1).clamp_min(1e-12))
    return torch.stack(out, dim=1)


def prior_predicted_gains(
    fitted: torch.Tensor, available: torch.Tensor, prior: GainRatioPrior
) -> torch.Tensor:
    """``(B, 3)`` gains predicted from the AVAILABLE series' fits and the median ratios.

    Each available series gives an estimate of the T1 gain (its fit divided by its median
    ratio); their geometric mean, times a series' median ratio, predicts that series. A
    held-out series' own fit is never read, so its prediction cannot see its target.
    """
    log_mu = torch.cat([torch.zeros(1), prior.log_median]).to(fitted)  # T1 ratio is 1
    w = available.to(fitted)
    if (w.sum(1) < 1).any():
        raise ValueError("every sample needs at least one available series to predict from")
    log_t1 = ((fitted.clamp_min(1e-12).log() - log_mu) * w).sum(1, keepdim=True) / w.sum(
        1, keepdim=True
    )
    return (log_t1 + log_mu).exp()


def gain_ratio_penalty(
    renders: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    masks: Sequence[torch.Tensor],
    prior: GainRatioPrior,
) -> torch.Tensor:
    """``weight * mean_images sum_ratios ((log ratio - log median) / std_log)^2``."""
    return gain_ratio_penalty_from_gains(projected_gains(renders, targets, masks), prior)


def gain_ratio_penalty_from_gains(gains: torch.Tensor, prior: GainRatioPrior) -> torch.Tensor:
    """The penalty on ``(B, 3)`` gains fitted elsewhere (the repetition split's input fit)."""
    g = gains.clamp_min(1e-12)
    log_ratio = torch.log(g[:, 1:]) - torch.log(g[:, :1])
    z = (log_ratio - prior.log_median.to(g)) / prior.std_log.to(g)
    return prior.weight * z.pow(2).sum(1).mean()
