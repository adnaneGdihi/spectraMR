"""Metrics over part of the grid: a coil support, or the voxels a fit and its reference share.

First the ``eval_keep_reference: full`` rows.

A full-coil-reference row is scored only where the kept coils' coverage reaches the floor.
Zeroing both images outside that support and handing them to the ordinary computer would
divide the error by the whole grid: MSE and PSNR would improve, and SSIM would gain matching
zero windows, by an amount that grows as coils are dropped, so rows with different kept
coils would not be comparable. Here every metric is normalised over the support itself:

* ``mse`` = sum over the support of ``(|p| - |t|)^2`` / its pixel count, per sample;
* ``nmse`` = the same sum / sum over the support of ``|t|^2``;
* ``psnr`` = ``10 log10(data_range^2 / mse)``, with the caller's ``data_range`` (the rule
  the ordinary pass uses);
* ``ssim`` = the Gaussian SSIM map (11 x 11, sigma 1.5, K1 = 0.01, K2 = 0.03), averaged
  over the support eroded by the window radius, so no window reads the zeroed outside.

Each is a per-sample value averaged over the batch. Configured image metrics outside
:data:`SUPPORT_EXACT_METRICS` have no support-normalised form and are not scored on these
rows; :data:`SUPPORT_RECORD` states this in provenance.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from spectramr.core.metrics.sample_scores import KnownSampleMean

__all__ = [
    "FAILED_SHARE",
    "FIT_COUNTS",
    "POINTWISE_LOSSES",
    "POINTWISE_METRICS",
    "REFERENCE_VOXELS",
    "SUPPORT_EXACT_METRICS",
    "SUPPORT_RECORD",
    "SupportScorer",
    "SupportViews",
    "ValidVoxelViews",
    "known_sample_means",
    "support_metrics",
]

#: The image metrics a full-coil-reference row scores, each normalised over the support.
SUPPORT_EXACT_METRICS: tuple[str, ...] = ("mse", "nmse", "psnr", "ssim")
SUPPORT_RECORD = (
    "support-normalised over the kept support: "
    + ", ".join(SUPPORT_EXACT_METRICS)
    + "; other configured image metrics are not scored on full-reference rows"
)
#: Registry metrics that read voxels one by one, so they are defined on any subset of them.
POINTWISE_METRICS: frozenset[str] = frozenset(
    {
        "abs_bland_altman_bias",
        "adc_mae",
        "bland_altman_bias",
        "mae",
        "mse",
        "nmse",
        "psnr",
        "rmse",
    }
)
#: Declared losses with the same property.
POINTWISE_LOSSES: frozenset[str] = frozenset({"l1", "l2"})
#: The share of the reference's voxels the fit failed on, recorded beside the scores.
FAILED_SHARE = "failed_voxel_share"
#: How many voxels hold a reference: the denominator of that share.
REFERENCE_VOXELS = "reference_voxels_per_item"
#: What describes a fit's pass rather than its error.
FIT_COUNTS: tuple[str, ...] = (FAILED_SHARE, REFERENCE_VOXELS)
_WINDOW, _SIGMA, _K1, _K2 = 11, 1.5, 0.01, 0.03


def _gaussian_window(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = torch.arange(_WINDOW, device=device, dtype=dtype) - (_WINDOW - 1) / 2
    g = torch.exp(-(x**2) / (2 * _SIGMA**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, _WINDOW, _WINDOW)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-sample mean of ``x`` over ``mask`` (``[N, 1, H, W]``); NaN on an empty mask."""
    count = mask.flatten(1).sum(dim=1)
    total = (x * mask).flatten(1).sum(dim=1)
    return torch.where(count > 0, total / count.clamp_min(1), torch.full_like(total, float("nan")))


def _ssim_map(p: torch.Tensor, t: torch.Tensor, data_range: float) -> torch.Tensor:
    w = _gaussian_window(p.device, p.dtype)
    pad = _WINDOW // 2
    mu_p, mu_t = F.conv2d(p, w, padding=pad), F.conv2d(t, w, padding=pad)
    s_pp = F.conv2d(p * p, w, padding=pad) - mu_p**2
    s_tt = F.conv2d(t * t, w, padding=pad) - mu_t**2
    s_pt = F.conv2d(p * t, w, padding=pad) - mu_p * mu_t
    c1, c2 = (_K1 * data_range) ** 2, (_K2 * data_range) ** 2
    return ((2 * mu_p * mu_t + c1) * (2 * s_pt + c2)) / (
        (mu_p**2 + mu_t**2 + c1) * (s_pp + s_tt + c2)
    )


def support_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    support: torch.Tensor,
    *,
    data_range: float,
    names: Collection[str],
) -> dict[str, float]:
    """The ``names`` of :data:`SUPPORT_EXACT_METRICS` for magnitude ``[N, 1, H, W]`` images.

    One host transfer for the whole set.
    """
    mask = support.to(pred.dtype)
    p, t = pred.abs().to(mask.dtype), target.abs().to(mask.dtype)
    sq = (p - t) ** 2
    out: dict[str, torch.Tensor] = {}
    mse = _masked_mean(sq, mask)
    if "mse" in names:
        out["mse"] = mse
    if "nmse" in names:
        out["nmse"] = (sq * mask).flatten(1).sum(1) / (t * t * mask).flatten(1).sum(1).clamp_min(
            torch.finfo(mask.dtype).tiny
        )
    if "psnr" in names:
        out["psnr"] = 10 * torch.log10(float(data_range) ** 2 / mse)
    if "ssim" in names:
        # A window centred within the radius of the boundary reads the zeroed outside.
        eroded = 1 - F.max_pool2d(1 - mask, _WINDOW, stride=1, padding=_WINDOW // 2)
        out["ssim"] = _masked_mean(_ssim_map(p, t, float(data_range)), eroded)
    keys = list(out)
    values = torch.stack([torch.nanmean(out[k]) for k in keys]).tolist() if keys else []
    return dict(zip(keys, values, strict=True))


@dataclass(frozen=True)
class SupportViews:
    """The full-reference metric views, scored over their support instead of the grid.

    Same attributes as :class:`~spectramr.infrastructure.training.utils.metric_views.MetricViews`
    plus ``support`` (``[N, 1, H, W]`` bool), so every caller of ``views.compute`` scores the
    support-normalised set.
    """

    pred: torch.Tensor
    target: torch.Tensor
    complex_pred: torch.Tensor | None
    complex_target: torch.Tensor | None
    support: torch.Tensor

    def compute(
        self,
        computer: Any,
        *,
        data_range: float,
        only: Collection[str] | None = None,
        **_: Any,
    ) -> dict[str, float]:
        """The configured names of :data:`SUPPORT_EXACT_METRICS` (intersected with ``only``).

        Raises:
            ValueError: when the arm configures none of them.
        """
        configured = set(computer.get_metric_names())
        names = [n for n in SUPPORT_EXACT_METRICS if n in configured]
        if not names:
            raise ValueError(
                "eval_keep_reference: full scores its image metrics normalised over the kept "
                f"support, which is defined for {list(SUPPORT_EXACT_METRICS)}; the arm "
                f"configures none of them ({sorted(configured)})."
            )
        if only is not None:
            names = [n for n in names if n in set(only)]
        return support_metrics(
            self.pred, self.target, self.support, data_range=data_range, names=names
        )


@dataclass(frozen=True)
class SupportScorer:
    """A computer-shaped ``compute(pred, target, ...)`` over ``support``, for the zero-filled pass."""

    computer: Any
    support: torch.Tensor

    def compute(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        *,
        data_range: float,
        only: Collection[str] | None = None,
        **_: Any,
    ) -> dict[str, float]:
        views = SupportViews(pred, target, None, None, self.support)
        return views.compute(self.computer, data_range=data_range, only=only)


@dataclass(frozen=True)
class ValidVoxelViews:
    """Fitted maps and their references, scored over the voxels finite in both.

    A voxelwise fit returns NaN where it failed, and a reference map is NaN where it holds no
    measurement. Every score comes with :data:`FAILED_SHARE`, the share of the reference's
    voxels the fit left out, so failing on the hard voxels cannot pass for a better fit, and
    with :data:`REFERENCE_VOXELS`. An item without a value carries no weight in the pass.
    """

    pred: torch.Tensor
    target: torch.Tensor
    complex_pair: None = None

    def _valid(self) -> torch.Tensor:
        if self.pred.shape != self.target.shape:
            raise ValueError(
                f"fitted maps {tuple(self.pred.shape)} and reference maps "
                f"{tuple(self.target.shape)} differ in shape."
            )
        return torch.isfinite(self.pred) & torch.isfinite(self.target)

    def valid_pairs(self) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
        """Per item its valid voxels as two ``[1, 1, 1, N]`` tensors; ``None`` when none is valid."""
        valid = self._valid()
        # Two host transfers for the batch: the counts per item and the length of the index.
        counts = valid.flatten(1).sum(1).tolist()
        index = valid.flatten().nonzero()[:, 0]
        pred, target = (x.flatten()[index].split(counts) for x in (self.pred, self.target))
        return [
            (p.view(1, 1, 1, -1), t.view(1, 1, 1, -1)) if count else None
            for p, t, count in zip(pred, target, counts, strict=True)
        ]

    def compute(
        self, computer: Any, *, only: Collection[str] | None = None, **kwargs: Any
    ) -> dict[str, float]:
        """The configured metrics per item over its valid voxels, averaged over the items.

        An item without a valid voxel scores NaN and leaves the mean and its weight.

        Raises:
            ValueError: when a configured metric reads neighbourhoods (SSIM, HFEN, ...).
        """
        names = [n for n in computer.get_metric_names() if only is None or n in set(only)]
        if spatial := sorted(set(names) - POINTWISE_METRICS):
            raise ValueError(
                f"{spatial} read neighbourhoods and are undefined on a map with failed voxels; "
                f"score a fit with metrics from {sorted(POINTWISE_METRICS)}."
            )
        pairs = self.valid_pairs()
        known = torch.isfinite(self.target).flatten(1).sum(1)
        scored = known.new_tensor([0 if pair is None else pair[0].numel() for pair in pairs])
        failed = 1.0 - scored / known  # 0/0 is NaN: nothing to grade
        rows = []
        for pair in pairs:
            scores = {} if pair is None else computer.compute(*pair, only=names, **kwargs)
            rows.append([float(scores.get(n, float("nan"))) for n in names])
        table = torch.tensor(rows, dtype=torch.float64, device=failed.device)
        table = torch.cat([table, failed.double()[:, None], known.double()[:, None]], dim=1)
        return known_sample_means([*names, *FIT_COUNTS], table)


def known_sample_means(names: list[str], table: torch.Tensor) -> dict[str, float]:
    """One :class:`KnownSampleMean` per column of ``table`` (``[items, names]``); one transfer."""
    means, counts = torch.stack([table.nanmean(0), (~table.isnan()).double().sum(0)]).tolist()
    return {
        name: KnownSampleMean.of(column, mean=mean, known=count)
        for name, mean, count, column in zip(names, means, counts, table.T, strict=True)
    }
