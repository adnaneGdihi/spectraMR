r"""How well a reconstructed BOLD series keeps the activation, against the true one.

A general linear model with the true regressors, a constant and a linear drift is fitted to each
voxel of the prediction. A regressor's coefficient over the constant is the relative signal change
:math:`TE\,\Delta R_2^*`, so it is compared with the true fall of R2* in 1/s. Conventions are those of
``temporal_metrics``: real series ``[B, T, H, W]``, time on axis 1, NaN where nothing can be scored.
The truth comes from a simulation; the ``MetricContext.bold_*`` fields carry it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from spectramr.config.schemas.enums import Regime
from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.registry import register_metric
from spectramr.core.native_extension import extension_submodule

__all__ = ["BOLD_FIELDS", "BoldActivationDice", "BoldAmplitudeError", "fit_glm"]

#: ``MetricContext`` field to the batch key that fills it.
BOLD_FIELDS: dict[str, str] = {
    "bold_design": "design",
    "bold_amplitude": "amplitude_per_s",
    "bold_activation": "activation",
    "bold_te_s": "te_s",
}
#: t value above which a voxel counts as active (one-sided p = 0.001 for many volumes).
T_THRESHOLD = 3.1
#: Voxels darker than this share of the brightest one are air.
_FOREGROUND = 0.1


def fit_glm(
    series: torch.Tensor, design: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(beta, t, constant)`` ``[B, K, H, W]``, ``[B, K, H, W]``, ``[B, H, W]`` of ``series``
    ``[B, T, H, W]`` on ``design`` ``[B, T, K]``, a constant and a linear drift, by the least-squares
    fit of ``spectramr_io.fmri``."""
    if series.is_complex() or series.ndim != 4 or design.shape[:2] != series.shape[:2]:
        raise ValueError(
            "a BOLD metric needs a real [B, T, H, W] series and a [B, T, K] design, got "
            f"{tuple(series.shape)} ({series.dtype}) and {tuple(design.shape)}"
        )
    b, t = series.shape[:2]
    k = design.shape[-1]
    if t <= k + 2:
        raise ValueError(f"a BOLD metric fits {k + 2} parameters and the series has {t} volumes")
    library = extension_submodule("the BOLD metrics", "fmri", ("fit_glm", "GLMFit"))
    drift = torch.linspace(-1.0, 1.0, t, dtype=torch.float64)
    ends = torch.stack([torch.ones_like(drift), drift], -1).expand(b, t, 2)
    designs = torch.cat([design.double().cpu(), ends], -1).numpy()
    betas, ts, constants = [], [], []
    for one, matrix in zip(series.movedim(1, -1), designs, strict=True):
        fit = library.fit_glm(one, matrix, noise="ols")
        # A series without noise would leave no variance; its rounding error is not a noise level.
        floor = (1e-6 * one.double().mean(-1)).square() + torch.finfo(torch.float64).tiny
        fit = replace(fit, sigma2=fit.sigma2.maximum(floor))
        rows = torch.eye(k + 2, dtype=torch.float64)[:k]
        ts.append(torch.stack([fit.statistic(row)[2] for row in rows]))
        betas.append(fit.beta[..., :k].movedim(-1, 0))
        constants.append(fit.beta[..., k])
    return torch.stack(betas), torch.stack(ts), torch.stack(constants)


def _fitted(
    series: torch.Tensor, design: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`fit_glm`, once for the metrics of one batch."""
    return memo("bold_glm", lambda: fit_glm(series, design), series, design)


def _context(name: str, context: MetricContext | None, kwargs: dict[str, Any]) -> Any:
    context = resolve_context(context, kwargs)
    context.require(name, *BOLD_FIELDS)
    return context


@register_metric(
    "bold_amplitude_error",
    direction="lower",
    needs=tuple(BOLD_FIELDS),
    workflows=frozenset({Regime.FUNCTIONAL}),
)
class BoldAmplitudeError:
    """``sum |fitted - true| / sum true`` of the fall of R2* over the truly active voxels and the
    conditions. 0: exact; 1: the activation is gone."""

    name = "bold_amplitude_error"
    higher_is_better = False

    def __call__(
        self, prediction: torch.Tensor, target: torch.Tensor | None = None,
        *, context: MetricContext | None = None, **kwargs: Any,
    ) -> torch.Tensor:  # fmt: skip
        del target
        truth = _context(self.name, context, kwargs)
        beta, _, constant = _fitted(prediction, truth.bold_design)
        lit = constant.abs().clamp_min(torch.finfo(torch.float32).tiny)[:, None]
        found = beta / lit / truth.bold_te_s.double().reshape(-1, 1, 1, 1)
        amplitude = truth.bold_amplitude.double()
        active = truth.bold_activation.double()
        # 0 / 0 is NaN: a batch without an active voxel is skipped.
        return ((found - amplitude).abs() * active).sum() / (amplitude * active).sum()


@register_metric(
    "bold_activation_dice",
    direction="higher",
    needs=tuple(BOLD_FIELDS),
    workflows=frozenset({Regime.FUNCTIONAL}),
)
class BoldActivationDice:
    """Dice overlap of the voxels whose t value exceeds ``T_THRESHOLD`` for some condition with the
    truly active ones. Active is a fall of R2*, a rise of the signal."""

    name = "bold_activation_dice"
    higher_is_better = True

    def __call__(
        self, prediction: torch.Tensor, target: torch.Tensor | None = None,
        *, context: MetricContext | None = None, **kwargs: Any,
    ) -> torch.Tensor:  # fmt: skip
        del target
        truth = _context(self.name, context, kwargs)
        _, t, constant = _fitted(prediction, truth.bold_design)
        tissue = constant > _FOREGROUND * constant.amax((-2, -1), keepdim=True)
        found = ((t.amax(1) > T_THRESHOLD) & tissue).double()
        active = truth.bold_activation[:, 0].double()
        some = torch.where(active.sum() > 0, 1.0, torch.nan)
        return 2 * (found * active).sum() / (found.sum() + active.sum()) * some
