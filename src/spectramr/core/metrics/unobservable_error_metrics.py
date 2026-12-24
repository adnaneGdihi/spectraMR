r"""The registered unobservable-error metrics, over :func:`unobservable_fractions`.

* ``unobservable_error_fraction`` (lower) -- the Wiener share of the error energy the
  acquisition cannot correct at the scan's SNR.
* ``unobservable_white_fraction`` (lower) -- the same share for a white error.
* ``unobservable_valid_fraction`` (higher) -- the share of the batch's samples the two
  pooled values describe. A sample below ``LAMBDA_FLOOR``, with a non-positive-definite
  ``noise_cov`` or a zero target is left out; 0 says why a batch reads ``nan``.

All three read multi-coil k-space with ``mask``, ``coil_maps`` and ``noise_cov`` from the
:class:`MetricContext`. A call without one of them is a declared not-applicable
(``missing_measurement_context``, ``nan``): the contract of a context-free pass. The
validation seams build the context and raise when they cannot, and the fatal
``noise_covariance_supplied`` health check refuses an arm that would reach them without.

One solve serves all three (``batch_memo``): a later metric on the same unmodified tensors
reuses the result, and the memo never keeps a validation batch alive.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.coil_manifold import (
    as_complex_coils,
    coil_images,
    require_complex_maps,
    require_kspace_domain,
)
from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.outcome import MetricNotApplicableError, NotApplicableReason
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.unobservable_error import (
    unobservable_fractions,
    unobservable_output_fraction,
)

__all__ = [
    "UNOBSERVABLE_METRICS",
    "UnobservableErrorFraction",
    "UnobservableOutputFraction",
    "UnobservableValidFraction",
    "UnobservableWhiteFraction",
]

#: The registered names, for strategies that route their context (cold diffusion).
UNOBSERVABLE_METRICS: tuple[str, ...] = (
    "unobservable_error_fraction",
    "unobservable_white_fraction",
    "unobservable_valid_fraction",
    "unobservable_output_fraction",
)
_NEEDS = ("mask", "coil_maps", "noise_cov")


def _shared(metric: str, prediction: Tensor, target: Tensor | None, ctx: MetricContext) -> Any:
    if target is None:
        raise ValueError(f"{metric} needs the target: the error is prediction minus target.")
    require_kspace_domain(ctx.signal_domain, metric=metric)
    missing = [f for f in _NEEDS if getattr(ctx, f) is None]
    if missing:
        raise MetricNotApplicableError(
            metric,
            NotApplicableReason.MISSING_MEASUREMENT_CONTEXT,
            f"MetricContext {missing} absent; lambda is the scan's noise variance over the "
            "target's power, and there is no default.",
        )

    def solve() -> tuple[Tensor, ...]:
        pred = coil_images(prediction)
        true = coil_images(target, name="target")
        maps = require_complex_maps(ctx.coil_maps, pred, metric=metric)
        return unobservable_fractions(pred, true, maps, ctx.mask, ctx.noise_cov, ctx.acquirable)

    return memo(
        "unobservable_fractions",
        solve,
        prediction,
        target,
        ctx.coil_maps,
        ctx.mask,
        ctx.noise_cov,
        ctx.acquirable,
    )


class _Unobservable:
    index = 0
    metric_name = ""
    #: The final relative CG residual of the error system, ``[B]``, from the last call.
    last_relative_residual: Tensor | None = None

    @property
    def name(self) -> str:
        return self.metric_name

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: Any,
    ) -> Tensor:
        result = _shared(self.metric_name, prediction, target, resolve_context(context, kwargs))
        self.last_relative_residual = result[2]
        return result[self.index]


@register_metric(
    "unobservable_error_fraction", requires_reference=True, needs=_NEEDS, direction="lower"
)
class UnobservableErrorFraction(_Unobservable):
    """Share of the error energy the acquisition cannot correct at the scan's SNR (lower)."""

    index = 0
    metric_name = "unobservable_error_fraction"


@register_metric(
    "unobservable_white_fraction", requires_reference=True, needs=_NEEDS, direction="lower"
)
class UnobservableWhiteFraction(_Unobservable):
    """The same fraction for a white error: the acquisition's own blindness (lower)."""

    index = 1
    metric_name = "unobservable_white_fraction"


@register_metric(
    "unobservable_valid_fraction", requires_reference=True, needs=_NEEDS, direction="higher"
)
class UnobservableValidFraction(_Unobservable):
    """Share of the batch's samples the two pooled fractions describe (higher)."""

    index = 3
    metric_name = "unobservable_valid_fraction"


@register_metric(
    "unobservable_output_fraction",
    requires_reference=False,
    needs=("y_kspace", "mask", "coil_maps", "noise_cov"),
    direction="lower",
)
class UnobservableOutputFraction:
    """Null-space monitor (S4): share of the output's energy where the acquisition is blind (lower).

    No reference: lambda is anchored to the acquired power of ``y_kspace``. Pooled as the mean
    over the batch's valid samples; ``nan`` when none is valid. Cold-diffusion arms score it
    only when listed in ``metrics.compute``, at the cost of one CG solve per validation batch.
    """

    @property
    def name(self) -> str:
        return "unobservable_output_fraction"

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: Any,
    ) -> Tensor:
        ctx = resolve_context(context, kwargs)
        metric = self.name
        require_kspace_domain(ctx.signal_domain, metric=metric)
        missing = [f for f in ("y_kspace", *_NEEDS) if getattr(ctx, f) is None]
        if missing:
            raise MetricNotApplicableError(
                metric,
                NotApplicableReason.MISSING_MEASUREMENT_CONTEXT,
                f"MetricContext {missing} absent; lambda is the scan's noise variance over the "
                "acquired power, and there is no default.",
            )
        pred = coil_images(prediction)
        maps = require_complex_maps(ctx.coil_maps, pred, metric=metric)
        y = as_complex_coils(ctx.y_kspace, name="y_kspace")
        nu = unobservable_output_fraction(pred, y, ctx.mask, maps, ctx.noise_cov, ctx.acquirable)
        ok = torch.isfinite(nu)
        total = torch.where(ok, nu, torch.zeros_like(nu)).sum()
        return torch.where(
            ok.any(), total / ok.sum().clamp_min(1), torch.full_like(total, float("nan"))
        )
