r"""Rep-BV: bias, variance and NEX-equivalence of a reconstruction, from repetitions.

All four read multi-coil **k-space** and work on coil images
(:func:`~spectramr.core.metrics.coil_manifold.coil_images`); every energy is the
coil-summed squared magnitude per pixel, averaged over all pixels, so the four
share one unit and ``bias_squared`` is a plain difference.

``rep_variance``
    :math:`\tfrac12\,\overline{\lVert f(y)-e^{i\varphi}f(y')\rVert^2}` for two
    independent repetitions :math:`y, y'` of one slice. When :math:`f(y), f(y')`
    are i.i.d. given the anatomy, :math:`E\lVert f(y)-f(y')\rVert^2 =
    2E\lVert f(y)-Ef(y)\rVert^2`, so this is an unbiased estimate of the
    estimator variance. :math:`\varphi` removes the per-acquisition receiver
    phase (the dot-product angle, ``_average_reps``' convention) -- one real
    degree of freedom out of :math:`2CHW`.

``reference_noise_corrected_mse``
    :math:`\overline{\lVert f-e^{i\psi}t\rVert^2}-\widehat{\operatorname{tr}\Sigma_e}`.
    With :math:`t=x+e`, :math:`e` independent of :math:`f`,
    :math:`E\lVert f-t\rVert^2=\lVert f-x\rVert^2+\operatorname{tr}\Sigma_e`.
    The reference's noise is read off its own coil null space: :math:`P^{\perp}x=0`,
    so :math:`P^{\perp}t=P^{\perp}e`, and for **isotropic** :math:`\Sigma_e=\sigma^2I`
    :math:`E\lVert P^{\perp}e\rVert^2=(C-1)\sigma^2`, giving
    :math:`\operatorname{tr}\Sigma_e\approx\frac{C}{C-1}\,\overline{\lVert
    P^{\perp}t\rVert^2}` (support-weighted, as ``null_space_residual``). Thermal
    noise under an orthonormal FFT is spatially stationary, which is what lets
    the support estimate stand for every pixel. With the committed per-coil
    :math:`\Sigma` one would use :math:`\operatorname{tr}(P^{\perp}\Sigma P^{\perp})`
    in place of :math:`(C-1)\sigma^2`. :math:`\psi` removes the reference's
    receiver phase, which the n2n leave-one-out targets carry (up to 176 deg on
    M4Raw) and no reconstruction can infer.

``nex_equivalent``
    The input's own noise floor, :math:`\frac{C}{C-1}\overline{\lVert
    P^{\perp}y\rVert^2}`, over the corrected MSE: 1 for the identity, :math:`N` for
    an :math:`N`-repetition average. Needs a fully sampled input -- aliasing is
    not rank one and would read as noise.

``bias_squared``
    Corrected MSE minus ``rep_variance``, from :math:`E\lVert f-x\rVert^2=
    \lVert Ef-x\rVert^2+E\lVert f-Ef\rVert^2`.

``rep_cross_error``
    :math:`\overline{\operatorname{Re}\langle y_2-f,\;y_3-f\rangle}` for two repetitions
    the estimator did not read. With :math:`y_k=x+d_k+n_k` and the :math:`d_k+n_k`
    zero-mean and independent across repetitions, its expectation is
    :math:`\lVert f-x\rVert^2`: no noise level, no coil maps, and a repetition-specific
    discrepancy :math:`d_k` (motion, drift) drops out, where it stays in the corrected
    MSE at :math:`\lVert\bar d\rVert^2`. The difference of the two columns therefore
    estimates the reference's discrepancy energy. The third repetition is recovered as
    :math:`y_3=2t-y_2` from the leave-one-out reference :math:`t`, so the metric is
    **valid only when the reference is the mean of exactly two repetitions, one of
    them** ``alt_kspace`` (M4Raw groups of three); nothing in the batch can check this.

``rep_heldout_error``
    :math:`\overline{\lVert y_3-f\rVert^2}` against the third repetition alone (recovered
    as above, same validity limit). Its expectation is the error plus the noise of one
    repetition, a constant across arms, so differences between arms are error
    differences. It is the only column here that stays valid for an estimator that
    **read** ``alt_kspace`` (a kernel taken from the second repetition): that
    repetition's noise is then in the estimate, and in every reference containing it.

Every metric raises on a missing context field and returns a device scalar.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.coil_manifold import coil_images, require_complex_maps
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.rep_bv_ops import (
    align,
    energy,
    images,
    kspace_context,
    noise_trace,
    sample_mean,
)

__all__ = [
    "BiasSquared",
    "NexEquivalent",
    "ReferenceNoiseCorrectedMSE",
    "RepCrossError",
    "RepHeldoutError",
    "RepVariance",
]


def _rep_variance_samples(metric: str, prediction: Tensor, ctx: MetricContext) -> Tensor:
    """``[B]`` estimator variance per pixel of each slice."""

    def compute() -> Tensor:
        f = coil_images(prediction)
        g = images(ctx.pred_alt, field="pred_alt", metric=metric)
        if g.shape != f.shape:
            raise ValueError(
                f"{metric}: pred_alt {tuple(g.shape)} vs prediction {tuple(f.shape)}."
            )
        return 0.5 * energy(f - align(g, f)).mean(dim=(1, 2))

    return memo("rep_variance", compute, prediction, ctx.pred_alt)


def _rep_variance(metric: str, prediction: Tensor, ctx: MetricContext) -> Tensor:
    return _rep_variance_samples(metric, prediction, ctx).mean()


def _corrected_mse_samples(
    metric: str, prediction: Tensor, target: Tensor | None, ctx: MetricContext
) -> Tensor:
    """``[B]`` coil-image MSE of each slice minus its reference noise; ``nan`` without maps."""

    def compute() -> Tensor:
        f = coil_images(prediction)
        t = images(target, field="target", metric=metric)
        if t.shape != f.shape:
            raise ValueError(
                f"{metric}: target {tuple(t.shape)} vs prediction {tuple(f.shape)}."
            )
        maps = require_complex_maps(ctx.coil_maps, t, metric=metric)
        return energy(f - align(t, f)).mean(dim=(1, 2)) - noise_trace(t, maps, metric=metric)

    return memo("corrected_mse", compute, prediction, target, ctx.coil_maps)


def _corrected_mse(
    metric: str, prediction: Tensor, target: Tensor | None, ctx: MetricContext
) -> Tensor:
    return sample_mean(_corrected_mse_samples(metric, prediction, target, ctx))


def _unread_pair(
    metric: str, prediction: Tensor, target: Tensor | None, ctx: MetricContext
) -> tuple[Tensor, Tensor, Tensor]:
    """``(f, y2 - f, y3 - f)`` with ``y3 = 2t - y2`` and both repetitions aligned to ``f``."""
    f = coil_images(prediction)
    t = images(target, field="target", metric=metric)
    second = images(ctx.alt_kspace, field="alt_kspace", metric=metric)
    if t.shape != f.shape or second.shape != f.shape:
        raise ValueError(
            f"{metric}: target {tuple(t.shape)} and alt_kspace {tuple(second.shape)} must "
            f"match the prediction {tuple(f.shape)}."
        )
    third = 2.0 * t - second
    return f, align(second, f) - f, align(third, f) - f


def _cross_error(
    metric: str, prediction: Tensor, target: Tensor | None, ctx: MetricContext
) -> Tensor:
    _, u, v = _unread_pair(metric, prediction, target, ctx)
    return (u.real * v.real + u.imag * v.imag).sum(1).mean()


class _RepBVMetric:
    """Shared call shape: k-space prediction, optional reference, a context."""

    name = ""

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: Any,
    ) -> Tensor:
        return self.compute(prediction, target, kspace_context(self.name, context, kwargs))

    def compute(self, prediction: Tensor, target: Tensor | None, ctx: MetricContext) -> Tensor:
        raise NotImplementedError


@register_metric("rep_variance", requires_reference=False, needs=("pred_alt",), direction="lower")
class RepVariance(_RepBVMetric):
    """Estimator variance per pixel, from the model's outputs on two repetitions."""

    name = "rep_variance"

    def compute(self, prediction: Tensor, target: Tensor | None, ctx: MetricContext) -> Tensor:
        del target
        return _rep_variance(self.name, prediction, ctx)


@register_metric(
    "reference_noise_corrected_mse",
    requires_reference=True,
    needs=("coil_maps",),
    direction="lower",
)
class ReferenceNoiseCorrectedMSE(_RepBVMetric):
    """Coil-image MSE with the reference's own noise energy removed."""

    name = "reference_noise_corrected_mse"
    undefined_without_coil_support = True

    def compute(self, prediction: Tensor, target: Tensor | None, ctx: MetricContext) -> Tensor:
        return _corrected_mse(self.name, prediction, target, ctx)


@register_metric(
    "nex_equivalent",
    requires_reference=True,
    needs=("coil_maps", "y_kspace"),
    direction="higher",
)
class NexEquivalent(_RepBVMetric):
    """How many averaged repetitions the reconstruction's error is worth."""

    name = "nex_equivalent"
    undefined_without_coil_support = True

    def compute(self, prediction: Tensor, target: Tensor | None, ctx: MetricContext) -> Tensor:
        y = images(ctx.y_kspace, field="y_kspace", metric=self.name)
        maps = require_complex_maps(ctx.coil_maps, y, metric=self.name)
        floor = noise_trace(y, maps, metric=self.name)
        corrected = _corrected_mse_samples(self.name, prediction, target, ctx)
        # A corrected MSE at or below zero (noise estimate >= error) has no repetition count; NaN, not inf or negative.
        ratio = torch.where(corrected > 0, floor / corrected, torch.full_like(corrected, float("nan")))
        # Harmonic over slices: the pass averages this column on the reciprocal scale.
        return torch.reciprocal(sample_mean(torch.reciprocal(ratio)))


@register_metric(
    "bias_squared",
    requires_reference=True,
    needs=("coil_maps", "pred_alt"),
    direction="lower",
)
class BiasSquared(_RepBVMetric):
    """Squared bias per pixel: corrected MSE minus the repetition variance."""

    name = "bias_squared"
    undefined_without_coil_support = True

    def compute(self, prediction: Tensor, target: Tensor | None, ctx: MetricContext) -> Tensor:
        corrected = _corrected_mse_samples(self.name, prediction, target, ctx)
        return sample_mean(corrected - _rep_variance_samples(self.name, prediction, ctx))


@register_metric(
    "rep_cross_error", requires_reference=True, needs=("alt_kspace",), direction="lower"
)
class RepCrossError(_RepBVMetric):
    """Error per pixel from two unread repetitions, with no noise level or maps."""

    name = "rep_cross_error"

    def compute(self, prediction: Tensor, target: Tensor | None, ctx: MetricContext) -> Tensor:
        return _cross_error(self.name, prediction, target, ctx)


@register_metric(
    "rep_heldout_error", requires_reference=True, needs=("alt_kspace",), direction="lower"
)
class RepHeldoutError(_RepBVMetric):
    """Squared distance to the third repetition alone: error plus one repetition's noise."""

    name = "rep_heldout_error"

    def compute(self, prediction: Tensor, target: Tensor | None, ctx: MetricContext) -> Tensor:
        return energy(_unread_pair(self.name, prediction, target, ctx)[2]).mean()
