r"""Wiener data consistency with a closed-form gain fit, on linear k-space.

A single-NEX input carries the full receiver noise while an NEX-averaged target
does not, so hard data consistency (``(1 - m) k_pred + m y``) writes that noise
back into every acquired bin. This layer blends instead, per bin, by how much
of the measured power is signal, after first matching the prediction's scale to
the measurement:

.. math::

    \alpha &= \operatorname{clip}\Bigl(\frac{\operatorname{Re}\langle M_c\hat k,\,M_c y\rangle}
              {\langle M_c\hat k,\,M_c\hat k\rangle + \epsilon},\ \alpha_{\min},\ \alpha_{\max}\Bigr), \\
    \hat S &= \max\bigl(\langle\overline{|y|^2}\rangle_{3\times3} - \kappa\,\sigma^2,\ 0\bigr),
              \quad \kappa = 1 + 2/\sqrt{n\,C}, \\
    w &= \frac{\hat S}{\hat S + \operatorname{softplus}(\beta)\,\sigma^2}, \\
    k_{\text{out}} &= (1 - M)\,\alpha\hat k + M\,\bigl(w\,y + (1 - w)\,\alpha\hat k\bigr).

:math:`M_c` is the measured support inside the central disc, where the signal
dominates the noise, so the least-squares gain is not biased by noise power.
:math:`\alpha` is fitted in closed form and detached: the optimiser never
trades image content for scale. :math:`\sigma^2` is the per-sample noise power
of the measurement, estimated as :class:`NoiseAdaptiveDataConsistency` does and
divided by the median-to-mean ratio of a ``C``-coil power average, because it
is subtracted here rather than learned through :math:`\beta`.
:math:`\hat S` is the measured signal power: the coil-averaged :math:`|y|^2`
(over the coils that measured the bin), averaged over the ``n`` measured bins
of its 3x3 neighbourhood, minus the noise mean plus two standard deviations of
that local average. The trust is a function of the measurement alone, so a
prediction that under-represents a band cannot talk the layer out of the
measured lines there; and a pure-noise bin does not pass its own fluctuation as
signal (a per-bin estimate kept ~6% of the noise energy at zero prediction).
As :math:`\sigma^2 \to 0`, :math:`w \to 1` on every measured bin with non-zero
local measurement and the layer reduces to hard DC.

All three steps act on LINEAR complex k-space. The cold-diffusion model's k-space is
``log1p``-compressed when ``data.processing.enable_log_scaling`` is on, and a blend or
gain computed on compressed values is a different operator, so the flag is required.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import Tensor

from spectramr.infrastructure.physics.data_consistency import NoiseAdaptiveDataConsistency
from spectramr.infrastructure.physics.dc_mask import align_dc_mask
from spectramr.infrastructure.physics.wiener_signal import (
    VALID_WIENER_FLOORS,
    inputs_key,
    local_signal_power,
    relative_power_floor,
    same_inputs,
)

__all__ = ["WienerGainDataConsistency"]

class WienerGainDataConsistency(NoiseAdaptiveDataConsistency):
    """Noise-aware soft DC with a gain fit between prediction and measurement.

    Args:
        log_scaled: Whether the k-space this layer receives is ``log1p``-compressed
            (``data.processing.enable_log_scaling``). Required: guessing the domain
            would silently compute the blend on the wrong values.
        beta: Initial value of the softplus-wrapped trust temperature; ``dc_weight``.
        learnable_beta: Whether ``beta`` is optimised.
        gain_radius: Radius of the central disc used for the gain fit, as a
            fraction of the largest k-space radius.
        gain_bounds: ``(min, max)`` clamp on the fitted gain.
        noise_support_frac: Forwarded to :class:`NoiseAdaptiveDataConsistency`.
        eps: Numerical floor.
        floor: ``absolute`` (``eps``) or ``relative`` (``eps`` times the sample's mean
            measured power), for the noise power, the trust denominator and the gain fit.
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True

    def __init__(
        self,
        *,
        log_scaled: bool,
        beta: float = 1.0,
        learnable_beta: bool = True,
        gain_radius: float = 0.08,
        gain_bounds: tuple[float, float] = (0.5, 2.0),
        noise_support_frac: float = 0.1,
        eps: float = 1e-8,
        floor: str = "absolute",
    ) -> None:
        if floor not in VALID_WIENER_FLOORS:
            raise ValueError(f"wiener floor={floor!r} is not one of {sorted(VALID_WIENER_FLOORS)}.")
        if not isinstance(log_scaled, bool):
            raise TypeError(
                "WienerGainDataConsistency needs log_scaled as a bool (the arm's "
                f"data.processing.enable_log_scaling), got {log_scaled!r}."
            )
        if not 0.0 < float(gain_radius) <= 1.0:
            raise ValueError(f"gain_radius must lie in (0, 1], got {gain_radius!r}")
        lo, hi = (float(gain_bounds[0]), float(gain_bounds[1]))
        if not 0.0 < lo <= 1.0 <= hi:
            raise ValueError(f"gain_bounds must satisfy 0 < min <= 1 <= max, got {gain_bounds!r}")
        super().__init__(
            beta=beta,
            learnable_beta=learnable_beta,
            noise_support_frac=noise_support_frac,
            eps=eps,
        )
        self.log_scaled = log_scaled
        self.floor = floor
        self.gain_radius = float(gain_radius)
        self.gain_bounds = (lo, hi)
        # Telemetry: mean fitted gain of the last forward, a 0-d device tensor.
        self.register_buffer("_last_gain", torch.ones(()), persistent=False)
        # [mean, min, max, fraction of samples at a gain bound] of the last forward.
        self.register_buffer("_last_gain_stats", torch.tensor([1.0, 1.0, 1.0, 0.0]), persistent=False)
        # Per-sample [B, 1, 1, 1] gain of the last forward, for the reverse integrity check.
        self._last_alpha: Tensor | None = None
        # Inside a reverse trajectory alpha is fitted on the first DC call and reused,
        # so bins revealed at different steps carry one gain (see begin_trajectory).
        self._in_trajectory = False
        self._alpha_key: tuple | None = None
        self._trajectory_alpha: Tensor | None = None
        # sigma^2 of the last measurement, keyed on the identity and version of the
        # caller's measurement and mask: the reverse sampler passes the same two
        # tensors at every step, so the estimate runs once per trajectory.
        self._sigma2_key: tuple | None = None
        self._sigma2: Tensor | None = None

    def power_floor(self, y: Tensor, support: Tensor) -> Tensor | float:
        """``eps``, or under ``relative`` ``eps`` times the sample's mean measured ``|y|^2``."""
        if self.floor == "absolute":
            return self.eps
        return relative_power_floor(self._measured_power(y.detach()), support, self.eps)

    def _trajectory_sigma2(
        self,
        measured_kspace: Tensor,
        mask: Tensor,
        y: Tensor,
        support: Tensor,
        floor: Tensor | float | None = None,
    ) -> Tensor:
        """Noise variance ``[B, 1, 1, 1]`` of ``y``, reused while its inputs are unchanged."""
        if self._sigma2 is not None and same_inputs(self._sigma2_key, measured_kspace, mask):
            return self._sigma2
        sigma2 = self._noise_power(self._measured_power(y), support, None, y.shape[1], floor)
        self._sigma2_key = inputs_key(measured_kspace, mask)
        self._sigma2 = sigma2
        return sigma2

    def begin_trajectory(self) -> None:
        """Start a reverse trajectory: the next DC call fits alpha, later calls reuse it.

        Re-fitting per step gave each band the gain of the step that revealed it, while
        committed bins stayed frozen at theirs. The sampler calls this once per
        ``sample()``; training never does, so a training forward fits alpha per call.
        """
        if self._in_trajectory:
            # A nested sample() on this layer would drop the outer trajectory's gain.
            raise RuntimeError(
                "WienerGainDataConsistency.begin_trajectory called inside an open "
                "trajectory; close it with end_trajectory first."
            )
        self._in_trajectory = True
        self._alpha_key = None
        self._trajectory_alpha = None

    def end_trajectory(self) -> None:
        """Leave the trajectory and drop its gain."""
        self._in_trajectory = False
        self._alpha_key = None
        self._trajectory_alpha = None

    def _gain_for_call(
        self,
        k_pred: Tensor,
        y: Tensor,
        measured: Tensor,
        power: Tensor,
        measured_kspace: Tensor,
        floor: Tensor | float,
    ) -> Tensor:
        """Per-call fit, or the trajectory's fit for this measurement while one is open.

        Keyed on the measurement alone: a different measurement refits, while the
        additive loop's per-step mask keeps the trajectory's single gain.
        """
        if (
            self._in_trajectory
            and self._trajectory_alpha is not None
            and same_inputs(self._alpha_key, measured_kspace)
        ):
            return self._trajectory_alpha
        alpha = self.fit_gain(k_pred, y, measured, power=power, floor=floor)
        if self._in_trajectory:
            self._alpha_key = inputs_key(measured_kspace)
            self._trajectory_alpha = alpha
        return alpha

    def fit_gain(
        self,
        k_pred: Tensor,
        y: Tensor,
        measured: Tensor,
        power: Tensor | None = None,
        floor: Tensor | float | None = None,
    ) -> Tensor:
        """Least-squares gain ``[B, 1, 1, 1]`` over the measured central disc.

        Args:
            k_pred: Complex prediction ``[B, C, H, W]``.
            y: Complex measurement ``[B, C, H, W]``.
            measured: Boolean measured support, broadcastable to ``[B, 1, H, W]``.
            power: ``|k_pred|^2`` when the caller already holds it.
            floor: per-bin power floor (``eps`` when None); the fit's floor is it times
                the region's bin count.
        """
        _, _, H, W = k_pred.shape
        if self._coord_cache_shape != (H, W):
            self._build_coords(H, W, k_pred.device)
        centre = (self._coord_radius <= self.gain_radius).view(1, 1, H, W)
        region = (measured & centre).to(k_pred.real.dtype)
        with torch.no_grad():
            if power is None:
                power = k_pred.real.square() + k_pred.imag.square()
            cross = k_pred.real * y.real + k_pred.imag * y.imag  # Re(conj(k) y)
            num = (cross * region).sum(dim=(1, 2, 3), keepdim=True)
            den = (power * region).sum(dim=(1, 2, 3), keepdim=True)
            low = self.eps if floor is None else floor * region.sum(dim=(1, 2, 3), keepdim=True)
            alpha = num / (den + low)
            # A sample with no measured centre bin has no gain to fit: keep unit gain.
            alpha = torch.where(den > low, alpha, torch.ones_like(alpha))
            return alpha.clamp(*self.gain_bounds)

    def forward(
        self,
        img_pred: Tensor,
        measured_kspace: Tensor | None = None,
        mask: Tensor | None = None,
        sensitivity_maps: Tensor | None = None,
        is_kspace_domain: bool = False,
        acs_mask: Tensor | None = None,
        noise_sigma: Tensor | float | None = None,
    ) -> Tensor:
        """Apply the gain fit and the Wiener blend; returns the layout of ``img_pred``.

        Only k-space input is supported: the cold-diffusion generator and its
        sampler always pass ``is_kspace_domain=True``, and an image-domain input
        would need an FFT whose domain this layer cannot verify.
        """
        del sensitivity_maps, acs_mask  # coil-wise, like the parent layer
        if measured_kspace is None or mask is None:
            raise ValueError(
                "WienerGainDataConsistency needs the measured k-space and its mask; returning "
                "the prediction unblended would skip the declared data consistency."
            )
        if not is_kspace_domain:
            raise ValueError(
                "WienerGainDataConsistency acts on k-space only; call it with "
                "is_kspace_domain=True."
            )
        # Function-local: importing ``models.diffusion`` at module level closes a
        # cycle through the generator, which imports this layer.
        from spectramr.models.diffusion.reverse_domain import linear_kspace, stacked_kspace

        k_pred = linear_kspace(img_pred, log_scaled=self.log_scaled)
        y = linear_kspace(measured_kspace, log_scaled=self.log_scaled).to(k_pred.dtype)
        mask_real = mask.real if torch.is_complex(mask) else mask
        measured = align_dc_mask(mask_real, k_pred.shape[-3]) > 0
        measured_any = measured.any(dim=1, keepdim=True)

        power = k_pred.real.square() + k_pred.imag.square()
        support = measured_any.to(y.real.dtype)
        floor = self.power_floor(y, support)
        alpha = self._gain_for_call(k_pred, y, measured_any, power.detach(), measured_kspace, floor)
        k_scaled = k_pred * alpha
        sigma2 = (
            self._trajectory_sigma2(measured_kspace, mask, y, support, floor)
            if noise_sigma is None
            else self._declared_sigma2(noise_sigma, y.detach().real, floor)
        )
        # Trust comes from the measurement's own SNR. A prediction-power numerator
        # set w -> 0 wherever the model under-predicted, so a blurry estimate
        # overwrote the measured high-frequency lines with itself.
        signal_power = local_signal_power(y.detach(), measured, support, sigma2)
        lam = self._compute_lambda(signal_power, sigma2, y.shape[-2:], floor)
        k_blend = (1.0 - lam) * k_scaled + lam * y
        k_out = torch.where(measured, k_blend, k_scaled)

        with torch.no_grad():
            self._last_gain = alpha.mean().detach()
            self._last_alpha = alpha.detach()
            lo, hi = self.gain_bounds
            at_bound = ((alpha <= lo) | (alpha >= hi)).to(alpha.dtype)
            self._last_gain_stats = torch.stack(
                [alpha.mean(), alpha.min(), alpha.max(), at_bound.mean()]
            ).detach()
        return stacked_kspace(k_out, img_pred, log_scaled=self.log_scaled)
