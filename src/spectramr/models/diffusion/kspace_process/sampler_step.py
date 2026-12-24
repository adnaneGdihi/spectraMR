"""One reverse step: the denoiser call, re-noising and observed-support data consistency."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from spectramr.models.diffusion.kspace_process.reverse_noise import (
    forward_noise_levels,
    hot_noise_increment,
    inject_reverse_step_noise,
)
from spectramr.models.diffusion.reverse_integrity_dc import check_dc_output

if TYPE_CHECKING:
    from torch import Tensor


def denoise(self, x: Tensor, t: Tensor, support: Tensor) -> Tensor:
    """One model call, conditioned on the support ``x`` carries at this step.

    Training feeds the network the rung's mask ``M_t`` beside ``x_t``, so every
    reverse call passes the support its state actually has (observed plus
    committed bins), never the observation mask alone, which is the support of
    the trajectory's head only. ``acquired`` is the scanner-written plane, or
    None when no ``measured_lines`` were declared.

    Args:
        x: Current k-space state ``[B, C, H, W]``.
        t: Timestep per sample ``[B]``.
        support: Known bins of ``x``, ``[B, 1 or C, H, W]``.

    Returns:
        The model's x0 estimate (the first element when it returns a tuple), zero on the
        never-acquired lines: they are zero in the target, and a value left there would
        enter the band and shell energies and the projections of the acquired lines.
    """
    if self.process.forward_noise_sigma > 0:
        x = self._renoise_unmeasured(x, t, support)
    plane = (support > 0).any(dim=-3, keepdim=True).to(dtype=x.real.dtype)
    acquired = self.acquirable_plane(tuple(x.shape[-2:]))
    if acquired is not None:
        acquired = acquired.to(device=x.device, dtype=x.real.dtype)
    # The sampler owns the output update against y, so the generator's DC layer, passthrough,
    # clip and train-side call operators stay off for every backbone.
    extra: dict[str, Any] = {"generator_dc": False}
    if getattr(getattr(self.model, "module", self.model), "consumes_measurement", False):
        # The backbone's internal DC pins x on `plane`, committed bins included -- a known
        # train/sample difference for its cascade features.
        extra["kspace_measured"] = x * plane
    x0 = self.model(x, t, mask=plane, acquired=acquired, **extra)
    x0 = x0[0] if isinstance(x0, tuple) else x0
    return x0 if acquired is None else x0 * acquired


def _renoise_unmeasured(self, x: Tensor, t: Tensor, support: Tensor) -> Tensor:
    """The denoiser's input with the uncommitted unmeasured bins re-noised at ``sigma_t``.

    Measured and committed bins (``support``) are left as the state holds them. The draw
    comes from the sampler's seeded stream, so a sampler seed reproduces it exactly. The
    state itself is not touched: only the model input carries the noise.
    """
    known = (support > 0).to(dtype=x.real.dtype)
    level = forward_noise_levels(
        self.process.forward_noise_sigma,
        self.process.forward_noise_schedule,
        t,
        self.process.num_timesteps,
    )
    eps = torch.randn(
        x.shape, generator=self._active_sampler_generator(), dtype=x.dtype, device="cpu"
    ).to(x.device)
    return x + hot_noise_increment(x, known, level.to(x.device), eps)


def _recovered_mask(
    self, t: Tensor, t_prev: Tensor, shape: tuple[int, int], device: torch.device
) -> Tensor:
    """Bins the cascade reveals between level ``t`` and the less-degraded ``t_prev``."""
    mask_t = self.process.cascade_batch_masks(t, shape, device, acquired=self.measured_lines)
    mask_t_prev = self.process.cascade_batch_masks(
        t_prev, shape, device, acquired=self.measured_lines
    )
    # Nested cascade: mask_t is a subset of mask_t_prev.
    return torch.clamp(mask_t_prev.float() - mask_t.float(), min=0.0)


def p_sample(
    self,
    x_t: Tensor,
    t: Tensor,
    measurement: Tensor,
    mask: Tensor,
    t_next: Tensor | None = None,
    support: Tensor | None = None,
    is_final: bool | None = None,
) -> Tensor:
    """Single reverse diffusion step with data consistency.

    Args:
        x_t: Current k-space estimate [B, C, H, W]
        t: Current timestep [B]
        measurement: Acquired k-space [B, C, H, W]
        mask: Sampling mask [B, 1, H, W]
        t_next: The level this step restores to, the next scheduled timestep;
            ``None`` means ``t - 1``. Bansal's update is
            ``x_{t'} = x_t - D(x0, t) + D(x0, t')`` for the NEXT level ``t'``.
        support: The bins ``x_t`` already carries, passed to the model;
            ``None`` means ``mask`` (a state holding the measurement only).
        is_final: Whether this is the ``t == 0`` step, when the caller already knows it
            as a Python int; ``None`` reads it from ``t`` (a host sync).

    Returns:
        x_t_minus_1: Less-degraded k-space estimate
    """
    x_0_pred = self.denoise(x_t, t, mask if support is None else support)

    if self.dc_method == "hard":
        # Replace predicted values with measurements where we have data
        x_0_pred = x_0_pred * (1.0 - mask) + measurement * mask
    else:
        # The model's trained layer, so a learned ``lam`` stays in effect at sampling.
        dc_layer = self._model_dc_layer()
        if dc_layer is None:
            raise ValueError(
                f"dc_method={self.dc_method!r} needs the model's learned "
                "dc_layer to delegate to, but the model exposes no "
                "'dc_layer'. Either build the generator with this dc_method "
                "(so it constructs the layer) or use 'hard'."
            )
        k_hat = x_0_pred
        x_0_pred = dc_layer(
            x_0_pred, measurement, mask, is_kspace_domain=True, **self._dc_noise_kwargs()
        )
        check_dc_output(self, k_hat, x_0_pred, mask, where="p_sample DC")

    # C6: optional stochastic reverse step, AFTER data consistency and
    # masked off the observed support, so measured lines stay exactly
    # data-consistent at any σ. σ=0 (default): no generator, no draw —  # noqa: RUF003
    # bit-for-bit the deterministic sampler.
    if self.sampler_sigma > 0:
        x_0_pred = inject_reverse_step_noise(
            x_0_pred,
            self.sampler_sigma,
            self._active_sampler_generator(),
            exclude_support=mask,
        )

    if (t.min() <= 0) if is_final is None else is_final:
        return x_0_pred

    # Restore to the next scheduled level: under a strided schedule ``t - 1`` reveals one
    # level per call and never writes the bands between scheduled levels.
    t_prev = torch.clamp(t - 1, min=0) if t_next is None else t_next

    # Cold Diffusion restoration x_{t-1} = x_t - D(x_0, t) + D(x_0, t-1): the
    # lines clean at t-1 but corrupt at t.
    shape = tuple(x_0_pred.shape[-2:])
    mask_recovered = self._recovered_mask(t, t_prev, shape, x_0_pred.device)

    # The sum is a replacement only on a nested cascade: a bin that leaves the support and
    # re-enters is written twice, as in Bansal Algorithm 2. Observed bins already hold the
    # measurement, which may cover more than the head rung's mask.
    return x_t + x_0_pred * mask_recovered * (1.0 - mask)


def _dc_noise_kwargs(self) -> dict[str, Tensor]:
    """The measured noise level for the model's Wiener ``dc_layer``, when one was handed in."""
    if self._measurement_noise_sigma is None:
        return {}
    return {"noise_sigma": self._measurement_noise_sigma}


def _model_dc_layer(self) -> Any:
    """The model's DC layer (through a DDP/DeepSpeed ``module`` wrapper), or ``None``."""
    return getattr(getattr(self.model, "module", self.model), "dc_layer", None)


def _apply_observed_dc(self, x0: Tensor, measurement: Tensor, obs: Tensor) -> Tensor:
    """Data consistency against the measurement on ``obs``, per ``self.dc_method``.

    ``hard`` pins the measurement; any other method runs the model's trained ``dc_layer``,
    so a learned ``lam`` stays in effect. Off ``obs`` the estimate passes through unless
    that layer scales it too (the Wiener gain); the reveal path decides what is written.
    """
    if self.physics.reverse_dc == "unconstrained":
        return x0
    if self.dc_method == "hard":
        return x0 * (1.0 - obs) + measurement * obs
    dc_layer = self._model_dc_layer()
    if dc_layer is None:
        raise ValueError(
            f"dc_method={self.dc_method!r} needs the model's learned dc_layer "
            "to delegate to, but the model exposes no 'dc_layer'. Build the generator with "
            "this dc_method or use 'hard'."
        )
    dc_out = dc_layer(x0, measurement, obs, is_kspace_domain=True, **self._dc_noise_kwargs())
    check_dc_output(self, x0, dc_out, obs, where="observed DC")
    # Full output, as training applies it: Wiener gain writes alpha*k off the support.
    return dc_out
