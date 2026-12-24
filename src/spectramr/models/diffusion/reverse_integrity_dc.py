"""Measured-bin invariants of the two noise-level DC layers, for ``reverse_integrity_check``.

:mod:`~spectramr.models.diffusion.reverse_integrity` pins the measured bins under hard
DC only. The two layers that read a noise level promise their own facts:

``whitened_guard``
    on every measured bin of the state, ``|(L^-1 (x - y))_c| <= c * sigma_s`` per
    whitened channel, where ``L`` is the layer's unit-variance factor (the identity on
    already-whitened k-space), ``c`` its ``guard_radius`` and ``sigma_s`` the per-sample
    noise std the sampler hands the layer. Checked on the loop state, after every write.
``measured_ceiling``
    every other DC writer blends, so a measured bin of the state stays under
    ``max(ceil, |y|)``. :data:`MEASURED_BIN_INVARIANTS` names each writer's invariant.
``wiener_gain``
    every unmeasured bin of the layer's output equals ``alpha * k_hat``, the fitted
    per-sample gain times the prediction. Checked on the DC output, against the
    prediction it was handed: reveal, clamp and noise change the state afterwards.

The slack covers float32 round-off only, and was set from 10^3 synthetic draws
through the real layers. On a bound channel the guard rebuilds ``x = y + L w'``,
whose residual carries ``eps * |y|``; at the k-space centre ``|y|`` is thousands of
sigmas, so the bound carries a term in ``|L^-1 y|`` besides the relative one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from spectramr.models.diffusion.reverse_domain import linear_kspace
from spectramr.models.diffusion.reverse_envelope import per_coefficient_support
from spectramr.models.diffusion.reverse_integrity import _ABS_TOL as _STATE_ABS_TOL
from spectramr.models.diffusion.reverse_integrity import _REL_TOL as _STATE_REL_TOL
from spectramr.models.diffusion.reverse_integrity import ReverseIntegrityError

if TYPE_CHECKING:
    from torch import Tensor

    from spectramr.models.diffusion.kspace_process import PhysicsInformedColdDiffusion

#: Relative slack on ``c * sigma_s``.
GUARD_REL_TOL = 1e-4
#: Slack per unit of ``||L^-1 y||`` (bounded above by ``||L^-1|| ||y||``): the float32
#: cancellation in ``(y + L w') - y``. Draws needed 1.4e-6 (10^3), 1.8e-6 (2x10^3,
#: peaks to 1e6 sigma); a false trip ends a multi-day run, hence 5x.
GUARD_Y_TOL = 1e-5
#: Relative slack on ``|alpha * k_hat|``; 10^3 draws (linear and log1p) needed 2.6e-7.
WIENER_REL_TOL = 1e-5
#: Absolute floor, in the k-space's own units.
_ABS_TOL = 1e-12


def _measured(obs: Tensor, z: Tensor) -> Tensor:
    """Boolean support broadcast to complex ``z`` ``[B, C, H, W]``."""
    support = obs if obs.shape[-3] in (1, z.shape[-3]) else obs[..., 0::2, :, :]
    return (support > 0).expand(z.shape)


def guard_excess(
    x: Tensor, measurement: Tensor, obs: Tensor, whiten: Tensor | None, radius: Tensor
) -> Tensor:
    """Largest ``|(L^-1 (x - y))_c| - bound`` over the measured bins; ``> 0`` is a violation.

    ``x`` and ``measurement`` are linear k-space (complex, or real Re/Im interleaved);
    ``radius`` is ``c * sigma_s`` broadcastable to ``[B, 1, 1, 1]``.
    """
    z, y = linear_kspace(x, log_scaled=False), linear_kspace(measurement, log_scaled=False)
    y = y.to(z.dtype)
    offset = z - y
    # ||L^-1|| ||y|| >= ||L^-1 y||: one coil mix per check instead of two.
    y_norm = torch.linalg.vector_norm(y, dim=-3, keepdim=True)
    if whiten is not None:
        w_mix = whiten.to(offset.dtype)
        offset = torch.einsum("ij,...jhw->...ihw", w_mix, offset)
        y_norm = y_norm * torch.linalg.vector_norm(w_mix)  # Frobenius >= spectral; no SVD sync
    y_white = y_norm
    bound = radius * (1.0 + GUARD_REL_TOL) + GUARD_Y_TOL * y_white + _ABS_TOL
    return ((offset.abs() - bound) * _measured(obs, z)).amax()


def verify_whitened_guard(
    x: Tensor,
    measurement: Tensor,
    obs: Tensor,
    whiten: Tensor | None,
    radius: Tensor,
    *,
    where: str,
) -> None:
    """Every measured bin of ``x`` lies in its whitened guard disc around ``measurement``."""
    worst = guard_excess(x, measurement, obs, whiten, radius)
    if bool(worst > 0):
        raise ReverseIntegrityError(
            "whitened_guard",
            f"{where}: a measured coefficient sits {float(worst):.3e} beyond c*sigma_s",
        )


def wiener_excess(
    dc_out: Tensor, k_hat: Tensor, obs: Tensor, alpha: Tensor, *, log_scaled: bool
) -> Tensor:
    """Largest ``|out - alpha k_hat| - slack`` over the unmeasured bins; ``> 0`` is a violation."""
    out = linear_kspace(dc_out, log_scaled=log_scaled)
    scaled = linear_kspace(k_hat, log_scaled=log_scaled) * alpha.to(out.real.dtype)
    slack = WIENER_REL_TOL * scaled.abs() + _ABS_TOL
    return (((out - scaled).abs() - slack) * ~_measured(obs, out)).amax()


def verify_wiener_gain(
    dc_out: Tensor, k_hat: Tensor, obs: Tensor, alpha: Tensor, *, log_scaled: bool, where: str
) -> None:
    """Every unmeasured bin of the Wiener output is the gain-scaled prediction."""
    worst = wiener_excess(dc_out, k_hat, obs, alpha, log_scaled=log_scaled)
    if bool(worst > 0):
        raise ReverseIntegrityError(
            "wiener_gain",
            f"{where}: an unmeasured coefficient differs from alpha*k_hat by {float(worst):.3e}",
        )


#: The invariant that pins the measured bins under each DC writer (``unconstrained`` is the
#: control's raw estimate). Every blend keeps them under ``max(ceil, |y|)``.
MEASURED_BIN_INVARIANTS: dict[str, str] = {
    "hard": "observed_pinned",
    "whitened_guard": "whitened_guard",
    "wiener_gain": "wiener_gain",
    "soft": "measured_ceiling",
    "noise_adjusted": "measured_ceiling",
    "adaptive": "measured_ceiling",
    "kan_adaptive": "measured_ceiling",
    "target_aware_fsdc": "measured_ceiling",
    "noise_adaptive": "measured_ceiling",
    "unconstrained": "measured_ceiling",
}


def measured_bin_invariant(writer: str, dc_trust: str) -> str:
    """The invariant checked on the measured bins; a writer without one raises."""
    if writer not in MEASURED_BIN_INVARIANTS:
        raise ValueError(
            f"reverse integrity declares no measured-bin invariant for DC writer {writer!r}; "
            f"declared: {sorted(MEASURED_BIN_INVARIANTS)}."
        )
    if dc_trust == "fitted_decay":
        return "observed_discrepancy"
    return MEASURED_BIN_INVARIANTS[writer]


def verify_measured_ceiling(
    x: Tensor, measurement: Tensor, obs: Tensor, ceil: Tensor, writer: str, *, where: str
) -> None:
    """No measured coefficient of ``x`` exceeds the blend ceiling ``max(ceil, |y|)``."""
    from spectramr.models.diffusion.kspace_process import measured_write_ceiling, paired_magnitude

    support = obs.amax(dim=-3, keepdim=True) > 0
    bound = measured_write_ceiling(ceil, measurement, support, writer)
    measured = (per_coefficient_support(obs, x) > 0).to(bound.dtype)
    excess = (paired_magnitude(x) - bound * (1.0 + _STATE_REL_TOL)) * measured
    worst = excess.amax()
    if bool(worst > _STATE_ABS_TOL):
        raise ReverseIntegrityError(
            "measured_ceiling",
            f"{where}: a measured coefficient exceeds max(ceil, |y|) by {float(worst):.3e}",
        )


def check_guard_state(
    sampler: PhysicsInformedColdDiffusion,
    x: Tensor,
    measurement: Tensor,
    obs: Tensor,
    *,
    where: str,
) -> None:
    """The ``whitened_guard`` invariant on a loop state, when the arm's DC is the guard."""
    sigma = sampler._measurement_noise_sigma
    if sampler.dc_method != "whitened_guard" or sampler.physics.reverse_dc == "unconstrained":
        return
    layer = sampler._model_dc_layer()
    if layer is None or sigma is None:
        return  # the layer itself raises on either before any state is written
    radius = layer.guard_radius * sigma.reshape(-1, 1, 1, 1).to(
        device=x.device, dtype=torch.float32
    )
    verify_whitened_guard(x, measurement, obs, layer.whiten, radius, where=where)


def check_dc_output(
    sampler: PhysicsInformedColdDiffusion, k_hat: Tensor, dc_out: Tensor, obs: Tensor, *, where: str
) -> None:
    """The ``wiener_gain`` invariant on one DC output, when the check is on."""
    if sampler.integrity_check == "off" or sampler.dc_method != "wiener_gain":
        return
    layer = sampler._model_dc_layer()
    alpha = getattr(layer, "_last_alpha", None)
    if alpha is None:
        raise ReverseIntegrityError("wiener_gain", f"{where}: the DC layer recorded no fitted gain")
    where = f"{sampler.reverse_mode} {where}"
    verify_wiener_gain(dc_out, k_hat, obs, alpha, log_scaled=layer.log_scaled, where=where)


__all__ = [
    "GUARD_REL_TOL",
    "GUARD_Y_TOL",
    "MEASURED_BIN_INVARIANTS",
    "WIENER_REL_TOL",
    "check_dc_output",
    "check_guard_state",
    "guard_excess",
    "measured_bin_invariant",
    "verify_measured_ceiling",
    "verify_whitened_guard",
    "verify_wiener_gain",
    "wiener_excess",
]
