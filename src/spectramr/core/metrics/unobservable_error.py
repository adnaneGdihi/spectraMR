r"""How much of a reconstruction's error the acquisition cannot correct at the scan's SNR.

With unit coil maps :math:`\hat s` (``unit_maps``), the prewhitened forward operator
:math:`A = M F W^{-1}\hat S` (mask, centred orthonormal FFT, Cholesky factor
:math:`\Sigma = WW^{H}` of the coil noise covariance) and :math:`G = A^{H}A`, the
image-space error :math:`e = \hat s^{H}(\hat f - f)` on the coil support scores as

.. math::

    f_\lambda = \frac{\lambda\,\mathrm{Re}\,\langle e,(G+\lambda I)^{-1}e\rangle}{\langle e,e\rangle},
    \qquad \lambda = 1/\tau^2,\quad \tau^2 = \text{support mean of } |\hat s^{H} f|^2 .

**LMMSE reading.** Under the prior :math:`x\sim\mathcal{CN}(0,\tau^2 I)` and unit whitened
noise, :math:`P_\lambda = (G+\lambda I)^{-1}G` maps the truth to the Wiener estimate and
:math:`I-P_\lambda = \lambda(G+\lambda I)^{-1} = \mathrm{Cov}_{\text{post}}/\tau^2`. So
:math:`f_\lambda` is the share of the error energy lying where the measurement leaves the
posterior as uncertain as the prior: 0 for an error the data pins down, 1 for one in the
exact null space of :math:`A`, :math:`\lambda/(\mu+\lambda)` along an eigenvector of
:math:`G` with eigenvalue :math:`\mu`. It replaces the exact range/null split, which is
ill-defined here: at :math:`C/R \ge 1` the operator is generically injective, and at higher
:math:`R` the spectrum of :math:`G` has no gap, so a truncated solve becomes a hidden cutoff.

**Reduction to a scalar** :math:`\sigma^2`. Both :math:`G` and :math:`\lambda` are divided
by :math:`c = \max_{\text{support}}\lVert W^{-1}\hat s\rVert^2`, which leaves :math:`f`
unchanged and bounds the spectrum by 1; the reported :math:`\lambda = 1/(c\,\tau^2)`. For
white coils, :math:`\Sigma = \sigma^2 I`, this is :math:`\sigma^2/\tau^2` with
:math:`\sigma^2` the per-bin variance under ortho ``fft2c`` (equal to the per-pixel image
variance). ``noise_cov`` must be on the scale of the scored k-space.

* ``unobservable_error_fraction`` -- :math:`f_\lambda` pooled over the batch
  (:math:`\sum_b \lambda_b\,\mathrm{Re}\langle e_b, v_b\rangle / \sum_b\langle e_b,e_b\rangle`).
* ``unobservable_white_fraction`` -- :math:`(\lambda/N)\,\mathrm{tr}(G+\lambda I)^{-1}`
  over the :math:`N` support pixels, by one fixed Rademacher probe: the acquisition's own
  blindness to a white error. :math:`f_\lambda > f_{\text{white}}` means the model's error
  concentrates in poorly conditioned (high g-factor) directions.

Relations. One uniform coil gives :math:`G = F^{H}MF`, and :math:`f` reduces to the
unsampled share plus :math:`\lambda/(1+\lambda)` of the sampled share -- the split of
``acquired_bin_error`` / ``null_band_*`` with a noise floor. The coil null space
:math:`(I-\hat s\hat s^{H})(\hat f - f)` is **not** included: :math:`e` is the combined
error, and that complementary term is ``null_space_residual``.

Conventions. Never-acquirable bins (``MetricContext.acquirable``; derived from the per-coil
target as ``acquired_bin_error.acquirable_bins`` when absent) are known zeros, so they count
as observed: :math:`M_{\text{eff}} = \max(M, 1-\text{acq})`. The mask is assumed **binary**:
a soft mask enters as :math:`F^{H}MF`, a weighted Gram rather than :math:`A^{H}A`, and is
out of scope (not checked, which would need a host read). The solve is CG from zero for a
fixed :data:`CG_ITERATIONS` with no host sync. CG from zero is a Gauss-quadrature lower
bound on :math:`e^{H}(G+\lambda I)^{-1}e`, so truncation only under-reads :math:`f`; the
count is set for :math:`10^{-3}` accuracy at :math:`\lambda \ge` :data:`LAMBDA_FLOOR`, and
a sample below the floor, with a non-positive-definite ``noise_cov`` or a zero target is
left out of both pooled sums (masked on the device); the share of valid samples is
returned beside them, and a batch with none (or with zero error) reads ``nan``. The
registered metrics, their shared solve and the not-applicable contract live in
:mod:`~spectramr.core.metrics.unobservable_error_metrics`.
"""

from __future__ import annotations

import torch
from torch import Tensor

from spectramr.core.metrics.acquired_bin_error import acquirable_bins
from spectramr.core.metrics.coil_manifold import unit_maps
from spectramr.core.metrics.unobservable_quadratic import solve_quadratic
from spectramr.core.seed_lookup import fixed_seed
from spectramr.core.seeding import generator_from_seed
from spectramr.infrastructure.physics.fft_ops import fft2c

__all__ = [
    "CG_ITERATIONS",
    "LAMBDA_FLOOR",
    "unobservable_fractions",
    "unobservable_output_fraction",
]

CG_ITERATIONS = 64
# Validated on synthetic smooth maps only (R=4..16, 4 coils, <=64x64): k=64 within 1e-4 of
# k=1000 at lambda=3e-4. Unconfirmed on real ESPIRiT maps.
LAMBDA_FLOOR = 2.5e-4
#: One Rademacher probe per (H, W, device), drawn on the device from the ``rademacher_probe`` seed.
_PROBES: dict[tuple[int, int, str], Tensor] = {}
_EPS = 1e-6  # unit_maps' support threshold, on ||s||


def _plane(values: Tensor, batch: int, height: int, width: int, *, name: str) -> Tensor:
    """A mask-like tensor as a real ``[B, 1, H, W]`` plane (channels reduced by max)."""
    m = values.real if torch.is_complex(values) else values
    m = m.to(torch.float32)
    if m.dim() == 3:  # [B, H, W]: per sample, never merged across the batch
        m = m.unsqueeze(1)
    while m.dim() < 4:
        m = m.unsqueeze(0)
    m = m.amax(dim=1, keepdim=True)
    try:
        return m.expand(batch, 1, height, width)
    except RuntimeError as exc:
        raise ValueError(
            f"{name} of shape {tuple(values.shape)} does not broadcast to [B={batch}, 1, "
            f"H={height}, W={width}]."
        ) from exc


def _whitened_scaled_maps(unit: Tensor, noise_cov: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``(W^{-1} s_hat / sqrt(c), c, positive_definite)`` per sample."""
    batch, coils = unit.shape[:2]
    cov = noise_cov if noise_cov.dim() == 3 else noise_cov.unsqueeze(0)
    if cov.dim() != 3 or cov.shape[-2:] != (coils, coils) or cov.shape[0] not in (1, batch):
        raise ValueError(
            f"noise_cov must be [C, C] or [B, C, C] with C={coils} coils and B={batch}, "
            f"got {tuple(noise_cov.shape)}."
        )
    cov = cov.to(device=unit.device, dtype=unit.dtype).expand(batch, coils, coils)
    chol, info = torch.linalg.cholesky_ex(cov)  # no host sync; info != 0 marks a non-PD sample
    white = torch.linalg.solve_triangular(chol, unit.flatten(2), upper=False).view_as(unit)
    scale = (white.real.square() + white.imag.square()).sum(1).flatten(1).amax(1)
    white = white / scale.clamp_min(torch.finfo(scale.dtype).tiny).sqrt()[:, None, None, None]
    return white, scale, info == 0


def _probe(height: int, width: int, device: torch.device) -> Tensor:
    key = (height, width, str(device))
    if key not in _PROBES:
        gen = generator_from_seed(fixed_seed("rademacher_probe"), device)
        draw = torch.randint(0, 2, (height, width), generator=gen, device=device)
        _PROBES[key] = draw.mul(2).sub(1)
    return _PROBES[key]


def unobservable_fractions(
    prediction: Tensor,
    target: Tensor,
    maps: Tensor,
    mask: Tensor,
    noise_cov: Tensor,
    acquirable: Tensor | None = None,
    *,
    iterations: int = CG_ITERATIONS,
    probe: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(f_lambda, f_white, relative_residual, valid_fraction)`` from coil images ``[B, C, H, W]``.

    ``probe`` (``[H, W]`` or ``[B, H, W]``) replaces the fixed Rademacher probe; tests pass
    several to check the trace estimator.
    """
    batch, _, height, width = target.shape
    unit, norm2 = unit_maps(maps, _EPS)
    support = (norm2 > _EPS * _EPS).to(target.real.dtype)
    count = support.flatten(1).sum(1)
    truth = (unit.conj() * target).sum(1)
    error = (unit.conj() * prediction).sum(1) - truth
    tau2 = (truth.real.square() + truth.imag.square()).flatten(1).sum(1) / count.clamp_min(1)

    white, scale, positive = _whitened_scaled_maps(unit, noise_cov)
    lam = 1.0 / (scale * tau2).clamp_min(torch.finfo(tau2.dtype).tiny)

    k_target = fft2c(target)
    acq = acquirable_bins(k_target) if acquirable is None else acquirable
    acq_plane = _plane(acq, batch, height, width, name="acquirable").to(target.real.dtype)
    mask_plane = _plane(mask, batch, height, width, name="mask").to(target.real.dtype)
    observed = torch.maximum(mask_plane, 1.0 - acq_plane)

    if probe is None:
        probe = _probe(height, width, target.device)
    z = probe.to(device=target.device, dtype=target.dtype).expand(batch, height, width) * support

    rhs = torch.stack([error, z])
    quad, residual = solve_quadratic(rhs, white, observed, lam, iterations)
    quad = quad * lam[None]  # [2, B]
    energy = (error.real.square() + error.imag.square()).flatten(1).sum(1)

    # Per-sample validity, masked on the device: an invalid slice leaves both sums.
    valid = positive & (lam >= LAMBDA_FLOOR) & torch.isfinite(lam) & (tau2 > 0) & (count > 0)
    nan = torch.full((), float("nan"), dtype=quad.dtype, device=quad.device)
    tiny = torch.finfo(quad.dtype).tiny
    total = torch.where(valid, energy, 0).sum()
    f_err = torch.where(valid, quad[0], 0).sum() / total.clamp_min(tiny)
    f_err = torch.where(total > 0, f_err, nan)
    pixels = torch.where(valid, count, 0).sum()
    f_white = torch.where(valid, quad[1], 0).sum() / pixels.clamp_min(1)
    f_white = torch.where(pixels > 0, f_white, nan)
    return f_err, f_white, residual[0], valid.to(quad.dtype).mean()


def unobservable_output_fraction(
    x_hat: Tensor,
    y_kspace: Tensor,
    mask: Tensor,
    coil_maps: Tensor,
    noise_cov: Tensor,
    acquirable: Tensor | None = None,
    *,
    iterations: int = CG_ITERATIONS,
) -> Tensor:
    r"""``nu = lam Re<x, (G+lam I)^-1 x> / ||x||^2`` per sample ``[B]`` for coil images ``x_hat``.

    ``x`` is ``x_hat`` combined with the unit maps; :math:`\lambda` is anchored to the acquired
    power of ``y_kspace`` (:math:`\tau^2 = \lVert y\rVert^2 / \#\text{sampled bins}`, noise-scaled
    as in :func:`unobservable_fractions`), never to ``x_hat``, so scaling ``x_hat`` leaves ``nu``
    unchanged. ``nu -> 1`` in null(A), ``-> 0`` in range(A^H); one coil with a projector ``G``
    gives the eta_null squared. A sample with a non-PD ``noise_cov``, no acquired power or a zero
    output reads ``nan``. Below ``LAMBDA_FLOOR`` the fixed-iteration solve under-reads ``nu``.

    Cost class: per validation batch on device, ``iterations`` CG steps of 2C FFTs, no host sync.
    """
    batch, _, height, width = x_hat.shape
    unit, norm2 = unit_maps(coil_maps, _EPS)
    support = (norm2 > _EPS * _EPS).to(x_hat.real.dtype)
    count = support.flatten(1).sum(1)
    x = (unit.conj() * x_hat).sum(1)
    mask_plane = _plane(mask, batch, height, width, name="mask").to(x_hat.real.dtype)
    if acquirable is None:
        observed = mask_plane
    else:
        acq = _plane(acquirable, batch, height, width, name="acquirable")
        observed = torch.maximum(mask_plane, 1.0 - acq.to(x_hat.real.dtype))
    power = (y_kspace.real.square() + y_kspace.imag.square()).flatten(1).sum(1)
    tau2 = power / mask_plane.flatten(1).sum(1).clamp_min(1)
    white, scale, positive = _whitened_scaled_maps(unit, noise_cov)
    lam = 1.0 / (scale * tau2).clamp_min(torch.finfo(tau2.dtype).tiny)
    quad = solve_quadratic(x, white, observed, lam, iterations)[0]
    energy = (x.real.square() + x.imag.square()).flatten(1).sum(1)
    valid = positive & torch.isfinite(lam) & (tau2 > 0) & (count > 0) & (energy > 0)
    nu = lam * quad / energy.clamp_min(torch.finfo(energy.dtype).tiny)
    return torch.where(valid, nu, torch.full_like(nu, float("nan")))
