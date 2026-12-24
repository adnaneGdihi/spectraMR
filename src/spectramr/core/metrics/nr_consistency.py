r"""No-reference *consistency* metrics — self-consistency with the forward model.

This module implements the ``nr_consistency`` block of the NR metric battery
(spec §3). Every metric here answers "is the reconstruction self-consistent
with the acquisition physics?" rather than "how close is it to a reference?".
They consume a :class:`~spectramr.core.metrics.context.MetricContext` (acquired
k-space, sampling mask, coil maps, reconstructor, acquisition order). A metric
returns ``nan`` only for a *declared* not-applicable input — a context field it
needs is absent, or the docstring names the case (single-coil ``csoe``, a
perfect reconstruction for ``nse_hall``). Every other failure raises, so the
validation computer and the sim2rank engine can report it as a crash rather
than read it as an honest N/A.

Forward model: :math:`\mathbf{y} = \mathbf{M}\mathbf{F}\mathbf{S}\mathbf{x} +
\mathbf{n}` with :math:`\mathbf{A} = \mathbf{M}\mathbf{F}\mathbf{S}`
(``sense_forward``), adjoint :math:`\mathbf{A}^H` (``sense_adjoint``).

Metrics
-------
- **ndcr** — Normalised Data-Consistency Residual (↓); also the cold-diffusion
  trust functional T1 :math:`\kappa_T` (alias ``kappa_T``)
- **prp_snr** — Pseudo-Replica Partition SNR (↑)
- **fmrs** — Forward-Model Round-Trip Stability (↓)
- **csoe** — Coil-Subspace Orthogonal Energy (↓, multi-coil only)
- **aoqv** — Acquisition-Order Quadratic Variation (↓)
- **eta_null** — Invented Null Energy, trust functional T2 (↓, no-reference)
- **fabrication_excess** — Fabrication Excess :math:`\mathcal{H}_T` (↓, full-reference)
- **null_band_energy_deficit** — unfilled fraction of the unacquired band (↓, full-reference)

**Unmeasured means acquirable and not measured.** The null-band family (``nse_hall``,
``eta_null``, ``fabrication_excess``, ``null_band_energy_deficit``) reads the complement
:math:`\mathbf{1}-\mathbf{M}` only on the acquirable bins, the rule
``acquired_bin_error.acquirable_bins`` applies to the per-coil target: a phase-encode line
the scanner never wrote (M4Raw: 61 of 256) is not one the mask left out, and it is dropped
from numerator and denominator alike. The strategy that holds the per-coil target passes the
plane as ``context.acquirable``; without it every bin counts, as before the filter
(see :func:`_acquirable_plane`).

**Zero-filled reference values hold single-coil only.** On multi-coil data these metrics
see SENSE-combined images, and the combine is a k-space convolution with the coil-map
spectra: the zero-filled image carries energy on the unmeasured bins, so it does not score
the round values a single-coil zero-filling does (deficit 1.0, ``eta_null`` 0). The exact
reconstruction still scores 0 error. Read the ``val_zf_delta_*`` columns, model minus
zero-filled through the same code and maps, where that bias cancels.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor

from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.dc_residual import dc_residual_sums, residual_ratio
from spectramr.core.metrics.registry import register_metric

NAN = float("nan")


# ---------------------------------------------------------------------------
# layout helpers (local; do not drag infrastructure into ``core``)
# ---------------------------------------------------------------------------
def _as_complex_image(x: Tensor) -> Tensor:
    """Coerce a prediction ``[B,C,H,W]`` / ``[B,1,H,W]`` / complex to complex ``[B,1,H,W]``.

    - complex input  → unchanged (kept as ``[B,C,H,W]`` complex)
    - even C real    → interleaved real/imag → ``[B,C//2,H,W]`` complex
    - odd/1 C real   → zero-imag complex
    """
    if x.dim() == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.dim() == 3:
        x = x.unsqueeze(0)
    if torch.is_complex(x):
        return x.to(torch.complex64)
    c = x.shape[1]
    if c % 2 == 0 and c >= 2:
        xr = x.view(x.shape[0], c // 2, 2, x.shape[-2], x.shape[-1])
        return torch.complex(xr[:, :, 0], xr[:, :, 1]).to(torch.complex64)
    return x.to(torch.complex64)


def _single_channel_complex(x: Tensor) -> Tensor:
    """Reduce a complex image to a single-channel ``[B,1,H,W]`` (RSS over channels)."""
    xc = _as_complex_image(x)
    if xc.shape[1] == 1:
        return xc
    # RSS magnitude with zero phase — single-channel surrogate for sense_forward.
    mag = torch.sqrt((xc.real**2 + xc.imag**2).sum(dim=1, keepdim=True))
    return mag.to(torch.complex64)


def _null_band_spectrum(x: Tensor, role: str) -> Tensor:
    """``fft2c`` of :func:`_single_channel_complex`, taken once for the null-band family; read-only.

    ``role`` keeps the prediction's and the target's spectrum in separate memo slots.
    """
    from spectramr.infrastructure.physics.fft_ops import fft2c

    return memo(f"null_band_spectrum:{role}", lambda: fft2c(_single_channel_complex(x)), x)


def _coil_count(kspace: Tensor) -> int:
    return int(kspace.shape[1]) if kspace.dim() >= 4 else 1


def _norm(x: Tensor) -> Tensor:
    """Complex/real L2 norm over all dims of a (possibly batched) tensor → scalar per batch."""
    if torch.is_complex(x):
        return torch.sqrt((x.real**2 + x.imag**2).sum())
    return torch.sqrt((x**2).sum())


def _mask_plane(mask: Tensor, device: torch.device) -> Tensor:
    """The sampling mask as a real ``[B|1, 1|C, H, W]`` float tensor on ``device``."""
    m = mask.real if torch.is_complex(mask) else mask
    m = m.to(dtype=torch.float32, device=device)
    if m.dim() == 2:
        m = m[None, None]
    elif m.dim() == 3:
        m = m[:, None]
    return m


def _acquirable_plane(acquirable: Tensor | None) -> Tensor | None:
    """``ctx.acquirable`` as a ``[B, 1, H, W]`` float plane; ``None`` keeps every bin.

    The plane is read off the per-coil target by the strategy that holds it. It is not
    re-derived here from the single-channel target: a coil-combined image smears the
    never-acquired lines, and an image's FFT round trip leaves float residue on them, so
    either reading would find no line to drop and still look like a filter.
    """
    if acquirable is None:
        return None
    plane = acquirable.to(dtype=torch.float32)
    return plane[:, None] if plane.dim() == 3 else plane


def _unmeasured_weight(mask: Tensor, acquirable: Tensor | None) -> Tensor:
    """``(1 - M)`` restricted to the acquirable bins: never-acquired lines are not unmeasured."""
    null = 1.0 - mask
    return null if acquirable is None else null * acquirable.to(null.device)


# ---------------------------------------------------------------------------
# ndcr — Normalised Data-Consistency Residual
# ---------------------------------------------------------------------------
@register_metric(
    "ndcr",
    requires_reference=False,
    needs=("y_kspace", "mask", "coil_maps"),
)
class NormalisedDataConsistencyResidual:
    r"""Normalised Data-Consistency Residual (↓).

    .. math::

        \mathrm{NDCR} = \frac{\lVert \mathbf{M}\odot(\mathbf{F}\mathbf{S}
        \hat{\mathbf{x}}) - \mathbf{y}\rVert_2}{\lVert\mathbf{y}\rVert_2}

    Measures how well the reconstruction explains the *acquired* k-space. A
    physically-consistent reconstruction re-projects to the measured samples;
    NDCR → noise floor (≈0) on a noiseless synthetic where
    :math:`\hat{\mathbf{x}} = \mathbf{A}^{+}\mathbf{y}`, and rises
    monotonically with injected k-space error.

    Needs ``y_kspace`` + ``mask`` (``coil_maps`` optional → single-coil).
    Returns ``nan`` if ``y_kspace`` is absent; any other failure raises.

    **Which** :math:`\mathbf{F}\mathbf{S}\hat{\mathbf{x}}` **is compared.** When
    the caller supplies ``context.pred_kspace`` (the prediction's own coil
    k-space, linear, same layout as ``y_kspace``) the residual is taken on it
    directly, coil by coil: :math:`\lVert\mathbf{M}(\hat{\mathbf{k}}-\mathbf{y})
    \rVert/\lVert\mathbf{M}\mathbf{y}\rVert`. This is the only reading that is
    meaningful on multi-coil data: re-expanding a coil-combined image through
    :math:`\mathbf{S}` reproduces only the part of :math:`\mathbf{y}` on the
    sensitivity subspace, so measurement noise off that subspace sets a floor no
    image can go below, and the ground truth scores worse than zero-filling
    (#2316). Without ``pred_kspace`` the prediction is RSS-combined and
    re-projected with ``sense_forward`` — exact for single-coil data and for a
    noiseless multi-coil synthetic, and subject to that floor otherwise.

    This is also the cold-diffusion trust functional **T1**, the (relative)
    inconsistency :math:`\kappa_T = d(D_T\hat x_0, x_T)/\lVert x_T\rVert` of
    the k-space cold-diffusion papers (aliases ``kappa_T`` /
    ``t1_inconsistency``): re-apply the terminal degradation to the output and
    compare against the actual measurement. Read it TOGETHER with ``eta_null``
    — low :math:`\kappa_T` with anomalously high :math:`\eta^{\mathrm{null}}`
    is the confident-fabrication signature.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps

    @property
    def name(self) -> str:
        return "ndcr"

    higher_is_better = False

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> float | Tensor:
        ctx = resolve_context(context, kwargs)
        # ``mask`` is optional: ``mask=None`` is a *fully-sampled* measurement
        # (the convention ``sense_forward``/``ifft2c`` already honour), so the
        # data-consistency residual is still well-defined on the whole of
        # k-space. Requiring a non-None mask here silently NaN'd NDCR on every
        # fully-sampled sweep (the default synthesised measurement) — the flagship
        # NR metric returned no value at all. Only ``y_kspace`` is mandatory.
        if not ctx.has("y_kspace"):
            return NAN
        y = ctx.y_kspace
        assert y is not None
        y = y if torch.is_complex(y) else y.to(torch.complex64)
        m = ctx.mask

        if ctx.pred_kspace is not None:
            k_pred = ctx.pred_kspace
            k_pred = k_pred if torch.is_complex(k_pred) else k_pred.to(torch.complex64)
            if k_pred.shape != y.shape:
                raise ValueError(
                    f"ndcr: context.pred_kspace has shape {tuple(k_pred.shape)} but "
                    f"y_kspace has {tuple(y.shape)}; the per-coil residual needs the "
                    f"prediction's k-space in the measurement's own layout"
                )
        else:
            from spectramr.infrastructure.physics.fft_ops import sense_forward

            k_pred = sense_forward(
                _single_channel_complex(prediction), smaps=ctx.coil_maps, mask=None
            )

        # The one residual both branches share: compared on acquired samples only.
        num2, den2 = dc_residual_sums(k_pred, y, m)
        # A 0-d device tensor: the computer defers it into its single fused host transfer.
        return residual_ratio(num2.sum(), den2.sum(), self.eps).detach()


# ---------------------------------------------------------------------------
# prp_snr — Pseudo-Replica Partition SNR
# ---------------------------------------------------------------------------
def _split_mask_columns(mask: Tensor, *, parity: int) -> Tensor:
    """Split a sampling mask into two interleaved halves along the PE (column) axis.

    Returns the sub-mask keeping every other *sampled* column (``parity`` in
    {0,1}). Works on ``[H,W]`` / ``[C,H,W]`` / ``[B,?,H,W]`` masks by acting on
    the last (column) dim; a column is "sampled" if any of its entries is on.
    """
    m = mask.real if torch.is_complex(mask) else mask
    m = m.float()
    # Collapse everything but the last (column) axis to find sampled columns.
    col_energy = m
    while col_energy.dim() > 1:
        col_energy = col_energy.sum(dim=0)
    sampled = (col_energy > 0).nonzero(as_tuple=False).flatten()
    keep = sampled[parity::2]
    out = torch.zeros_like(m)
    out[..., keep] = m[..., keep]
    return out


@register_metric(
    "prp_snr",
    requires_reference=False,
    needs=("y_kspace", "mask", "coil_maps", "reconstructor"),
)
class PseudoReplicaPartitionSNR:
    r"""Pseudo-Replica Partition SNR (↑).

    Partition the acquired lines into two disjoint, interleaved halves
    :math:`\mathbf{M}_1,\mathbf{M}_2`, reconstruct
    :math:`\hat{\mathbf{x}}_1,\hat{\mathbf{x}}_2`, and form the difference
    :math:`\mathbf{d}=\hat{\mathbf{x}}_1-\hat{\mathbf{x}}_2` and the mean
    :math:`\bar{\mathbf{x}}=\tfrac12(\hat{\mathbf{x}}_1+\hat{\mathbf{x}}_2)`:

    .. math::

        \widehat{\sigma}^2 = \tfrac12\,\mathbb{E}[|d|^2],\qquad
        \mathrm{PRP\text{-}SNR} = \frac{\mathbb{E}|\bar x|}{\widehat\sigma}.

    With independent noise across the two halves, :math:`\widehat{\sigma}^2`
    is an unbiased estimate of the per-pixel noise variance, so SNR drops
    monotonically with injected noise. Reconstruction uses
    ``ctx.reconstructor`` when supplied, else the SENSE adjoint of each
    partition. Returns ``nan`` without ``y_kspace`` + ``mask``.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps

    @property
    def name(self) -> str:
        return "prp_snr"

    higher_is_better = True

    def _recon(
        self,
        ctx: MetricContext,
        sub_mask: Tensor,
    ) -> Tensor:
        y = ctx.y_kspace
        assert y is not None
        y = y if torch.is_complex(y) else y.to(torch.complex64)
        m = sub_mask.real if torch.is_complex(sub_mask) else sub_mask
        y_part = y * m
        if ctx.reconstructor is not None:
            out = ctx.reconstructor(y_part, sub_mask, ctx.coil_maps)
            return _single_channel_complex(out)
        from spectramr.infrastructure.physics.fft_ops import sense_adjoint

        img = sense_adjoint(y_part, smaps=ctx.coil_maps, mask=m)
        return _single_channel_complex(img)

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> float:
        ctx = resolve_context(context, kwargs)
        if not ctx.has("y_kspace", "mask"):
            return NAN
        assert ctx.mask is not None
        m1 = _split_mask_columns(ctx.mask, parity=0)
        m2 = _split_mask_columns(ctx.mask, parity=1)
        x1 = self._recon(ctx, m1)
        x2 = self._recon(ctx, m2)
        d = x1 - x2
        xbar = 0.5 * (x1 + x2)
        sigma2 = 0.5 * (d.real**2 + d.imag**2).mean()
        sigma = torch.sqrt(sigma2 + self.eps)
        signal = xbar.abs().mean()
        return float((signal / sigma).detach())


# ---------------------------------------------------------------------------
# fmrs — Forward-Model Round-Trip Stability
# ---------------------------------------------------------------------------
@register_metric(
    "fmrs",
    requires_reference=False,
    needs=("reconstructor", "mask"),
)
class ForwardModelRoundTripStability:
    r"""Forward-Model Round-Trip Stability (↓).

    .. math::

        \mathrm{FMRS} = \frac{1}{K}\sum_{k=1}^{K}
        \frac{\lVert \mathcal{R}(\mathbf{M}^{(k)}\odot\mathbf{F}\mathbf{S}
        \hat{\mathbf{x}}) - \hat{\mathbf{x}}\rVert_2}{\lVert\hat{\mathbf{x}}\rVert_2}

    Re-samples the reconstruction through ``K`` fresh masks of the *same*
    density and re-reconstructs; a projection-like (idempotent)
    reconstructor returns ≈0, an unstable one inflates the residual. Uses
    ``ctx.reconstructor`` when present, else the round trip
    ``sense_adjoint ∘ sense_forward``. Needs ``mask`` (for the density);
    returns ``nan`` otherwise.
    """

    def __init__(self, num_masks: int = 4, eps: float = 1e-8) -> None:
        self.num_masks = int(num_masks)
        self.eps = eps

    @property
    def name(self) -> str:
        return "fmrs"

    higher_is_better = False

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> float:
        ctx = resolve_context(context, kwargs)
        if not ctx.has("mask"):
            return NAN
        from spectramr.infrastructure.physics.fft_ops import (
            sense_adjoint,
            sense_forward,
        )
        from spectramr.infrastructure.physics.sampling import MaskGenerator

        xhat = _single_channel_complex(prediction)
        h, w = xhat.shape[-2], xhat.shape[-1]
        mask = ctx.mask
        assert mask is not None  # ctx.has("mask") above
        m = mask.real if torch.is_complex(mask) else mask
        density = float((m > 0).float().mean().clamp(min=1e-3, max=1.0))
        # The VD mask generator needs R > 1 (a full-density resample is a
        # degenerate identity); floor the acceleration so the round trip is
        # actually an under-sampling round trip.
        accel = max(1.5, 1.0 / density)
        smaps = ctx.coil_maps

        # Deterministic seeds from ctx.generator if present, else fixed.
        base_seed = 0
        if ctx.generator is not None:
            base_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=ctx.generator).item())

        xn = _norm(xhat) + self.eps
        acc = 0.0
        n = 0
        for k in range(self.num_masks):
            gen = MaskGenerator(seed=base_seed + k)
            mk = gen.generate_mask("variable_density", (h, w), acceleration_factor=accel)
            mk = mk.to(xhat.device)
            if ctx.reconstructor is not None:
                yk = sense_forward(xhat, smaps=smaps, mask=mk)
                rk = _single_channel_complex(ctx.reconstructor(yk, mk, smaps))
            else:
                yk = sense_forward(xhat, smaps=smaps, mask=mk)
                rk = _single_channel_complex(sense_adjoint(yk, smaps=smaps, mask=mk))
            acc += float((_norm(rk - xhat) / xn).detach())
            n += 1
        if n == 0:
            return NAN
        return acc / n


# ---------------------------------------------------------------------------
# csoe — Coil-Subspace Orthogonal Energy
# ---------------------------------------------------------------------------
@register_metric(
    "csoe",
    requires_reference=False,
    needs=("y_kspace", "coil_maps"),
)
class CoilSubspaceOrthogonalEnergy:
    r"""Coil-Subspace Orthogonal Energy (↓, multi-coil only).

    .. math::

        \mathrm{CSOE} = \frac{\lVert(\mathbf{I}-\mathbf{V}\mathbf{V}^{H})
        \mathbf{Y}_{\mathrm{coils}}\rVert_2^2}{\lVert\mathbf{Y}_{\mathrm{coils}}
        \rVert_2^2}

    The ESPIRiT signal subspace :math:`\mathbf{V}` is the per-pixel unit coil
    vector spanned by the estimated sensitivity maps. Coil images produced by
    a single underlying image times smooth maps lie entirely in that 1-D
    subspace, so CSOE ≈ 0; inter-coil inconsistency (motion, phase drift)
    pushes energy into the orthogonal complement and CSOE rises.

    Single-coil cohorts return ``nan`` (the metric is undefined). Returns
    ``nan`` if ``y_kspace`` is absent.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps

    @property
    def name(self) -> str:
        return "csoe"

    higher_is_better = False

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> float:
        ctx = resolve_context(context, kwargs)
        if not ctx.has("y_kspace"):
            return NAN
        from spectramr.infrastructure.physics.fft_ops import ifft2c

        y = ctx.y_kspace
        assert y is not None
        y = y if torch.is_complex(y) else y.to(torch.complex64)
        if y.dim() != 4:
            return NAN
        num_coils = _coil_count(y)
        if num_coils < 2:
            return NAN  # single-coil — undefined

        # Per-pixel coil vectors in image domain.
        coil_imgs = ifft2c(y)  # [B, C, H, W] complex

        smaps = ctx.coil_maps
        if smaps is None:
            from spectramr.infrastructure.physics.coil_sensitivity import (
                estimate_csm_espirit,
            )

            acs = min(24, y.shape[-2], y.shape[-1])
            smaps = cast(Tensor, estimate_csm_espirit(y, num_coils, acs_size=acs))
        smaps = smaps if torch.is_complex(smaps) else smaps.to(torch.complex64)

        # V = normalised per-pixel coil vector (1-D signal subspace).
        v = smaps  # [B, C, H, W]
        vnorm = torch.sqrt((v.real**2 + v.imag**2).sum(dim=1, keepdim=True) + self.eps)
        v = v / vnorm  # unit per pixel

        # Projection of Y_coils onto span(V): (V^H y) V.
        coeff = (torch.conj(v) * coil_imgs).sum(dim=1, keepdim=True)  # [B,1,H,W]
        proj = coeff * v  # [B, C, H, W]
        ortho = coil_imgs - proj

        num = (ortho.real**2 + ortho.imag**2).sum()
        den = (coil_imgs.real**2 + coil_imgs.imag**2).sum() + self.eps
        return float((num / den).detach())


# ---------------------------------------------------------------------------
# aoqv — Acquisition-Order Quadratic Variation
# ---------------------------------------------------------------------------
@register_metric(
    "aoqv",
    requires_reference=False,
    needs=("acq_order", "y_kspace", "reconstructor"),
)
class AcquisitionOrderQuadraticVariation:
    r"""Acquisition-Order Quadratic Variation (↓).

    Running reconstruction :math:`\hat{\mathbf{x}}^{(m)}=\mathcal{R}
    (\mathbf{y}_{1:m})` over the acquisition order:

    .. math::

        \mathrm{AOQV}=\sum_{m}\lVert\hat{\mathbf{x}}^{(m+1)}-
        \hat{\mathbf{x}}^{(m)}\rVert_2^2.

    A stationary acquisition yields a bounded, smoothly-growing running
    reconstruction; a non-stationary jump (motion / spike) of magnitude
    :math:`J` between two breakpoints adds ≈\ :math:`J^2`. Evaluated at a
    coarse set of breakpoints (``num_breaks``) to stay cheap. If
    ``acq_order`` is absent, columns are visited in index order. Uses
    ``ctx.reconstructor`` when present, else the SENSE adjoint. Returns
    ``nan`` without ``y_kspace``.
    """

    def __init__(self, num_breaks: int = 8, eps: float = 1e-8) -> None:
        self.num_breaks = int(num_breaks)
        self.eps = eps

    @property
    def name(self) -> str:
        return "aoqv"

    higher_is_better = False

    def _sampled_columns(self, ctx: MetricContext, w: int) -> Tensor:
        """Acquisition order of sampled columns (acq_order if given, else index)."""
        if ctx.acq_order is not None:
            order = ctx.acq_order.flatten().long()
            return order
        # Derive sampled columns from the mask (or all columns if no mask).
        if ctx.mask is not None:
            m = ctx.mask.real if torch.is_complex(ctx.mask) else ctx.mask
            col = m.float()
            while col.dim() > 1:
                col = col.sum(dim=0)
            return (col > 0).nonzero(as_tuple=False).flatten()
        return torch.arange(w)

    def _recon_prefix(
        self,
        ctx: MetricContext,
        cols: Tensor,
        h: int,
        w: int,
    ) -> Tensor:
        y = ctx.y_kspace
        assert y is not None
        y = y if torch.is_complex(y) else y.to(torch.complex64)
        prefix_mask = torch.zeros((h, w), device=y.device)
        prefix_mask[:, cols] = 1.0
        y_pref = y * prefix_mask
        if ctx.reconstructor is not None:
            return _single_channel_complex(ctx.reconstructor(y_pref, prefix_mask, ctx.coil_maps))
        from spectramr.infrastructure.physics.fft_ops import sense_adjoint

        return _single_channel_complex(sense_adjoint(y_pref, smaps=ctx.coil_maps, mask=prefix_mask))

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> float:
        ctx = resolve_context(context, kwargs)
        if not ctx.has("y_kspace"):
            return NAN
        y = ctx.y_kspace
        assert y is not None
        h, w = y.shape[-2], y.shape[-1]
        order = self._sampled_columns(ctx, w)
        n = int(order.numel())
        if n < 2:
            return NAN

        # Coarse breakpoints over the acquisition order.
        k = min(self.num_breaks, n)
        idx = torch.linspace(1, n, steps=k).round().long().clamp(1, n)
        idx = torch.unique(idx)

        prev: Tensor | None = None
        total = 0.0
        for m in idx.tolist():
            cols = order[:m].to(y.device).long()
            xm = self._recon_prefix(ctx, cols, h, w)
            if prev is not None:
                diff = xm - prev
                total += float((diff.real**2 + diff.imag**2).sum().detach())
            prev = xm
        return total


# ---------------------------------------------------------------------------
# nse_hall — Null-Space-Energy Hallucination metric (A-8.2)
# ---------------------------------------------------------------------------
@register_metric(
    "nse_hall",
    requires_reference=True,
    needs=("mask",),
    direction="lower",
)
class NullSpaceEnergyHallucination:
    r"""Null-Space-Energy Hallucination fraction (↓).

    Decomposes the reconstruction error ``e = x̂ - x`` against the **Fourier
    sampling** operator ``A = M F`` (acquired k-space lines ``M``). The Fourier
    sampling **null space** is the set of images that change no *acquired Fourier
    line* — where a model is free to *hallucinate*. With the projector
    ``P_null = I - A⁺A = F^H (1-M) F`` (idempotent because ``M`` is a 0/1 mask and
    ``F`` is unitary),

    .. math::

        \mathrm{NSE\text{-}Hall} =
        \frac{\lVert P_{\text{null}}\,(\hat{\mathbf{x}}-\mathbf{x})\rVert_2^2}
             {\lVert \hat{\mathbf{x}}-\mathbf{x}\rVert_2^2} \in [0,1],

    the **fraction of the reconstruction error that lives in the unmeasured
    Fourier null space**. It is the orthogonal complement of the Fourier
    range/data-consistency error: together they partition the total error
    (Parseval). ``NSE-Hall → 1`` means the error is pure unacquired-line content;
    ``→ 0`` means it is confined to the measured lines. Unlike a global MSE/PSNR it
    is sensitive to *where* in the sampling geometry the error sits.

    **Scope (read this).**

    * **Single-coil** (``y = M F x``): the projector is *exact* — ``P_null`` is the
      true measurement null space, and NSE-Hall is the exact hallucination fraction.
    * **Multi-coil SENSE** (``y = M F S x``): this is a *dominant-subspace
      approximation*. The true null space is ``null(M F S)``; coil-sensitivity phase
      coupling lets a fraction of a Fourier-null image still perturb the acquired
      samples, so a Fourier-null error is partly SENSE-*measurable*. NSE-Hall
      therefore **over-counts** hallucination by that coupling fraction (empirically
      ~5-25 % depending on coil-phase diversity). It still ranks recons sensibly but
      is not operator-exact here. A true SENSE-null projector needs an iterative
      ``(MFS)⁺`` and is out of scope for a per-batch metric.

    **Not a standalone score / pairing requirement.** A near-perfect recon can have
    a high null-space *fraction* of a tiny error, and a recon can *lower* NSE-Hall
    by pushing error into the measured lines (breaking data consistency). So this is
    a hallucination *diagnostic* that MUST be read alongside a total-error metric
    (e.g. ``ndcr`` / PSNR); do not use it alone as an early-stopping / ranking
    monitor (config-audit guard backlogged — A-8.2 note).

    Full-reference; needs ``mask`` (multi-coil predictions are RSS-combined first).
    Both energies are taken over the acquirable bins only (module docstring), so
    the ratio partitions the error on the bins that could have been measured.
    Returns ``nan`` if ``mask`` is absent or the error is ~zero (a perfect
    reconstruction has no error to decompose — pitfall #20, no measurement-
    independent output).
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps

    @property
    def name(self) -> str:
        return "nse_hall"

    higher_is_better = False

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> float | Tensor:
        ctx = resolve_context(context, kwargs)
        if target is None or not ctx.has("mask"):
            return NAN
        k_pred = _null_band_spectrum(prediction, "prediction")
        k_tgt = _null_band_spectrum(target, "target")
        if k_pred.shape != k_tgt.shape:
            return NAN
        k_err = k_pred - k_tgt  # F e, complex [B,1,H,W]
        acq = _acquirable_plane(ctx.acquirable)
        # P_null e = F^H (1 - M) F e; by Parseval its energy is the unmeasured bins' error energy.
        null = _unmeasured_weight(_mask_plane(ctx.mask, k_err.device), acq)
        null_energy = (null * k_err).abs().pow(2).sum()
        total = (k_err if acq is None else acq * k_err).abs().pow(2).sum()
        # A perfect reconstruction has no error to decompose (pitfall #20).
        fraction = (null_energy / total.clamp_min(self.eps)).clamp(0.0, 1.0)
        ratio = torch.where(total >= self.eps, fraction, NAN)
        return ratio.detach()


# ---------------------------------------------------------------------------
# eta_null — Invented Null Energy (cold-diffusion trust functional T2)
# ---------------------------------------------------------------------------
@register_metric(
    "eta_null",
    requires_reference=False,
    needs=("mask",),
)
class InventedNullEnergy:
    r"""Invented Null Energy fraction :math:`\eta^{\mathrm{null}}` (↓).

    .. math::

        \eta^{\mathrm{null}} =
        \frac{\lVert(\mathbf{1}-\mathbf{M})\odot\mathbf{F}\hat{\mathbf{x}}\rVert_2}
             {\lVert\mathbf{F}\hat{\mathbf{x}}\rVert_2} \in [0,1]

    The fraction of the reconstruction's k-space energy sitting on
    **unacquired** lines — literally "how much of this image was invented".
    No-reference: needs only the sampling mask. Unlike ``nse_hall`` (which
    decomposes the *error* against a reference), this scores the output
    itself, so it deploys at inference time.

    Interpretation is calibration-relative, not absolute: every non-trivial
    image has null-band energy, so the trust read-out compares
    :math:`\eta^{\mathrm{null}}` against its clean-data law (calibration
    tier), with low ``ndcr``/:math:`\kappa_T` + anomalously high
    :math:`\eta^{\mathrm{null}}` as the confident-fabrication signature.

    Both norms run over the acquirable bins only (module docstring). A
    single-coil zero-filled image scores 0; on multi-coil SENSE images it does
    not, because the combine spreads measured energy onto unmeasured bins.

    Returns ``nan`` if ``mask`` is absent: with a fully-sampled measurement
    the value is identically 0 for every input — a measurement-independent
    constant (pitfall #20), not a score. Also ``nan`` for a zero prediction,
    which has no energy to apportion (0/0).
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps

    @property
    def name(self) -> str:
        return "eta_null"

    higher_is_better = False

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> float | Tensor:
        ctx = resolve_context(context, kwargs)
        if not ctx.has("mask"):
            return NAN
        k_pred = _null_band_spectrum(prediction, "prediction")
        assert ctx.mask is not None
        acq = _acquirable_plane(ctx.acquirable)
        null_energy = _norm(_unmeasured_weight(_mask_plane(ctx.mask, k_pred.device), acq) * k_pred)
        total = _norm(k_pred if acq is None else acq * k_pred)
        # A zero prediction has no energy to apportion: 0/0 is NaN, not 0.
        fraction = (null_energy / total.clamp_min(self.eps)).clamp(0.0, 1.0)
        ratio = torch.where(total > 0, fraction, NAN)
        return ratio.detach()


# ---------------------------------------------------------------------------
# fabrication_excess — null-band error energy (cold-diffusion H_T)
# ---------------------------------------------------------------------------
@register_metric(
    "fabrication_excess",
    requires_reference=True,
    needs=("mask",),
)
class FabricationExcess:
    r"""Fabrication Excess :math:`\mathcal{H}_T` (↓, full-reference).

    .. math::

        \mathcal{H}_T =
        \frac{\lVert(\mathbf{1}-\mathbf{M})\odot
              (\mathbf{F}\hat{\mathbf{x}}-\mathbf{F}\mathbf{x})\rVert_2}
             {\lVert\mathbf{F}\mathbf{x}\rVert_2}

    The distance from the reconstruction to the true fibre of the sampling
    operator: for the linear masking degradation the fibre through the ground
    truth is exactly "same acquired lines, anything on the complement", so the
    fibre distance is the **unacquired-line** discrepancy against the truth.
    Normalised by the truth energy on all acquirable bins (the null band alone
    can be nearly empty, which would blow the ratio up); never-acquired lines are
    in neither norm (module docstring).

    Complements ``nse_hall``: NSE-Hall reports the null-space *fraction* of
    the error (where the error sits), :math:`\mathcal{H}_T` reports its *magnitude*
    relative to the truth (how much was fabricated). A hard-DC reconstruction
    has ALL of its error in the null band (``nse_hall`` ≈ 1) yet may still
    have tiny :math:`\mathcal{H}_T`.

    Validation-tier (needs ground truth). Returns ``nan`` when ``mask`` or
    the reference is absent, or on a shape mismatch.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps

    @property
    def name(self) -> str:
        return "fabrication_excess"

    higher_is_better = False

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> float | Tensor:
        ctx = resolve_context(context, kwargs)
        if target is None or not ctx.has("mask"):
            return NAN
        k_pred = _null_band_spectrum(prediction, "prediction")
        k_tgt = _null_band_spectrum(target, "target")
        if k_pred.shape != k_tgt.shape:
            return NAN
        k_err = k_pred - k_tgt
        acq = _acquirable_plane(ctx.acquirable)
        null_err = _norm(_unmeasured_weight(_mask_plane(ctx.mask, k_err.device), acq) * k_err)
        denom = _norm(k_tgt if acq is None else acq * k_tgt) + self.eps
        return (null_err / denom).detach()


# ---------------------------------------------------------------------------
# null_band_energy_deficit — how much of the unacquired band was left empty
# ---------------------------------------------------------------------------
@register_metric(
    "null_band_energy_deficit",
    requires_reference=True,
    needs=("mask",),
    direction="lower",
)
class NullBandEnergyDeficit:
    r"""Unfilled fraction of the unacquired band's energy (↓, full-reference).

    .. math::

        \mathcal{D} = \max\!\left(0,\; 1 -
        \frac{\lVert(\mathbf{1}-\mathbf{M})\odot\mathbf{F}\hat{\mathbf{x}}\rVert_2}
             {\lVert(\mathbf{1}-\mathbf{M})\odot\mathbf{F}\mathbf{x}\rVert_2}\right)
        \in [0,1]

    On single-coil data a zero-filled reconstruction leaves the unacquired band
    empty and scores **1.0**; one carrying the truth's null-band energy scores
    **0.0**. On multi-coil SENSE images the zero-filled one scores below 1.0 by
    an amount set by the coil maps (module docstring): compare
    ``val_zf_delta_null_band_energy_deficit``, not the raw value against 1.0.
    The band is the acquirable unmeasured bins. It is the
    direct answer to "how much of what was missing did the model actually put
    back?", and it is the one direction the rest of the battery cannot see: a
    reconstruction whose null band is uniformly attenuated keeps ``ndcr`` at the
    noise floor (hard DC pins the acquired lines), keeps ``nse_hall`` near 1
    (all of its error *is* in the null band, whatever its size), and moves
    ``eta_null`` only in proportion — none of them reports the deficit itself.

    **Why the bare ratio is not what is registered.** The underlying quantity is
    two-sided: below 1 is blur, above 1 is fabrication. ``direction`` admits only
    ``"higher"``/``"lower"``, so a two-sided value registered under either label
    would be read backwards by ``metric_higher_is_better`` and by every consumer
    that resolves through it (``keep_best_n``, early stopping, the leaderboard).
    Clamping at 0 makes the registered value monotone and honest, and the
    fabrication direction keeps its existing single owner in
    :class:`FabricationExcess` (non-negotiable 17) — read the two together.

    **Scope.** Like ``eta_null`` this uses the *Fourier* sampling operator, so on
    multi-coil SENSE data it is a dominant-subspace approximation (see
    :class:`NullSpaceEnergyHallucination` for the size of that bias). Both the
    reconstruction and any baseline it is compared against cross the identical
    code, so the bias largely cancels in a ``zf_delta``.

    Returns ``nan`` when ``mask`` or the reference is absent, on a shape
    mismatch, or when the target's null band is empty (a fully-sampled
    measurement has nothing to fill — a measurement-independent constant is not
    a score, pitfall #9).
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps

    @property
    def name(self) -> str:
        return "null_band_energy_deficit"

    higher_is_better = False

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> float | Tensor:
        ctx = resolve_context(context, kwargs)
        if target is None or not ctx.has("mask"):
            return NAN
        k_pred = _null_band_spectrum(prediction, "prediction")
        k_tgt = _null_band_spectrum(target, "target")
        if k_pred.shape != k_tgt.shape:
            return NAN
        assert ctx.mask is not None
        acq = _acquirable_plane(ctx.acquirable)
        null = _unmeasured_weight(_mask_plane(ctx.mask, k_pred.device), acq)
        target_null = _norm(null * k_tgt)
        # A fully-sampled mask leaves nothing to fill, so the ratio is 0/0.
        # Report it as absent rather than as a perfect or a total deficit.
        ratio = _norm(null * k_pred) / target_null.clamp_min(self.eps)
        deficit = torch.where(target_null > self.eps, (1.0 - ratio).clamp(0.0, 1.0), NAN)
        return deficit.detach()


__all__ = [
    "AcquisitionOrderQuadraticVariation",
    "CoilSubspaceOrthogonalEnergy",
    "FabricationExcess",
    "ForwardModelRoundTripStability",
    "InventedNullEnergy",
    "NormalisedDataConsistencyResidual",
    "NullBandEnergyDeficit",
    "NullSpaceEnergyHallucination",
    "PseudoReplicaPartitionSNR",
]
