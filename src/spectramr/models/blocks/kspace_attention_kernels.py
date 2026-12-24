"""Shared kernels for the k-space attention blocks.

One home for the pieces several attention blocks compute identically, so the
grid, off-grid and wavelet variants cannot drift into computing different things
under one name (non-negotiable 17): support-restricted linear attention, its
phase-encode distance bias and normalisation over the acquired support. Mask
alignment and the conjugate-pair token subsample live in
:mod:`spectramr.models.blocks.kspace_grid_geometry`.

Layout facts these kernels rely on: the acquisition mask selects whole
phase-encode COLUMNS, so the PE axis is ``W`` (dim -1) and readout is ``H``;
every encoder level is a centre crop of k-space with unchanged ``delta k`` and DC
at ``N // 2``, so a column distance means the same physical ``delta k`` at every
level.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
from torch import nn

from spectramr.models.blocks.kspace_grid_geometry import conjugate_partner


def _at_least_single(t):
    """Promote a floating or complex tensor to at least float32 / complex64; never demote."""
    if not isinstance(t, torch.Tensor) or not (t.is_floating_point() or t.is_complex()):
        return t
    floor = torch.complex64 if t.is_complex() else torch.float32
    return t.to(torch.promote_types(t.dtype, floor))


def _float32_kernel(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """Run a linear-attention kernel in float32 and return the value dtype.

    The key sums grow as ``O(N)`` and pass the fp16 maximum near a 128^2 grid,
    and complex-half matmuls have no kernel, so under fp16 autocast these sums
    are computed with autocast off in float32 / complex64.
    """

    @functools.wraps(fn)
    def wrapper(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *args, **kwargs):
        out_dtype = v.dtype
        with torch.autocast(device_type=q.device.type, enabled=False):
            up = [_at_least_single(t) for t in (q, k, v)]
            args = tuple(_at_least_single(a) for a in args)
            kwargs = {key: _at_least_single(a) for key, a in kwargs.items()}
            out = fn(*up, *args, **kwargs)
        return out.to(out_dtype)

    return wrapper


@_float32_kernel
def masked_linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    observed: torch.Tensor | None,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Linear attention on ``[B, heads, head_dim, N]``, restricted to a support.

    The mask enters the key SUM rather than an ``[N, N]`` score matrix, which is
    the only form that fits a 200k-sample trajectory or a 256^2 grid.

    Args:
        q: Positive query features.
        k: Positive key features; zeroed off ``observed`` here, so a caller
            cannot pass an unmasked key that survives.
        v: Values, real or complex.
        observed: 1 where acquired; broadcast over the flat ``N`` axis. ``None``
            means every bin.
        eps: Denominator floor.

    Returns:
        ``[B, heads, head_dim_v, N]``.
    """
    if observed is not None:
        k = k * observed.reshape(observed.shape[0], 1, 1, -1)
    # The denominator stays REAL: it is the row normaliser (and, off-grid, the
    # learned density compensation), so it must not rotate the phase it divides.
    denominator = torch.einsum("bhdn,bhd->bhn", q, k.sum(dim=-1)).unsqueeze(2)
    denominator = denominator.clamp_min(eps)
    if torch.is_complex(v):
        # Real features against a real (Re, Im) view of v: no complex upcast of q and k.
        kv = torch.einsum("bhdn,bhenc->bhdec", k, torch.view_as_real(v))
        numerator = torch.einsum("bhdn,bhdec->bhenc", q, kv).contiguous()
        return torch.view_as_complex(numerator) / denominator
    kv = torch.einsum("bhdn,bhen->bhde", k, v)
    return torch.einsum("bhdn,bhde->bhen", q, kv) / denominator


@_float32_kernel
def sample_density_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    observed: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Linear attention normalised over SAMPLES rather than over queries.

    :func:`masked_linear_attention` divides each query by the kernel mass it
    sees, which makes its output a weighted AVERAGE. Gridding is a
    density-compensated SUM -- the weight belongs to the sample, not to the grid
    point. Measured with an exact Gaussian on a radial trajectory, the average
    form does not converge at any width while the sum form reaches 1.3x the fixed
    Kaiser-Bessel adjoint. ``c_j = m_j / sum_j' <phi(k_j), phi(k_j')> m_j'`` is
    one Pipe-Menon iteration; a duplicated sample halves each copy's weight.

    Args:
        q: ``[B, H, D, M]`` query features over ``M`` grid points.
        k: ``[B, H, D, N]`` key features over ``N`` samples.
        v: ``[B, H, C, N]`` sample values, real or complex.
        observed: ``[B, N]``, 1 where acquired. It enters the DENSITY sum too:
            a dropped spoke must not crowd its neighbours.
        eps: Floor on the density, for a sample no other sample reaches.
    """
    mask = observed.reshape(observed.shape[0], 1, 1, -1).to(k.dtype)
    k_masked = k * mask
    # Density is a REAL geometric property; a complex one would rotate the data.
    density = torch.einsum("bhdn,bhd->bhn", k_masked, k_masked.sum(dim=-1))
    weights = (mask.squeeze(2) / density.clamp_min(eps)).unsqueeze(2)
    if torch.is_complex(v):
        q, k_masked, weights = q.to(v.dtype), k_masked.to(v.dtype), weights.to(v.dtype)
    kv = torch.einsum("bhdn,bhen->bhde", k_masked * weights, v)
    return torch.einsum("bhdn,bhde->bhen", q, kv)


def pe_distance_kernel(width: int, slope: torch.Tensor) -> torch.Tensor:
    """``[heads, W, W]`` multiplicative bias ``(1 + |u - w|) ** (-slope_h)``.

    The exponential of the additive log-bias ``-slope * log(1 + |d|)``: smooth in
    the column distance, so the same parameters serve every encoder width.
    """
    pos = torch.arange(width, device=slope.device, dtype=slope.dtype)
    dist = (pos[:, None] - pos[None, :]).abs()
    return torch.exp(-slope.reshape(-1, 1, 1) * torch.log1p(dist))


@_float32_kernel
def pe_biased_linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    observed: torch.Tensor,
    slope: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """:func:`masked_linear_attention` with keys weighted by PE-column distance.

    The weight of key ``j`` for query ``i`` is
    ``phi(q_i) . phi(k_j) * (1 + |w_i - w_j|) ** (-slope)``, which prefers the
    nearest acquired lines the way GRAPPA does. Because the bias depends only on
    the column, the key sums are first reduced per column and then mixed by the
    ``[W, W]`` kernel -- exact, and O(N d e + W^2 d e) rather than O(N^2).

    Args:
        q, k: ``[B, heads, D, H*W]`` positive features (row-major flat grid).
        v: ``[B, heads, E, H*W]`` values, real or complex.
        observed: ``[B, 1, H, W]``, 1 where acquired.
        slope: ``[heads]`` non-negative decay exponents.
        eps: Denominator floor.
    """
    b, h, d, n = q.shape
    height, width = observed.shape[-2:]
    kernel = pe_distance_kernel(width, slope).to(q.dtype)
    q5 = q.reshape(b, h, d, height, width)
    k5 = (k * observed.reshape(observed.shape[0], 1, 1, -1)).reshape(b, h, d, height, width)
    v5 = v.reshape(b, h, -1, height, width)
    k_mix = torch.einsum("huw,bhdw->bhdu", kernel, k5.sum(dim=3))
    denominator = torch.einsum("bhdru,bhdu->bhru", q5, k_mix).unsqueeze(2)
    if torch.is_complex(v):
        q5, k5, kernel = q5.to(v.dtype), k5.to(v.dtype), kernel.to(v.dtype)
    kv = torch.einsum("huw,bhwde->bhude", kernel, torch.einsum("bhdrw,bherw->bhwde", k5, v5))
    numerator = torch.einsum("bhdru,bhude->bheru", q5, kv)
    out = numerator / denominator.clamp_min(eps).to(numerator.real.dtype)
    return out.reshape(b, h, -1, n)


def masked_complex_rms(
    x: torch.Tensor, observed: torch.Tensor, gain: torch.Tensor, eps: float
) -> torch.Tensor:
    """``ComplexRMSNorm`` whose power mean runs over the acquired bins only.

    Zero-filled bins would otherwise pull the scale down by the acceleration
    factor. One real scalar per sample keeps the normaliser phase-equivariant.
    """
    real, imag = x[:, 0::2], x[:, 1::2]
    power = ((real * real + imag * imag) * observed).sum(dim=(1, 2, 3), keepdim=True)
    count = observed.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1.0) * real.shape[1]
    scale = torch.rsqrt(power / count + eps) * gain.view(1, -1, 1, 1)
    return torch.stack([real * scale, imag * scale], dim=2).flatten(1, 2)


class MaskedInstanceNorm2d(nn.Module):
    """Affine instance norm whose statistics come from the acquired bins only.

    ``InstanceNorm2d`` over a zero-filled spectrum moves its mean and variance
    with the acceleration factor; restricting the moments to ``observed`` makes
    them a property of the measured data. Parameter names match
    ``nn.InstanceNorm2d(affine=True)``; an all-ones support reproduces it.
    """

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        """Normalise ``[B, C, H, W]`` with moments over ``observed`` ``[B, 1, H, W]``."""
        count = observed.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
        mean = (x * observed).sum(dim=(-2, -1), keepdim=True) / count
        var = ((x - mean).square() * observed).sum(dim=(-2, -1), keepdim=True) / count
        y = (x - mean) * torch.rsqrt(var + self.eps)
        return y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


@torch.no_grad()
def stratified_conjugate_subsample(
    flat_idx: torch.Tensor, height: int, width: int, cap: int, seed: int
) -> torch.Tensor:
    """At most ``cap`` of ``flat_idx``, spread over every row, conjugate pairs kept.

    Pairs ``{i, partner(i)}`` are the sampling unit, so a selected bin always
    arrives with its Hermitian partner. Within each row the pairs are drawn in a
    seeded random order, and the global order sorts by *fractional rank within
    the row*, so every row that holds a pair is represented before any row gets
    a second one (needs ``cap >= 2 * rows``) and columns are drawn uniformly
    rather than on a stride. Deterministic for a given ``seed``; runs once per
    shape on the host. Returns sorted flat indices on ``flat_idx``'s device.
    """
    if flat_idx.numel() <= cap:
        return flat_idx
    device = flat_idx.device
    idx = flat_idx.cpu()
    reps = torch.unique(torch.minimum(idx, conjugate_partner(idx, height, width)))
    budget = max(1, cap // 2)
    if reps.numel() > budget:
        gen = torch.Generator().manual_seed(seed)
        shuffled = reps[torch.randperm(reps.numel(), generator=gen)]
        rows = shuffled // width
        order = torch.argsort(rows, stable=True)
        counts = torch.bincount(rows, minlength=height)
        starts = torch.cumsum(counts, 0) - counts
        rank = torch.empty_like(rows)
        rank[order] = torch.arange(rows.numel()) - starts[rows[order]]
        key = rank.double() / counts[rows].double()
        reps = shuffled[torch.argsort(key, stable=True)[:budget]]
    chosen = torch.cat([reps, conjugate_partner(reps, height, width)])
    return torch.unique(chosen).to(device)
