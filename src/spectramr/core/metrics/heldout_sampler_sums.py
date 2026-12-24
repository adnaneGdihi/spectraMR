r"""Per-ring sums of a stochastic k-space sampler judged against two unread repetitions.

The sampler delivers :math:`N` members :math:`k_i=\mu+r_i` around one mean :math:`\mu`; the
residual :math:`r_i` lives on the free bins only (unmeasured, acquirable, gate open). With
:math:`\langle u,v\rangle=\operatorname{Re}\sum\bar u v` (coil-summed) and held-out repetitions
:math:`y_a, y_b`, :func:`sampler_statistics` returns, per ring, the sums every
``heldout_sampler_judge`` metric is a function of. Member sums are averaged over members, and
every sum is weighted by ``heldout_b_present`` and summed over slices, so a pass pools them as a
ratio of sums over slices x members.

Bin sets: ``U`` is the unmeasured acquirable bins (acquirable read off ``heldout_a``, as the
held-out ring judge reads it); ``free`` is ``U`` restricted to ``residual_free``. A slice whose
gate closed a ring has no free bin there, so a free-bin sum pools the open slices only.
``g_n`` counts ``U`` restricted to ``residual_gate``, the support before kappa: what the data
opened, which a calibration that closed cells cannot shrink.
"""

from __future__ import annotations

import torch
from torch import Tensor

from spectramr.core.metrics.acquired_bin_error import _measured, acquirable_bins
from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.core.metrics.ring_power import RINGS, _edges, _radius

#: Rows of :func:`sampler_statistics`. ``u_*`` over ``U``, ``f_*`` over the free bins; ``kk`` is
#: the member-mean power, ``dd`` the member-mean power of ``k - mu``, ``ka`` the member-mean
#: ``<k, y_a>``; ``es`` the per-slice energy score summed over eligible slices, ``es_n`` their
#: count (a slice with at least one ``U`` bin in the ring); ``g_n`` the data-gated bin count.
FEATURES: tuple[str, ...] = (
    "u_kk", "u_ab", "u_n", "f_dd", "f_kk", "f_ka", "f_ab", "f_ma", "f_mb", "f_mm", "f_n", "g_n",
    "es", "es_n",
)  # fmt: skip
ROW: dict[str, int] = {name: i for i, name in enumerate(FEATURES)}


def ring_membership(height: int, width: int, device: torch.device) -> Tensor:
    """``[H*W, len(RINGS)]`` float one-hot of each bin's judged ring (mid1, mid2, high)."""
    slot = torch.bucketize(_radius(height, width, device), _edges(device), right=True) - 1
    slot = torch.where((slot >= 0) & (slot < len(RINGS)), slot, torch.full_like(slot, len(RINGS)))
    return torch.nn.functional.one_hot(slot, len(RINGS) + 1)[:, : len(RINGS)].to(torch.float32)


def add_measurement_noise(
    members: Tensor, factor: Tensor, generator: torch.Generator | None
) -> Tensor:
    """``members + factor @ eps`` with fresh ``eps ~ CN(0, I)`` per member, coil and bin.

    ``factor`` is ``[B, C, C]`` or ``[C, C]``: one repetition's noise in the scoring basis.
    """
    # Drawn on the generator's device (a CPU sampler generator), so a seed gives the same noise
    # on every GPU family. Complex randn: E|eps|^2 = 1 per element.
    device = generator.device if generator is not None else members.device
    eps = torch.randn(members.shape, generator=generator, dtype=members.dtype, device=device)
    eps = eps.to(members.device)
    factor = factor.to(device=members.device, dtype=members.dtype)
    eq = "cd,nbdhw->nbchw" if factor.dim() == 2 else "bcd,nbdhw->nbchw"
    return members + torch.einsum(eq, factor, eps)


def check_noise_factor(
    heldout_a: Tensor, heldout_b: Tensor, mask: Tensor, factor: Tensor, *, tolerance: float = 0.1
) -> Tensor:
    """Per-coil ``<|y_a - y_b|^2> / 2`` on the unmeasured acquirable bins over ``diag(F F^H)``.

    ``y_a - y_b`` is the difference of two noise draws, so each ratio is 1 when ``factor`` is
    one repetition's noise in the frame and scale of the repetitions. A check to run once when
    the factor is built (it syncs), not per batch.

    Raises:
        ValueError: a ratio outside ``1 +- tolerance``, or no unmeasured acquirable bin.
    """
    a, b = _as_complex_image(heldout_a), _as_complex_image(heldout_b)
    unmeasured = (acquirable_bins(a) & ~_measured(mask, a)).to(torch.float64)  # [B, H, W]
    per_slice = unmeasured.sum(dim=(-2, -1))
    if float(per_slice.sum()) == 0:
        raise ValueError("no unmeasured acquirable bin to check the noise factor on.")
    diff = (a - b).abs().square().to(torch.float64) * unmeasured[:, None]
    measured = diff.sum(dim=(0, 2, 3)) / (2 * per_slice.sum())
    power = factor.abs().square().sum(dim=-1).to(device=a.device, dtype=torch.float64)
    power = power.expand(a.shape[0], -1) if power.dim() == 1 else power
    expected = (power * per_slice[:, None]).sum(dim=0) / per_slice.sum()
    ratio = measured / expected
    if bool(((ratio - 1).abs() > tolerance).any()):
        raise ValueError(
            f"member_noise_factor does not match the repetitions' noise: per-coil "
            f"<|a-b|^2>/2 over diag(F F^H) = {[round(float(r), 3) for r in ratio]}, outside "
            f"1 +- {tolerance}. Map the factor with to_raw_basis and the repetitions' scale."
        )
    return ratio


def ring_energy_scores(members: Tensor, reference: Tensor, weight: Tensor) -> Tensor:
    r"""``[B, R]`` fair energy score of ``members`` against ``reference`` per slice and ring.

    :math:`\frac1N\sum_i\|X_i-y\|-\frac{1}{2N(N-1)}\sum_{i\ne j}\|X_i-X_j\|` with the Euclidean
    norm over coils and the bins ``weight`` ([B, H*W, R], 0/1) selects. Lower is better.
    """
    n = members.shape[0]
    if n < 2:
        raise ValueError(f"the energy score needs at least 2 members, got {n}.")
    flat = members.flatten(-2)  # [N, B, C, HW]
    to_ref = (flat - reference.flatten(-2)).abs().square().sum(dim=2).to(weight.dtype)
    first = torch.einsum("nbk,bkr->nbr", to_ref, weight).sqrt().mean(dim=0)
    i, j = torch.triu_indices(n, n, offset=1, device=members.device)
    pairs = (flat[i] - flat[j]).abs().square().sum(dim=2).to(weight.dtype)  # [P, B, HW]
    spread = torch.einsum("pbk,bkr->pbr", pairs, weight).sqrt().sum(dim=0)
    return first - spread / (n * (n - 1))


def as_member_stack(members: Tensor, like: Tensor) -> Tensor:
    """``[N, B, C, H, W]`` complex members in ``like``'s dtype; raises on any other layout."""
    if members.dim() != 5:
        raise ValueError(f"members must be [N, B, C, H, W], got {tuple(members.shape)}.")
    k = members
    if not torch.is_complex(k):  # real/imag interleaved channels
        k = _as_complex_image(k.flatten(0, 1)).unflatten(0, members.shape[:2])
    if k.shape[1:] != like.shape:
        raise ValueError(f"members {tuple(k.shape)} do not stack [N, *{tuple(like.shape)}].")
    return k.to(like.dtype)


def sampler_statistics(
    members: Tensor,
    mu: Tensor,
    heldout_a: Tensor,
    heldout_b: Tensor,
    mask: Tensor,
    free: Tensor,
    *,
    gate: Tensor,
    present: Tensor | None = None,
    membership: Tensor | None = None,
    energy_members: Tensor | None = None,
) -> Tensor:
    """``[len(FEATURES), R]`` sums over the slices ``present`` marks (all when None).

    Args:
        members: ``[N, B, C, H, W]`` complex sampler members.
        mu: ``[B, C, H, W]`` their mean (the one network call).
        heldout_a, heldout_b: ``[B, C, H, W]`` unread repetitions.
        mask: The rung's measured support.
        free: ``[B, 1, H, W]`` (or ``[B, H, W]``) bins the residual may occupy.
        gate: ``free``'s shape: those bins before kappa (what the data gate opened).
        membership: ``[H*W, R]`` ring one-hot; default :func:`ring_membership`.
        energy_members: the members the energy score reads (with measurement noise added);
            None leaves ``es`` and ``es_n`` at 0.
    """
    a, b, m = (_as_complex_image(t) for t in (heldout_a, heldout_b, mu))
    k = as_member_stack(members, a)
    batch, _, height, width = a.shape
    if m.shape != a.shape or b.shape != a.shape:
        raise ValueError(f"mu {tuple(m.shape)} / heldout_b {tuple(b.shape)} != {tuple(a.shape)}.")
    free = free if free.dim() == 4 else free.unsqueeze(1)
    gate = gate if gate.dim() == 4 else gate.unsqueeze(1)
    for name, t in (("residual_free", free), ("residual_gate", gate)):
        if tuple(t.shape) != (batch, 1, height, width):
            raise ValueError(f"{name} {tuple(t.shape)} is not [B, 1, H, W] of {a.shape}.")
    if membership is None:
        membership = ring_membership(height, width, a.device)
    unmeasured = (acquirable_bins(a) & ~_measured(mask, a)).reshape(batch, -1)
    open_bins = unmeasured & free.reshape(batch, -1).to(device=a.device, dtype=torch.bool)
    gated = unmeasured & gate.reshape(batch, -1).to(device=a.device, dtype=torch.bool)
    u, f, g = (t.to(torch.float64) for t in (unmeasured, open_bins, gated))

    def inner(x: Tensor, y: Tensor) -> Tensor:
        return (x.conj() * y).real.sum(dim=-3).reshape(*x.shape[:-3], -1).to(torch.float64)

    k_power, k_a = inner(k, k).mean(dim=0), inner(k, a.expand_as(k)).mean(dim=0)
    a_b = inner(a, b)
    rows = {
        "u_kk": k_power * u,
        "u_ab": a_b * u,
        "u_n": u,
        "f_dd": inner(k - m, k - m).mean(dim=0) * f,
        "f_kk": k_power * f,
        "f_ka": k_a * f,
        "f_ab": a_b * f,
        "f_ma": inner(m, a) * f,
        "f_mb": inner(m, b) * f,
        "f_mm": inner(m, m) * f,
        "f_n": f,
        "g_n": g,
    }
    ring = membership.to(device=a.device, dtype=torch.float64)
    stacked = torch.stack([rows[name] for name in FEATURES[:-2]], dim=1)
    per_slice = torch.matmul(stacked, ring)  # one GEMM: [B, F, R]
    if energy_members is None:
        energy = torch.zeros(batch, 2, ring.shape[1], dtype=torch.float64, device=a.device)
    else:
        e = as_member_stack(energy_members, a)
        weight = u[:, :, None] * ring[None]
        scores = ring_energy_scores(e, a, weight).to(torch.float64)
        eligible = (per_slice[:, ROW["u_n"]] > 0).to(torch.float64)
        energy = torch.stack([scores * eligible, eligible], dim=1)
    per_slice = torch.cat([per_slice, energy], dim=1)
    if present is None:
        weight_b = torch.ones(batch, dtype=torch.float64, device=a.device)
    else:
        weight_b = present.to(device=a.device, dtype=torch.float64).reshape(batch)
    return (per_slice * weight_b[:, None, None]).sum(dim=0)


__all__ = [
    "FEATURES",
    "ROW",
    "add_measurement_noise",
    "as_member_stack",
    "check_noise_factor",
    "ring_energy_scores",
    "ring_membership",
    "sampler_statistics",
]
