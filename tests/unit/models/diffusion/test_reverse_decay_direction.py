"""The readout-side balance of the ``per_sample_directional`` envelope."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess
from spectramr.models.diffusion.reverse_decay import (
    fit_decay_envelope,
)
from spectramr.models.diffusion.reverse_decay_bound import (
    bound_bins_by_decay,
)
from spectramr.models.diffusion.reverse_decay_direction import side_balance
from spectramr.models.diffusion.reverse_hooks import prepare_reverse
from tests.unit.models.diffusion import _reverse_phantom as P

pytestmark = pytest.mark.unit
N, COILS, RATIO = 64, 4, 1.3
OFFSET = torch.arange(N) - N // 2


def lopsided(gain: float = 4.0, seed: int = 0) -> torch.Tensor:
    """``|k|^-1`` complex noise whose positive readout side is ``gain`` times louder in amplitude."""
    gen = torch.Generator().manual_seed(seed)
    radius = torch.sqrt(OFFSET[:, None] ** 2 + OFFSET[None] ** 2.0).clamp_min(1.0)
    side = torch.where(OFFSET > 0, gain, 1.0)
    return torch.randn(2, 2 * COILS, N, N, generator=gen) * 100.0 / radius * side


def row_mask() -> torch.Tensor:
    mask = torch.zeros(2, 1, N, N)
    mask[..., [*range(28, 37), 8, 16, 22, 44, 50, 58], :] = 1.0
    return mask


def fit(k, mask, line_dim=-2, **kw):
    return fit_decay_envelope(
        k * mask, mask.expand_as(k), log_scaled=False, pooled=False, axis="radial",
        directional_lines=line_dim, noise=torch.tensor(1e-2), **kw,
    )  # fmt: skip


def test_the_balance_reads_the_louder_side_and_keeps_the_pair_energy() -> None:
    k, mask = lopsided(), row_mask()
    power = k.square().sum(1, keepdim=True) / COILS
    g2 = side_balance(power, mask > 0, -2).g2[:, 0, 0]
    assert g2.shape == (2, N)
    # 16 : 1 in power, away from the centre where the window mixes the sides.
    assert torch.allclose(g2[:, 40:60].mean(1), torch.full((2,), 32 / 17), rtol=0.02)
    assert torch.allclose(g2[:, 5:25].mean(1), torch.full((2,), 2 / 17), rtol=0.3)
    mirror = (N - torch.arange(N)) % N
    assert torch.allclose(g2 + g2[:, mirror], torch.full((2, N), 2.0), atol=1e-5)


def test_energy_written_on_the_quiet_side_is_removed_and_the_truth_is_kept() -> None:
    """PLANTED: the mirrored spectrum has the right energy at every ``|k|``, so the radial
    envelope lets it through; only the direction shows it is wrong."""
    k, mask = lopsided(), row_mask()
    wrong = torch.roll(k.flip(-1), 1, -1)
    quiet = (1 - mask) * (OFFSET < -8)

    def excess(line_dim):
        out, _ = bound_bins_by_decay(
            wrong, fit(k, mask, line_dim), mask, ratio=RATIO, log_scaled=False
        )
        return float((out.square() * quiet).sum() / (k.square() * quiet).sum())

    assert excess(None) > 8 and excess(-2) < 2.5
    kept, divisor = bound_bins_by_decay(k, fit(k, mask), mask, ratio=RATIO, log_scaled=False)
    assert float((kept - k).norm() / k.norm()) < 0.05
    assert divisor.shape == (2, 1, N, N) and bool((divisor >= 1).all())
    assert torch.equal(kept * mask, k * mask)


def test_columns_are_the_transposed_rows() -> None:
    k, mask = lopsided(), row_mask()
    rows, columns = fit(k, mask, -2), fit(k.mT.contiguous(), mask.mT.contiguous(), -1)
    assert torch.allclose(columns.rms_map, rows.rms_map.mT, rtol=1e-4)


def test_a_balanced_spectrum_keeps_the_radial_envelope() -> None:
    k, mask = lopsided(gain=1.0), row_mask()
    ratio = fit(k, mask).rms_map / fit(k, mask, None).rms_map
    ratio = ratio[torch.isfinite(ratio)]
    assert float((ratio - 1).abs().mean()) < 0.1


def test_the_loop_resolves_the_name_with_the_masks_own_line_dimension() -> None:
    proc, target = P.process(8.0), P.kspace()
    mask = P.mask(proc)
    sampler = P.sampler(
        P.Oracle(target, proc), "replace_freeze_dc", decay_envelope="per_sample_directional"
    )
    decay = prepare_reverse(sampler, target * mask, mask.expand_as(target), eps=1e-8).decay
    assert decay.axis.name == "radial" and decay.balance.line_dim == -2
    assert decay.balance.g2.shape == (target.shape[0], 1, 1, P.W)


def test_a_point_mask_is_refused() -> None:
    """PLANTED: a point mask has no whole line to compare the sides of, and ran as rows."""
    proc = KSpaceUndersamplingProcess(
        num_timesteps=P.T,
        base_acceleration=1.0,
        max_acceleration=8.0,
        center_fraction=0.08,
        mask_type="gaussian",
    )
    target = P.kspace()
    sampler = P.sampler(
        P.Oracle(target, proc), "replace_freeze_dc", decay_envelope="per_sample_directional"
    )
    with pytest.raises(ValueError, match="2-D points"):
        prepare_reverse(sampler, target, torch.ones_like(target), eps=1e-8)


def test_the_bound_has_a_finite_gradient() -> None:
    k, mask = lopsided(), row_mask()
    x = (10 * k * mask).requires_grad_()
    out, _ = bound_bins_by_decay(x, fit(k, mask), mask, ratio=RATIO, log_scaled=False)
    out.square().sum().backward()
    assert bool(torch.isfinite(x.grad).all())
