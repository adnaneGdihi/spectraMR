"""The calibration sums recover a gap-varying planted kappa through the A2 draw (SPEC §8).

Coil maps are Gaussian blobs with phase ramps (4 coils, 128 x 128). ``TIGHT``: width H/5-H/3.3,
so the k-space amplitude kernel has std 0.5-0.8 bins (a +-3 std extent of 3-5 bins), and ramps up
to +-0.5 bin. ``WIDE``: width H/8-H/4 and ramps up to +-2 bins. Jackknife groups are single
slices, as the pass's one-slice batches give. With buckets 1-2 lines wide, about half of a cell's unit energy lands in its
neighbours, which is what biases the per-cell ratio and what the NNLS fit undoes.
"""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.infrastructure.calibration.residual_calibration import (
    MAX_REL_SE,
    UNIT_PART,
    CalibrationKey,
)
from spectramr.infrastructure.calibration.residual_calibration_fit import (
    KAPPA_UNCERTAIN,
    NNLS_ZERO,
    fit_residual_calibration,
)
from spectramr.infrastructure.calibration.residual_calibration_sums import (
    add_sums,
    calibration_support,
    cell_calibration_sums,
    finalize_sums,
    unit_spread_matrix,
)
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.diffusion.null_space_residual import (
    N_RINGS,
    draw_null_space_residual,
    open_cells,
)
from spectramr.models.diffusion.residual_scales import CalibratedGaussianScale

EDGES = (1, 2, 4)
SIGMA = 0.1
R = 8.0
KAPPA_BY_GAP = {"gap0": 0.5, "gap1": 1.5, "gap2": 4.0}
N_CELLS = N_RINGS * len(EDGES)


def _key(contrasts=("T1",), size=128) -> CalibrationKey:
    return CalibrationKey(
        "ab" * 32, 8, contrasts, (R,), EDGES, 4, "raw", 1.0, "equispaced", (size, size)
    )


#: ``(narrowest width / H, width span / H, ramp span in bins)`` of the coil-map blobs.
TIGHT = (1 / 5, 1 / 10, 1.0)
#: Wide kernels: width H/8-H/4 and ramps up to +-2 bins, cond(U) ~ 1200 and 41-76 % leakage.
WIDE = (1 / 8, 1 / 8, 4.0)


def _maps(g, slices: int, coils: int, size: int, shape=TIGHT) -> torch.Tensor:
    y = torch.arange(size)[:, None] - size / 2
    x = torch.arange(size)[None, :] - size / 2
    centre = (torch.rand(slices, coils, 2, generator=g) - 0.5) * size * 0.6
    width = size * (shape[0] + torch.rand(slices, coils, 1, 1, generator=g) * shape[1])
    ramp = (torch.rand(slices, coils, 2, generator=g) - 0.5) * shape[2]
    dist2 = (y - centre[..., 0, None, None]) ** 2 + (x - centre[..., 1, None, None]) ** 2
    phase = 2 * math.pi * (ramp[..., 0, None, None] * y + ramp[..., 1, None, None] * x) / size
    return (torch.exp(-dist2 / (2 * width**2)) * torch.exp(1j * phase)).to(torch.complex64)


def _batch(*, slices: int = 64, size: int = 128, coils: int = 4, seed: int = 0, shape=TIGHT):
    """Truth ``x = mu + r`` with ``r`` the provider's draw, and two noisy repetitions of it."""
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(slices, 1, size, size)
    mask[..., ::8] = 1
    mask[..., size // 2 - 4 : size // 2 + 4] = 1
    smaps = _maps(g, slices, coils, size, shape)
    mu = fft2c(smaps * torch.randn(slices, 1, size, size, dtype=torch.complex64, generator=g))
    sigma = torch.full((slices,), SIGMA)
    cells, free = calibration_support(
        mask, torch.ones_like(mask), mu * mask, sigma, line_dim=-1, gap_edges=EDGES, gate_tau=1.0
    )
    truth = {k: KAPPA_BY_GAP[k.split("/")[1]] for k in _key(size=size).cell_keys()}
    scale = CalibratedGaussianScale(truth, EDGES).scale(mu, cells, ["T1"] * slices, R, sigma)
    x = mu + draw_null_space_residual(scale, smaps, free, g)

    def noise():
        return SIGMA * torch.randn(x.shape, dtype=torch.complex64, generator=g)

    unit = unit_spread_matrix(
        smaps, cells, free, sigma, gap_edges=EDGES, to_scoring_basis=lambda t: t
    )
    return {
        "mu": mu, "a": x + noise(), "b": x + noise(), "unit": unit, "mask": mask, "free": free,
        "cells": cells, "truth": truth, "smaps": smaps, "sigma": sigma, "size": size,
    }  # fmt: skip


def _groups(batch: dict, *, contrast: str = "T1", present=None, groups: int = 64, batches: int = 4):
    """Jackknife groups by subject: ``groups`` subjects of consecutive slices (default one slice
    each), fed in ``batches`` batches that cut across subjects."""
    slices = batch["mu"].shape[0]
    present = torch.ones(slices) if present is None else present
    subject = [f"sub-{row * groups // slices:03d}" for row in range(slices)]
    total: dict = {}
    for rows in torch.arange(slices).chunk(batches):
        sums = cell_calibration_sums(
            *(batch[k][rows] for k in ("mu", "a", "b", "unit", "mask", "free", "cells", "sigma")),
            contrast=[contrast] * len(rows), group=[subject[r] for r in rows.tolist()],
            accel=R, gap_edges=EDGES, present=present[rows],
        )  # fmt: skip
        add_sums(total, sums)
    return finalize_sums(total)


def _sums(batch: dict) -> dict[str, float]:
    total: dict[str, float] = {}
    for group in _groups(batch).values():
        for k, v in group.items():
            total[k] = total.get(k, 0.0) + v
    return total


def _fit(batch: dict, **kwargs):
    key = _key(size=batch["size"])
    return fit_residual_calibration(
        _groups(batch, **kwargs), key, calibration_index_path="c.json", grouping_unit="subject"
    )


@pytest.fixture(scope="module")
def batch():
    return _batch()


def test_nnls_recovers_a_gap_varying_kappa_to_ten_percent_in_every_cell(batch):
    calibration = _fit(batch)
    assert not calibration.closed_reason
    for cell, kappa in calibration.kappa.items():
        assert kappa == pytest.approx(batch["truth"][cell], rel=0.10), cell


def test_wide_maps_close_every_cell_they_cannot_identify_and_recover_the_rest():
    """cond(U) ~ 330 at 64 slices: no open cell's joint estimate may be more than 25 % off.

    The delivered kappa absorbs closed neighbours' leakage (spread, not kappa, is what Stage A
    delivers), so the identifiability claim is checked on ``kappa_joint``."""
    wide = _batch(shape=WIDE)
    calibration = _fit(wide)
    opened = [c for c in calibration.kappa if c not in calibration.closed_reason]
    assert opened and len(opened) < len(calibration.kappa)
    for cell, truth in wide["truth"].items():
        reason = calibration.closed_reason.get(cell)
        if reason is None:
            assert calibration.kappa_joint[cell] == pytest.approx(truth, rel=0.25), cell
        else:
            assert reason.startswith((KAPPA_UNCERTAIN, NNLS_ZERO)), (cell, reason)
    assert calibration.max_rel_se == MAX_REL_SE
    assert set(calibration.kappa_se_joint) == set(calibration.kappa)
    assert set(calibration.kappa_joint) <= set(calibration.kappa_se_joint)
    assert set(calibration.kappa_se) == set(opened)
    for cell in opened:
        assert calibration.kappa_se[cell] <= MAX_REL_SE * calibration.kappa[cell], cell


def test_the_per_cell_ratio_is_biased_by_the_map_leak(batch):
    """The fit this replaces: sum cross over the energy landing in the cell is off by > 30%."""
    sums = _sums(batch)
    errors = []
    for cell, truth in batch["truth"].items():
        landing = sum(v for k, v in sums.items() if k.startswith(f"{cell}|{UNIT_PART}"))
        errors.append(abs(sums[f"{cell}|cross"] / landing / truth - 1))
    assert max(errors) > 0.30


def test_the_unit_spread_is_the_expected_power_of_the_draw():
    """Monte Carlo mean of the A2 draw's landing energy, through a coil mixing basis."""
    g = torch.Generator().manual_seed(1)
    small = _batch(slices=2, size=32, coils=3, seed=1)
    mix = torch.randn(3, 3, dtype=torch.complex64, generator=g)

    def basis(t):
        return torch.einsum("cd,bdhw->bchw", mix, t)

    cells, free, sigma = small["cells"], small["free"], small["sigma"]
    unit = unit_spread_matrix(
        small["smaps"], cells, free, sigma, gap_edges=EDGES, to_scoring_basis=basis
    )
    index = cells.reshape(2, -1).clamp_min(0)
    for i, cell in enumerate(open_cells(EDGES)[:4]):
        draws = 2000
        power = torch.zeros(2, cells[0].numel(), dtype=torch.float64)
        for _ in range(draws):
            d = basis(
                draw_null_space_residual(
                    sigma[:, None, None] * (cells == cell), small["smaps"], free, g
                )
            )
            power += d.abs().square().sum(dim=1).flatten(1).double() * free.reshape(2, -1)
        mc = torch.zeros(2, unit.shape[1], dtype=torch.float64).scatter_add_(
            1, index, power / draws
        )
        landing = unit[..., i].sum(dim=0)
        hit = landing > 0.05 * landing.max()
        torch.testing.assert_close(mc.sum(dim=0)[hit], landing[hit], rtol=0.05, atol=0.0)


def test_the_sigma_check_reads_one_for_noise_of_the_stated_sigma(batch):
    sigma_check = _fit(batch).sigma_check
    assert {k.split("/")[0] for k in sigma_check} == {"centre", "mid1", "mid2", "high", "outer"}
    for ring, ratio in sigma_check.items():
        assert ratio == pytest.approx(1.0, rel=0.05), ring


def test_absent_repetitions_drop_their_slices(batch):
    present = torch.zeros(batch["mu"].shape[0])
    present[:10] = 1
    # Every cell then falls under MIN_CELL_SLICES, and an all-closed table is not written.
    with pytest.raises(ValueError, match=r"every calibration cell closed.*10 slice\(s\)"):
        _fit(batch, present=present)


def test_the_support_is_closed_where_the_gate_is_closed(batch):
    mask = batch["mask"]
    _, free = calibration_support(
        mask, torch.ones_like(mask), torch.zeros_like(batch["mu"]), batch["sigma"],
        line_dim=-1, gap_edges=EDGES, gate_tau=1.0,
    )  # fmt: skip
    assert not bool(free.any())


def test_contrasts_outside_the_key_are_refused(batch):
    with pytest.raises(ValueError, match="outside the CalibrationKey"):
        _fit(batch, contrast="T2")


def test_wide_maps_deliver_a_draw_time_spread_of_one_beside_a_closed_neighbour():
    """A closed cell draws nothing: the delivered kappa must reproduce cross without its leak."""
    wide = _batch(shape=WIDE)
    calibration = _fit(wide)
    sums = _sums(wide)
    cells = list(calibration.kappa)
    labels = ["/".join(c.split("/")[:2]) for c in cells]
    delivered = [i for i, c in enumerate(cells) if c not in calibration.closed_reason]
    assert delivered and len(delivered) < len(cells)
    kappa = torch.tensor([calibration.kappa[cells[i]] for i in delivered], dtype=torch.float64)
    unit = torch.tensor(
        [[sums[f"{cells[o]}|{UNIT_PART}{labels[i]}"] for i in delivered] for o in delivered],
        dtype=torch.float64,
    )
    cross = torch.tensor([sums[f"{cells[o]}|cross"] for o in delivered], dtype=torch.float64)
    torch.testing.assert_close(unit @ kappa / cross, torch.ones_like(cross), rtol=0.05, atol=0)
    # The same through A2's draw: the provider's scale (0 in closed cells), landing energy.
    g = torch.Generator().manual_seed(7)
    slices, cell_map = wide["mu"].shape[0], wide["cells"]
    scale = CalibratedGaussianScale(calibration.kappa, EDGES).scale(
        wide["mu"], cell_map, ["T1"] * slices, R, wide["sigma"]
    )
    index = cell_map.reshape(slices, -1).clamp_min(0)
    landing = torch.zeros(N_CELLS, dtype=torch.float64)
    draws = 8
    for _ in range(draws):
        r = draw_null_space_residual(scale, wide["smaps"], wide["free"], g)
        power = r.abs().square().sum(dim=1).flatten(1).double() * wide["free"].reshape(slices, -1)
        landing += (
            torch.zeros(slices, N_CELLS, dtype=torch.float64).scatter_add_(1, index, power).sum(0)
        )
    opened = open_cells(EDGES)
    spread = torch.stack([landing[opened[i]] / draws / cross[j] for j, i in enumerate(delivered)])
    torch.testing.assert_close(spread, torch.ones_like(spread), rtol=0.05, atol=0)


def test_rows_of_one_subject_in_two_batches_form_one_group(batch):
    by_subject = _groups(batch, groups=16, batches=2)
    in_one_batch = _groups(batch, groups=16, batches=1)
    assert set(by_subject) == {f"sub-{i:03d}" for i in range(16)}
    shared = [r for r in range(batch["mu"].shape[0]) if r * 16 // 64 == 7]
    assert len(shared) == 4  # sub-007 straddles the cut between the two batches of 32 rows
    for subject, sums in in_one_batch.items():
        for name, value in sums.items():
            assert by_subject[subject][name] == pytest.approx(value, rel=1e-9, abs=1e-9)
