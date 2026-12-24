"""Stage A residual: cells, gate, free support and the draw (SPEC_PHASE6_STAGE_A.md §8)."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.metrics.ring_power import RING_PARTITION, ring_partition
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.diffusion.null_space_residual import (
    OPEN_RINGS,
    cell_label,
    check_residual_support,
    draw_null_space_residual,
    free_bins,
    ring_gap_cells,
    ring_snr_gate,
)
from spectramr.models.diffusion.residual_scales import kappa_key, resolve_residual_scale
from tests.unit.models.diffusion import _stage_a_toy as toy

B, C, H, W = 2, 3, 32, 32
EDGES = (1, 2, 4)


def _line_mask(cols: list[int], batch: int = B) -> torch.Tensor:
    mask = torch.zeros(batch, 1, H, W)
    mask[..., cols] = 1.0
    return mask


def _maps(support: torch.Tensor | None = None) -> torch.Tensor:
    g = torch.Generator().manual_seed(3)
    s = torch.randn(B, C, H, W, generator=g, dtype=torch.complex64)
    if support is not None:
        s = s * support
    rss = s.abs().pow(2).sum(1, keepdim=True).sqrt()
    return torch.where(rss > 0, s / rss.clamp_min(1e-12), torch.zeros_like(s))


def _uniform_scale(kappa: float = 1.0, zero: str | None = None) -> object:
    labels = [cell_label(c, EDGES) for c in range(len(RING_PARTITION) * len(EDGES))]
    table = {kappa_key(lb, "T1", 8.0): (0.0 if lb == zero else kappa) for lb in labels}
    return resolve_residual_scale("calibrated_gaussian", kappa=table, gap_edges=EDGES)


def _setup(cols: list[int], zero: str | None = None, never: int | None = None):
    mask = _line_mask(cols)
    acquirable = torch.ones(B, 1, H, W)
    if never is not None:
        acquirable[..., never] = 0.0
    cells = ring_gap_cells(mask, -1, EDGES)
    gate = torch.ones(B, len(RING_PARTITION), dtype=torch.bool)
    scale = _uniform_scale(zero=zero).scale(None, cells, ["T1"] * B, 8.0, torch.ones(B))
    free = free_bins(mask, acquirable, gate, cells, scale)
    return mask, cells, scale, free


def test_a_residual_on_a_measured_or_never_acquired_bin_raises() -> None:
    _, _, _, open_free = _setup([10, 16, 17, 22])
    _, _, scale, free = _setup([10, 16, 17, 22], never=8)
    assert open_free[:, 16, 8].all() and not free[:, :, 8].any()  # (16, 8) sits in "high"
    residual = draw_null_space_residual(scale, _maps(), free, torch.Generator().manual_seed(0))
    check_residual_support(residual, free)
    assert residual.abs().sum() > 0
    for col in (16, 8):  # a measured line of M_t, then the never-acquired line
        planted = residual.clone()
        planted[0, 1, 16, col] = 1e-3
        with pytest.raises(ValueError, match="outside its free support"):
            check_residual_support(planted, free)


def test_the_premask_field_lies_in_the_range_of_the_coil_maps() -> None:
    support = (ring_partition(H, W, torch.device("cpu")).view(H, W) < 4).to(torch.complex64)
    smaps = _maps(support)
    scale = torch.rand(B, H, W, generator=torch.Generator().manual_seed(1))
    field = draw_null_space_residual(
        scale, smaps, torch.ones(B, H, W, dtype=torch.bool), torch.Generator().manual_seed(2)
    )
    image = (smaps.conj() * ifft2c(field)).sum(dim=1, keepdim=True)  # S-adjoint
    again = fft2c(smaps * image)  # S-forward
    assert torch.allclose(again, field, atol=1e-5)


def test_outer_ring_and_zero_kappa_cells_get_exactly_zero() -> None:
    _, cells, scale, free = _setup([15, 16], zero="mid2/gap1")
    residual = draw_null_space_residual(scale, _maps(), free, torch.Generator().manual_seed(4))
    ring = ring_partition(H, W, torch.device("cpu")).view(H, W)
    zero_cell = cells == RING_PARTITION.index("mid2") * len(EDGES) + 1
    assert zero_cell.any()
    per_bin = residual.abs().amax(dim=1)
    assert torch.count_nonzero(per_bin[:, ring == RING_PARTITION.index("outer")]) == 0
    assert torch.count_nonzero(per_bin[:, ring == RING_PARTITION.index("centre")]) == 0
    assert torch.count_nonzero(per_bin[zero_cell]) == 0
    assert torch.count_nonzero(per_bin[cells == RING_PARTITION.index("high") * len(EDGES)]) > 0


def test_tau_above_every_snr_gives_exactly_zero() -> None:
    mask = _line_mask([14, 15, 16, 17])
    y = torch.randn(B, C, H, W, generator=torch.Generator().manual_seed(5), dtype=torch.complex64)
    gate = ring_snr_gate(y * mask, mask, torch.full((B,), 0.5), tau=1e9)
    assert not gate.any()
    cells = ring_gap_cells(mask, -1, EDGES)
    scale = _uniform_scale().scale(None, cells, ["T1"] * B, 8.0, torch.ones(B))
    free = free_bins(mask, torch.ones(B, 1, H, W), gate, cells, scale)
    residual = draw_null_space_residual(scale, _maps(), free, torch.Generator().manual_seed(6))
    assert torch.count_nonzero(residual) == 0


def test_the_gate_is_the_snr_formula_and_closes_a_ring_with_no_measured_bin() -> None:
    mask = torch.zeros(1, 1, H, W)
    mask[..., 5:28, 16] = 1.0  # |ky| <= 11: column 16 misses the outer ring (|ky| >= 12)
    y = torch.full((1, C, H, W), 0.3 + 0.4j, dtype=torch.complex64)  # |y|^2 = 0.25
    sigma = torch.tensor([0.25])  # sigma^2 = 1/16, so SNR = 0.25 * 16 - 1 = 3
    ring = ring_partition(H, W, torch.device("cpu")).view(H, W)
    has_bin = [bool(((mask[0, 0] > 0) & (ring == j)).any()) for j in range(len(RING_PARTITION))]
    assert has_bin[RING_PARTITION.index("outer")] is False
    assert ring_snr_gate(y, mask, sigma, tau=2.9)[0].tolist() == has_bin
    assert not ring_snr_gate(y, mask, sigma, tau=3.1).any()


def test_cells_close_measured_lines_and_bucket_the_gap() -> None:
    cells = ring_gap_cells(_line_mask([16], batch=1), -1, EDGES)[0]
    ring = ring_partition(H, W, torch.device("cpu")).view(H, W)
    assert (cells[:, 16] == -1).all()
    for col, bucket in ((17, 0), (15, 0), (18, 1), (19, 1), (20, 2), (31, 2)):
        open_rows = torch.isin(ring[:, col], torch.tensor(OPEN_RINGS))
        assert (cells[open_rows, col] == ring[open_rows, col] * 3 + bucket).all()
        assert (cells[~open_rows, col] == -1).all()
    rows = ring_gap_cells(_line_mask([16], batch=1).transpose(-1, -2), -2, EDGES)[0]
    assert torch.equal(rows, cells.T)


@pytest.mark.parametrize("bad", [(), (0, 2), (2, 2), (1, 2.5), (True,)])
def test_illegal_gap_edges_raise(bad) -> None:
    with pytest.raises(ValueError, match="gap_edges"):
        ring_gap_cells(_line_mask([16]), -1, bad)


def test_illegal_line_dim_tau_and_sigma_raise() -> None:
    mask = _line_mask([16])
    y = torch.ones(B, C, H, W, dtype=torch.complex64)
    with pytest.raises(ValueError, match="line_dim"):
        ring_gap_cells(mask, None, EDGES)
    for tau in (0.0, -1.0, float("inf"), True):
        with pytest.raises(ValueError, match="tau"):
            ring_snr_gate(y, mask, torch.ones(B), tau)
    with pytest.raises(ValueError, match="estimate"):
        ring_snr_gate(y, mask, None, 1.0)
    with pytest.raises(ValueError, match="noise_sigma"):
        ring_snr_gate(y, mask, torch.zeros(B), 1.0)


# --- port check: the PR-A0 toy's figures transfer to the production code ---------------------


@pytest.fixture(scope="module")
def toy_eval() -> dict:
    return toy.evaluation_set()


def _toy_cells(measured_cols: list[int]) -> torch.Tensor:
    """``stage_a_toy.ring_gap_cells`` with the production edges, verbatim."""
    a, b = toy._grids()
    ring = torch.bucketize(
        torch.sqrt(a**2 + b**2),
        torch.tensor((2.0, 4.0, 8.0, 12.0), dtype=torch.float64),
        right=True,
    )
    gap = (torch.arange(W)[:, None] - torch.tensor(measured_cols)[None, :]).abs().min(1).values
    bucket = torch.bucketize(gap, torch.tensor(toy.GAP_EDGES[1:]), right=True)
    cell = ring * len(toy.GAP_EDGES) + bucket[None, :]
    closed = (gap[None, :] < toy.GAP_EDGES[0]) | ~torch.isin(ring, torch.tensor((1, 2, 3)))
    return torch.where(closed, torch.full_like(cell, -1), cell)


def test_port_cells_and_gate_are_the_toys(toy_eval: dict) -> None:
    cells = ring_gap_cells(toy_eval["mask"], -1, toy.GAP_EDGES)
    assert torch.equal(cells[0], _toy_cells(toy_eval["measured_cols"]))
    sigma = torch.full((toy.N_EVAL,), toy_eval["sigma_s2"] ** 0.5, dtype=torch.float64)
    gate = ring_snr_gate(toy_eval["y1"], toy_eval["mask"], sigma, toy.TAU)
    opened = {name: float(gate[:, j].double().mean()) for j, name in enumerate(RING_PARTITION)}
    assert opened == pytest.approx(toy.GATE_OPEN, abs=1e-12)


def test_port_spread_ratios_reproduce_the_toy(toy_eval: dict) -> None:
    mask, n = toy_eval["mask"], toy.N_EVAL
    sigma = torch.full((n,), toy_eval["sigma_s2"] ** 0.5, dtype=torch.float64)
    cells = ring_gap_cells(mask, -1, toy.GAP_EDGES)
    gate = ring_snr_gate(toy_eval["y1"], mask, sigma, toy.TAU)
    kappa = {kappa_key(k, "T1", 8.0): v for k, v in toy.KAPPA.items()}
    for cell in range(len(RING_PARTITION) * len(toy.GAP_EDGES)):
        kappa.setdefault(kappa_key(cell_label(cell, toy.GAP_EDGES), "T1", 8.0), 0.0)
    provider = resolve_residual_scale("calibrated_gaussian", kappa=kappa, gap_edges=toy.GAP_EDGES)
    scale = provider.scale(toy_eval["mu"], cells, ["T1"] * n, 8.0, sigma)
    free = free_bins(mask, torch.ones(n, 1, H, W), gate, cells, scale)
    gen = torch.Generator().manual_seed(toy.SEED_EVAL + 1)
    spread = torch.zeros(len(RING_PARTITION), dtype=torch.float64)
    ring = ring_partition(H, W, torch.device("cpu")).view(H, W)
    onehot = torch.nn.functional.one_hot(ring.flatten(), len(RING_PARTITION)).double()
    for _ in range(toy.N_MEMBERS):
        r = draw_null_space_residual(scale, toy_eval["smaps"], free, gen)
        check_residual_support(r, free)
        spread += (r.abs().double().pow(2).sum(1).reshape(n, -1) @ onehot).sum(0) / toy.N_MEMBERS
    mu, ya, yb = toy_eval["mu"], toy_eval["ya"], toy_eval["yb"]
    cross = ((ya - mu).conj() * (yb - mu)).real.sum(1) * free
    cross_ring = (cross.reshape(n, -1) @ onehot).sum(0)
    for name, expected in toy.SPREAD_RATIO.items():
        j = RING_PARTITION.index(name)
        assert float(spread[j] / cross_ring[j]) == pytest.approx(expected, rel=0.03), name
    for name in ("centre", "outer"):
        assert spread[RING_PARTITION.index(name)] == 0.0
