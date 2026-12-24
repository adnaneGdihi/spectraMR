"""The sampler judge's sums on the report's exact Gaussian toy (REPORT section 8.2).

Rings here are the toy's own (low, mid, high, outer), passed as an explicit membership, so the
report's table is reproduced: texture high-ring spread 5.68, coherence 0.321 against
H(mu)^2 = 0.560.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.core.metrics.heldout_sampler_judge import KINDS
from spectramr.core.metrics.heldout_sampler_sums import (
    ROW,
    add_measurement_noise,
    ring_energy_scores,
    ring_membership,
    sampler_statistics,
)

from .sampler_toy import TOY_RINGS, toy_posterior

HIGH = TOY_RINGS.index("high")
JUDGED = [TOY_RINGS.index(r) for r in ("mid", "high", "outer")]


def _sums(members, mu=None, free=None, energy=None):
    t = toy_posterior()
    return sampler_statistics(
        members,
        t["mu"] if mu is None else mu,
        t["heldout_a"],
        t["heldout_b"],
        t["mask"],
        t["free"] if free is None else free,
        gate=t["free"],
        membership=t["membership"],
        energy_members=energy,
    )


def _value(sums, kind, ring):
    _, _, parts, finalise = KINDS[kind]
    return float(finalise(parts(sums, ring)))


def _h_mu_squared(sums, ring):
    ma, mm, ab = (sums[ROW[r], ring] for r in ("f_ma", "f_mm", "f_ab"))
    return float(ma**2 / (mm * ab))


def test_the_exact_sample_has_spread_one_and_no_coherence_gap() -> None:
    sums = _sums(toy_posterior()["sample"][None])
    for ring in JUDGED:
        assert 0.8 <= _value(sums, "spread", ring) <= 1.25
        assert abs(_value(sums, "coherence", ring)) < 0.02
        assert _value(sums, "sample_power", ring) == pytest.approx(1.0, abs=0.05)


def test_planted_texture_reproduces_the_report_table() -> None:
    sums = _sums(toy_posterior()["texture"][None])
    assert _value(sums, "spread", HIGH) == pytest.approx(5.68, rel=0.02)
    assert _h_mu_squared(sums, HIGH) == pytest.approx(0.560, abs=0.005)
    assert _value(sums, "coherence", HIGH) + _h_mu_squared(sums, HIGH) == pytest.approx(
        0.321, abs=0.005
    )
    assert _value(sums, "coherence", HIGH) == pytest.approx(-0.239, abs=0.01)
    assert _value(sums, "sample_power", HIGH) == pytest.approx(3.04, rel=0.02)


def test_members_equal_to_the_mean_have_zero_spread() -> None:
    t = toy_posterior()
    sums = _sums(t["mu"][None])
    for ring in JUDGED:
        assert _value(sums, "spread", ring) == 0.0
        assert _value(sums, "spread_log_dev", ring) == float("inf")


def test_planted_overscaled_mean_reads_slope_077_and_no_coherence() -> None:
    t = toy_posterior()
    mu = t["mu"] * 1.3
    sums = _sums(t["sample"][None] - t["mu"][None] + mu[None], mu=mu)
    for ring in JUDGED:
        slope = float(sums[ROW["f_ma"], ring] / sums[ROW["f_mm"], ring])
        assert slope == pytest.approx(1 / 1.3, abs=0.01)
        assert torch.isnan(torch.tensor(_value(sums, "coherence", ring)))


def _pairs(t, kind):
    return torch.stack([t[kind], t[f"{kind}2"]])


def test_energy_score_with_measurement_noise_ranks_the_exact_sample_above_texture() -> None:
    t = toy_posterior()
    scores = {}
    for kind in ("sample", "texture"):
        members = _pairs(t, kind)
        noisy = add_measurement_noise(members, t["noise_factor"], torch.Generator().manual_seed(1))
        scores[kind] = _value(_sums(members, energy=noisy), "energy", HIGH)
    assert scores["sample"] < scores["texture"]


def test_planted_energy_score_without_noise_prefers_texture() -> None:
    t = toy_posterior()
    scores = {
        kind: _sums(_pairs(t, kind), energy=_pairs(t, kind)) for kind in ("sample", "texture")
    }
    for ring in JUDGED:
        assert _value(scores["texture"], "energy", ring) < _value(scores["sample"], "energy", ring)


def test_a_half_gated_ring_pools_its_open_slices_only() -> None:
    t = toy_posterior()
    high = t["membership"][:, HIGH].bool().reshape(1, 1, 1, -1)
    gated = torch.zeros(t["mu"].shape[0], 1, 1, 1, dtype=torch.bool)
    gated[::2] = True
    closed = gated & high
    members = torch.where(closed, t["mu"], t["sample"])[None]
    free = t["free"] & ~closed
    gated_sums = _sums(members, free=free)
    gap = _value(gated_sums, "coherence", HIGH)
    odd = slice(1, None, 2)
    open_only = sampler_statistics(
        t["sample"][odd][None], t["mu"][odd], t["heldout_a"][odd], t["heldout_b"][odd],
        t["mask"][odd], t["free"][odd], gate=t["free"][odd], membership=t["membership"],
    )  # fmt: skip
    spread = _value(gated_sums, "spread", HIGH)
    assert spread == pytest.approx(_value(open_only, "spread", HIGH), rel=1e-6), "spread pools open"
    assert gap == pytest.approx(_value(open_only, "coherence", HIGH), abs=0.05)
    assert abs(gap) < 0.05
    all_slices = _value(_sums(members), "coherence", HIGH)
    assert abs(all_slices - gap) > 0.05, "pooling the gated slices too must move the gap"


def test_energy_score_closed_forms() -> None:
    y = torch.zeros(1, 1, 1, 4, dtype=torch.complex64)
    members = torch.zeros(2, 1, 1, 1, 4, dtype=torch.complex64)
    members[0, ..., 0], members[1, ..., 0] = 3.0, -3.0
    weight = torch.ones(1, 4, 1, dtype=torch.float64)
    # mean |X - y| = 3, pairwise |X1 - X2| = 6 counted twice over N(N-1) = 2 -> 3 - 6/2.
    assert float(ring_energy_scores(members, y, weight)) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="at least 2 members"):
        ring_energy_scores(members[:1], y, weight)


def test_measurement_noise_has_the_factor_covariance() -> None:
    factor = torch.tensor([[2.0, 0.0], [1.0, 1.0]], dtype=torch.complex128)
    zeros = torch.zeros(4000, 1, 2, 8, 8, dtype=torch.complex128)
    noise = add_measurement_noise(zeros, factor, torch.Generator().manual_seed(0))
    flat = noise.permute(2, 0, 1, 3, 4).reshape(2, -1)
    cov = flat @ flat.conj().T / flat.shape[1]
    assert torch.allclose(cov, factor @ factor.conj().T, atol=0.05)


def test_ring_membership_matches_the_ring_power_partition() -> None:
    from spectramr.core.metrics.ring_power import ring_partition

    membership = ring_membership(32, 32, torch.device("cpu"))
    partition = ring_partition(32, 32, torch.device("cpu"))
    for ring in range(3):
        assert torch.equal(membership[:, ring].bool(), partition == ring + 1)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("members", lambda t: t["sample"]),  # [B, C, H, W]: no member axis
        ("members", lambda t: t["sample"][None, :-1]),  # wrong B
        ("mu", lambda t: t["mu"][:-1]),
        ("free", lambda t: t["free"][:-1]),
    ],
)
def test_a_misshapen_reference_raises_instead_of_being_reshaped(field, bad) -> None:
    """PLANTED: a reshape would read a [B, ...] or wrong-B tensor as some other finite number."""
    t = toy_posterior()
    kwargs = {"members": t["sample"][None], "mu": t["mu"], "free": t["free"], field: bad(t)}
    with pytest.raises(ValueError):
        sampler_statistics(
            kwargs["members"], kwargs["mu"], t["heldout_a"], t["heldout_b"], t["mask"],
            kwargs["free"], gate=t["free"], membership=t["membership"],
        )  # fmt: skip


def test_the_noise_is_drawn_on_the_generator_device() -> None:
    members = torch.zeros(2, 1, 1, 2, 2, dtype=torch.complex64)
    first = add_measurement_noise(members, torch.eye(1), torch.Generator().manual_seed(5))
    second = add_measurement_noise(members, torch.eye(1), torch.Generator().manual_seed(5))
    assert torch.equal(first, second) and first.abs().sum() > 0
