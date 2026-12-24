"""Pass values of the held-out judge: pooled numerator over pooled denominator."""

from __future__ import annotations

import logging
import math

import pytest
import torch

from spectramr.core.metrics import pooled_ratio
from spectramr.core.metrics.acquired_bin_error import acquirable_bins
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.heldout_ring_judge import judge_sum_columns
from spectramr.core.metrics.registry import MetricsRegistry

U = "ring_unsupported_power_high_unmeasured"
DEV = "ring_power_over_signal_dev_high_unmeasured"


def test_the_column_is_replaced_by_the_ratio_of_its_sums() -> None:
    cols = {f"val_{U}": 9.0, f"val_{U}_num": 3.0, f"val_{U}_den": 4.0, "val_psnr": 30.0}
    pooled_ratio.pool_ratio_columns(cols)
    assert cols[f"val_{U}"] == pytest.approx(0.75)
    assert cols["val_psnr"] == 30.0 and cols[f"val_{U}_num"] == 3.0


def test_a_deviation_metric_pools_before_taking_the_distance() -> None:
    cols = {f"val_{DEV}": 0.0, f"val_{DEV}_num": 3.0, f"val_{DEV}_den": 4.0}
    assert pooled_ratio.pool_ratio_columns(cols)[f"val_{DEV}"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [
        ("val_", "_8x"),
        ("val_", "_heldout_16x"),
        ("val_zf_", "_8x"),
        ("val_", "_measmaps_4x"),
        ("val_", "_2.5x"),
        ("", ""),
    ],
)
def test_every_prefix_and_suffix_the_validation_path_adds(prefix, suffix) -> None:
    cols = {
        f"{prefix}{U}{suffix}": 9.0,
        f"{prefix}{U}_num{suffix}": 1.0,
        f"{prefix}{U}_den{suffix}": 2.0,
    }
    assert pooled_ratio.pool_ratio_columns(cols)[f"{prefix}{U}{suffix}"] == pytest.approx(0.5)


def test_the_cascade_mean_and_the_zero_filled_delta_follow_the_pooled_rungs() -> None:
    cols = {
        f"val_{U}_4x": 9.0, f"val_{U}_num_4x": 1.0, f"val_{U}_den_4x": 2.0,
        f"val_{U}_8x": 9.0, f"val_{U}_num_8x": 3.0, f"val_{U}_den_8x": 2.0,
        f"val_{U}_mean": 9.0,
        f"val_zf_{U}_4x": 9.0, f"val_zf_{U}_num_4x": 1.0, f"val_zf_{U}_den_4x": 4.0,
        f"val_zf_delta_{U}_4x": 9.0,
    }  # fmt: skip
    pooled_ratio.pool_ratio_columns(cols)
    assert cols[f"val_{U}_mean"] == pytest.approx((0.5 + 1.5) / 2)
    assert cols[f"val_zf_delta_{U}_4x"] == pytest.approx(0.5 - 0.25)


def test_no_eligible_sample_is_nan_and_logged_once(caplog) -> None:
    pooled_ratio._logged.discard(f"val_{U}_2x")
    with caplog.at_level(logging.INFO, logger=pooled_ratio.__name__):
        for _ in range(2):
            cols = {f"val_{U}_2x": 0.1, f"val_{U}_num_2x": 0.0, f"val_{U}_den_2x": 0.0}
            assert math.isnan(pooled_ratio.pool_ratio_columns(cols)[f"val_{U}_2x"])
    assert sum("no sample in this pass" in r.message for r in caplog.records) == 1


def test_names_never_collide_with_a_longer_name() -> None:
    """``..._high_measured`` must not claim ``..._high_measured_...`` of another metric."""
    for name, rule in pooled_ratio.POOLED_RULES.items():
        for part in () if rule.composite else rule.parts:
            assert pooled_ratio._split(f"val_{name}_{part}_8x") is None
        assert pooled_ratio._split(f"val_{name}_8x") == ("val_", name, "_8x")
        # ``_measmaps`` must not read as the coherence's ``_ma`` part.
        assert pooled_ratio._split(f"val_{name}_measmaps") == ("val_", name, "_measmaps")


def test_a_flair_only_pass_is_nan_not_an_exception() -> None:
    """PLANTED: every sample lacks heldout_b; the declared two-repetition judge must not raise."""
    torch.manual_seed(0)
    z, a = (torch.randn(4, 2, 24, 24, dtype=torch.complex64) for _ in range(2))
    ctx = MetricContext(
        pred_kspace=z,
        mask=torch.ones(1, 1, 24, 24),
        heldout_a=a,
        heldout_b=torch.zeros_like(a),
        heldout_b_present=torch.zeros(4, dtype=torch.bool),
        acquirable=acquirable_bins(a),
    )
    name = "ring_unsupported_power_high_measured"
    assert math.isnan(float(MetricsRegistry.get(name)(z, None, context=ctx)))
    cols = {f"val_{name}": math.nan}
    cols.update({f"val_{k}": float(v) for k, v in judge_sum_columns([name], z, ctx).items()})
    assert math.isnan(pooled_ratio.pool_ratio_columns(cols)[f"val_{name}"])


def test_the_cascade_mean_accepts_fractional_rungs() -> None:
    cols = {
        f"val_{U}_2.5x": 9.0, f"val_{U}_num_2.5x": 1.0, f"val_{U}_den_2.5x": 4.0,
        f"val_{U}_8x": 9.0, f"val_{U}_num_8x": 3.0, f"val_{U}_den_8x": 4.0,
        f"val_{U}_mean": 9.0,
    }  # fmt: skip
    pooled_ratio.pool_ratio_columns(cols)
    assert cols[f"val_{U}_mean"] == pytest.approx((0.25 + 0.75) / 2)


def test_a_part_without_its_slice_count_is_not_weighted() -> None:
    rows = [{f"val_{U}_num": 1.0}, {f"val_{U}_num": 3.0}]
    assert pooled_ratio.part_mean(f"val_{U}_num", rows) is None
    rows = [
        {f"val_{U}_num": 1.0, "val_heldout_judge_slices": 3.0},
        {f"val_{U}_num": 3.0, "val_heldout_judge_slices": 1.0},
    ]
    assert pooled_ratio.part_mean(f"val_{U}_num", rows) == pytest.approx(1.5)
    assert pooled_ratio.part_mean("val_psnr", rows) is None


def test_a_pooled_column_without_its_sums_raises_instead_of_keeping_the_batch_mean() -> None:
    """PLANTED: the silent fallback -- a per-batch mean of ratios left under the pooled name."""
    with pytest.raises(pooled_ratio.MissingSumsError, match="no _num/_den"):
        pooled_ratio.pool_ratio_columns({f"val_{U}_8x": 0.3})
    with pytest.raises(pooled_ratio.MissingSumsError, match="no per-rung"):
        pooled_ratio.pool_ratio_columns({f"val_{U}_mean": 0.3})
    composite = "heldout_slope_dev_unmeasured"
    with pytest.raises(pooled_ratio.MissingSumsError):
        pooled_ratio.pool_ratio_columns({f"val_{composite}": 0.3})
    assert pooled_ratio.pool_ratio_columns({f"val_{U}": 0.3}, strict=False) == {f"val_{U}": 0.3}


def test_every_existing_ratio_column_is_the_pooled_value_bit_for_bit() -> None:
    """The rule table keeps each ``_num``/``_den`` name's finaliser exactly ``pooled_value``."""
    from spectramr.core.metrics.heldout_selector import COMPOSITES

    g = torch.Generator().manual_seed(0)
    cols: dict[str, float] = {}
    for name in pooled_ratio.POOLED:
        num, den = (float(v) for v in torch.randn(2, generator=g))
        cols.update({f"val_{name}_8x": 0.0, f"val_{name}_num_8x": num, f"val_{name}_den_8x": den})
    out = pooled_ratio.pool_ratio_columns(dict(cols), strict=False)
    for name, deviation in pooled_ratio.POOLED.items():
        expected = pooled_ratio.pooled_value(
            cols[f"val_{name}_num_8x"], cols[f"val_{name}_den_8x"], deviation
        )
        got = out[f"val_{name}_8x"]
        assert got == expected or (math.isnan(expected) and math.isnan(got))
    # The selector composite on finite constituents: (|1/2 - 1| + |3/2 - 1| + |5/4 - 1|) / 3.
    (selector, constituents), = COMPOSITES.items()  # fmt: skip
    cols = {f"val_{selector}_8x": 0.0}
    for c, (num, den) in zip(constituents, [(1.0, 2.0), (3.0, 2.0), (5.0, 4.0)], strict=True):
        cols.update({f"val_{c}_8x": 0.0, f"val_{c}_num_8x": num, f"val_{c}_den_8x": den})
    out = pooled_ratio.pool_ratio_columns(cols)
    assert out[f"val_{selector}_8x"] == (0.5 + 0.5 + 0.25) / 3


def _sampler_batch(slices: int, seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def cn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, dtype=torch.complex64, generator=g)

    x = cn(slices, 2, 32, 32)
    mu = 0.5 * (x + cn(slices, 2, 32, 32))  # the posterior mean of x, so b(mu) is about 1
    mask = torch.zeros(slices, 1, 32, 32)
    mask[..., ::4] = 1.0
    free = mask == 0
    return {
        "mu": mu, "mask": mask, "free": free, "members": mu + 1.5 * cn(3, slices, 2, 32, 32) * free,
        "a": x + 0.7 * cn(slices, 2, 32, 32), "b": x + 0.7 * cn(slices, 2, 32, 32),
    }  # fmt: skip


def test_the_pooled_coherence_gap_equals_the_direct_formula() -> None:
    """Two batches of 3 and 1 slices, averaged per sample as train.py does, then pooled."""
    from spectramr.core.metrics.heldout_sampler_judge import sampler_sum_columns
    from spectramr.core.metrics.ring_power import ring_partition

    name = "ring_coherence_gap_mid2"
    batches = [_sampler_batch(3, 0), _sampler_batch(1, 1)]
    rows = []
    for t in batches:
        ctx = MetricContext(
            mask=t["mask"], pred_kspace=t["mu"], heldout_a=t["a"], heldout_b=t["b"],
            members=t["members"], mu=t["mu"], residual_free=t["free"], residual_gate=t["free"],
        )  # fmt: skip
        rows.append((t["mu"].shape[0], sampler_sum_columns([name], ctx)))
    total = sum(n for n, _ in rows)
    cols = {f"val_{k}": sum(n * float(r[k]) for n, r in rows) / total for k in rows[0][1]}
    cols[f"val_{name}"] = 0.0
    pooled = pooled_ratio.pool_ratio_columns(cols)[f"val_{name}"]

    cat = {k: torch.cat([b[k] for b in batches], dim=1 if k == "members" else 0) for k in batches[0]}
    ring = (ring_partition(32, 32, torch.device("cpu")) == 2).reshape(32, 32)
    sel = cat["free"][:, 0] & ring

    def inner(u: torch.Tensor, v: torch.Tensor) -> float:
        return float((u.conj() * v).real.sum(dim=-3)[..., sel].sum().double())

    k, mu, a, b = cat["members"], cat["mu"], cat["a"], cat["b"]
    ab = inner(a, b)
    h_k = (inner(k, a.expand_as(k)) / 3) / math.sqrt(inner(k, k) / 3 * ab)
    h_mu2 = inner(mu, a) ** 2 / (inner(mu, mu) * ab)
    assert abs(inner(mu, a) / inner(mu, mu) - 1) <= 0.05
    assert pooled == pytest.approx(h_k - h_mu2, abs=1e-5)


def test_the_sampler_selector_pools_each_ring_then_averages_and_needs_a_calibrated_mean() -> None:
    name = "heldout_sampler_spread_dev_unmeasured"
    spreads = {"mid1": (2.0, 2.0), "mid2": (3.0, 2.0), "high": (1.0, 2.0)}  # 1, 1.5, 0.5
    cols: dict[str, float] = {f"val_{name}": 0.0}
    for ring, (dd, cx) in spreads.items():
        cols.update({f"val_{name}_dd_{ring}": dd, f"val_{name}_cx_{ring}": cx})
        cols.update({f"val_{name}_ma_{ring}": 1.0, f"val_{name}_mm_{ring}": 1.02})
        cols[f"val_{name}_gn_{ring}"] = 10.0
    out = pooled_ratio.pool_ratio_columns(dict(cols))
    assert out[f"val_{name}"] == pytest.approx((0.0 + math.log(1.5) + math.log(2.0)) / 3)
    cols[f"val_{name}_mm_high"] = 1.3  # PLANTED: b = 0.77 in one ring voids the selector
    assert math.isnan(pooled_ratio.pool_ratio_columns(dict(cols))[f"val_{name}"])


def test_a_ring_closed_over_the_pass_is_left_out_of_the_selector_and_counted() -> None:
    """PLANTED: a ring gated shut on every slice pooled dd = cross = 0 and voided the pass."""
    name, closed = "heldout_sampler_spread_dev_unmeasured", "heldout_sampler_rings_closed"
    cols: dict[str, float] = {f"val_{name}": 0.0, f"val_{closed}": 0.0}
    for ring, (dd, cx, fn) in {"mid1": (0.0, 0.0, 0.0), "mid2": (3.0, 2.0, 5.0),
                               "high": (1.0, 2.0, 5.0)}.items():  # fmt: skip
        ma, mm = (0.0, 0.0) if fn == 0 else (1.0, 1.02)
        cols.update({f"val_{name}_dd_{ring}": dd, f"val_{name}_cx_{ring}": cx})
        cols.update({f"val_{name}_ma_{ring}": ma, f"val_{name}_mm_{ring}": mm})
        cols.update({f"val_{name}_gn_{ring}": fn, f"val_{closed}_gn_{ring}": fn})
    out = pooled_ratio.pool_ratio_columns(dict(cols))
    assert out[f"val_{name}"] == pytest.approx((math.log(1.5) + math.log(2.0)) / 2)
    assert out[f"val_{closed}"] == 1.0
    # PLANTED: mid1 opened by the data but emptied by calibration (dd = cross = 0) voids it.
    cols[f"val_{name}_gn_mid1"] = cols[f"val_{closed}_gn_mid1"] = 5.0
    out = pooled_ratio.pool_ratio_columns(dict(cols))
    assert math.isnan(out[f"val_{name}"]) and out[f"val_{closed}"] == 0.0
    for ring in ("mid1", "mid2", "high"):
        cols[f"val_{name}_gn_{ring}"] = cols[f"val_{closed}_gn_{ring}"] = 0.0
    out = pooled_ratio.pool_ratio_columns(dict(cols))
    assert math.isnan(out[f"val_{name}"]) and out[f"val_{closed}"] == 3.0
