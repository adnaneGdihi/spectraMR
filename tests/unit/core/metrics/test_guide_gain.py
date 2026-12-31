"""``ring_guide_gain_*``: closed-form slopes of a guide's increment on unmeasured bins."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
import torch

from spectramr.core.metrics import guide_gain as guide
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.heldout_ring_judge import SLICES_KEY
from spectramr.core.metrics.pooled_ratio import POOLED
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.ring_power import ring_partition
from spectramr.core.metrics.sample_scores import sample_inputs

H = W = 64
NAMES = tuple(guide.GUIDE_GAIN_METRICS)
GAINS = tuple(n for n in NAMES if n.startswith(guide.STEM))
GAPS = tuple(n for n in NAMES if n.startswith(guide.GAP_STEM))


def _cn(*shape: int, g: torch.Generator, sd: float = 1.0) -> torch.Tensor:
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g)) * (
        sd / math.sqrt(2)
    )


def _case(junk: float, noise: float, seed: int, batch: int = 8):
    """``u = 0.8 (x - f0) + junk``; the target is ``x`` plus independent noise."""
    g = torch.Generator().manual_seed(seed)
    x = _cn(batch, 1, H, W, g=g)
    f0 = 0.3 * x + _cn(batch, 1, H, W, g=g, sd=0.2)
    f1 = f0 + 0.8 * (x - f0) + _cn(batch, 1, H, W, g=g, sd=junk)
    target = x + _cn(batch, 1, H, W, g=g, sd=noise)
    mask = torch.zeros(batch, 1, H, W)
    mask[..., ::4, :] = 1.0
    return f1, f0, target, mask


def _rho(f1, f0, target, mask) -> torch.Tensor:
    num, den, _ = guide.guide_gain_statistics(f1, f0, target, mask)
    return num / den


@pytest.mark.parametrize(("junk", "expected"), [(0.5, 0.72), (1.0, 0.317)])
@pytest.mark.parametrize("noise", [1.0, 3.0])
def test_slope_matches_the_closed_form_at_any_target_noise(junk, expected, noise) -> None:
    """Var(x - f0) = 0.49 + 0.04, so rho* = 0.8 * 0.53 / (0.64 * 0.53 + junk^2)."""
    closed = 0.8 * 0.53 / (0.64 * 0.53 + junk**2)
    assert closed == pytest.approx(expected, abs=2e-3)
    draws = torch.stack([_rho(*_case(junk, noise, seed)) for seed in range(20)])
    stderr = draws.std(dim=0) / math.sqrt(draws.shape[0])
    assert ((draws.mean(dim=0) - closed).abs() < 3 * stderr).all()


def test_an_increment_orthogonal_to_the_residual_reads_zero() -> None:
    values = []
    for seed in range(20):
        _, f0, target, mask = _case(0.0, 1.0, seed)
        g = torch.Generator().manual_seed(1000 + seed)
        values.append(_rho(f0 + _cn(*f0.shape, g=g), f0, target, mask))
    draws = torch.stack(values)
    stderr = draws.std(dim=0) / math.sqrt(draws.shape[0])
    assert (draws.mean(dim=0).abs() < 3 * stderr).all()


def _read(name, f1, f0, target, mask) -> float:
    ctx = MetricContext(pred_kspace=f1, pred_null_guide=f0, mask=mask)
    return float(MetricsRegistry.get(name)(f1, target, context=ctx))


@pytest.mark.parametrize("rounding", [0.0, 1e-7])
def test_an_ignored_guide_reads_a_nan_gain_and_no_gap(rounding) -> None:
    _, f0, target, mask = _case(0.5, 1.0, 0)
    f1 = f0 + rounding * _cn(*f0.shape, g=torch.Generator().manual_seed(1))
    assert all(math.isnan(_read(name, f1, f0, target, mask)) for name in GAINS)
    assert [_read(name, f1, f0, target, mask) for name in GAPS] == [0.0] * len(GAPS)


def test_the_gap_is_the_relative_error_the_guide_saves() -> None:
    f1, f0, target, mask = _case(0.5, 1.0, 0)
    rings = ring_partition(H, W, f1.device).reshape(H, W)
    for ring, name in enumerate(GAPS, start=1):
        bins = ((rings == ring) & ~mask.bool()).expand_as(f1)
        before, after = ((target - f)[bins].abs().square().sum() for f in (f0, f1))
        assert _read(name, f1, f0, target, mask) == pytest.approx(
            float((before - after) / before), rel=1e-4
        )


@pytest.mark.parametrize("strength", [1 / 3, 1.0, 3.0])
def test_the_gap_keeps_its_sign_when_the_placebo_strength_moves_the_gain(strength) -> None:
    """An unrelated guide never reads a positive gap for being weaker than what it is worth."""
    f1, _, target, mask = _case(0.5, 1.0, 0)
    f0 = f1 + strength * _cn(*f1.shape, g=torch.Generator().manual_seed(2))
    assert all(_read(name, f1, f0, target, mask) > 0 for name in GAPS)
    assert all(_read(name, f0, f1, target, mask) < 0 for name in GAPS)


def test_a_context_free_pass_reads_nan() -> None:
    assert math.isnan(MetricsRegistry.get(NAMES[0])(torch.zeros(1, 1, 8, 8), None))


def test_a_pass_with_kspace_but_no_placebo_raises() -> None:
    _, f0, target, mask = _case(0.5, 1.0, 0)
    with pytest.raises(ValueError, match="pred_null_guide"):
        MetricsRegistry.get(NAMES[0])(f0, target, context=MetricContext(pred_kspace=f0, mask=mask))


def test_measured_unacquired_and_centre_bins_do_not_count() -> None:
    """PLANTED: a large increment on each excluded set leaves every ring unchanged."""
    f1, f0, target, mask = _case(0.5, 1.0, 0)
    target[..., :4] = 0.0  # never-acquired columns
    clean = guide.guide_gain_statistics(f1, f0, target, mask)
    centre = ring_partition(H, W, f1.device).reshape(H, W) == 0
    leaks = {
        "measured": mask.bool(),
        "never_acquired": target.abs().sum(dim=(0, 1), keepdim=True) == 0,
        "centre": centre[None, None],
    }
    for where, region in leaks.items():
        leaked = f1 + 100.0 * region.expand_as(f1)
        torch.testing.assert_close(
            guide.guide_gain_statistics(leaked, f0, target, mask), clean, msg=where
        )
    assert not torch.allclose(guide.guide_gain_statistics(f1 + 100.0, f0, target, mask), clean)


def test_pooled_sums_equal_the_statistic_on_the_concatenated_batch() -> None:
    parts = [_case(0.5, 1.0, seed, batch=n) for seed, n in ((0, 2), (1, 6))]
    columns = []
    for f1, f0, target, mask in parts:
        ctx = MetricContext(pred_kspace=f1, pred_null_guide=f0, mask=mask)
        sums = guide.guide_gain_sum_columns(NAMES, f1, target, ctx)
        columns.append({k: float(v) for k, v in sums.items()})
    joined = [torch.cat(pair) for pair in zip(*parts, strict=True)]
    weights = [c[SLICES_KEY] for c in columns]
    for name in NAMES:
        assert POOLED[name] is False
        num, den = (
            sum(w * c[f"{name}_{p}"] for w, c in zip(weights, columns, strict=True)) / sum(weights)
            for p in ("num", "den")
        )
        assert num / den == pytest.approx(_read(name, *joined), rel=1e-4)


def test_reachable_from_a_cold_import_of_the_metrics_package() -> None:
    """Registered is not reachable: this process has imported the module itself."""
    code = (
        "import spectramr.core.metrics as m;"
        "from spectramr.core.metrics.registry import MetricsRegistry as R;"
        f"print(all(R.is_registered(n) for n in {NAMES!r}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"


def test_per_slice_scoring_gives_each_slice_its_own_value() -> None:
    f1, f0, target, mask = _case(0.5, 1.0, seed=0, batch=3)
    context = MetricContext(pred_kspace=f1, pred_null_guide=f0, mask=mask)
    slices = sample_inputs(f1, target, (f1, target), None, {"context": context})
    metric = guide.GUIDE_GAIN_METRICS[NAMES[0]]()
    for b, one in enumerate(slices):
        alone = MetricContext(
            pred_kspace=f1[b : b + 1], pred_null_guide=f0[b : b + 1], mask=mask[b : b + 1]
        )
        got = metric(one.predictions, one.targets, **one.kwargs)
        assert float(got) == float(metric(f1[b : b + 1], target[b : b + 1], context=alone))
