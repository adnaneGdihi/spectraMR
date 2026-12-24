"""``ring_input_noise_gain_*``: closed-form gains on two repetitions of one noisy slice.

``y_r = x + n_r``. A model that scales its input reads its scale in every ring; the target-leak
optimum ``(1 - 1/K) m + y / K`` reads ``1/K``; an output blind to the input's noise reads 0.
"""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
import torch

from spectramr.core.metrics import input_noise_gain as gain
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.heldout_ring_judge import SLICES_KEY
from spectramr.core.metrics.pooled_ratio import POOLED, part_mean, pool_ratio_columns
from spectramr.core.metrics.registry import MetricsRegistry

H = W = 32
NAMES = tuple(gain.INPUT_NOISE_GAIN_METRICS)


def _cn(*shape: int, generator: torch.Generator) -> torch.Tensor:
    real = torch.randn(*shape, generator=generator)
    imag = torch.randn(*shape, generator=generator)
    return torch.complex(real, imag) / math.sqrt(2)


def _pair(batch: int = 64, coils: int = 2, seed: int = 0):
    """Object, two noisy repetitions and a mask measuring every other row plus the centre."""
    g = torch.Generator().manual_seed(seed)
    x = 3.0 * _cn(batch, coils, H, W, generator=g)
    y1 = x + _cn(batch, coils, H, W, generator=g)
    y2 = x + _cn(batch, coils, H, W, generator=g)
    mask = torch.zeros(batch, 1, H, W)
    mask[..., ::2, :] = 1.0
    mask[..., H // 2 - 2 : H // 2 + 2, :] = 1.0
    return x, y1, y2, mask, g


def _value(name: str, f1, f2, y1, y2, mask) -> float:
    ctx = MetricContext(pred_kspace=f1, y_kspace=y1 * mask, heldout_a=y2, pred_alt=f2, mask=mask)
    return float(MetricsRegistry.get(name)(f1, None, context=ctx))


def test_every_ring_is_registered_and_pooled_as_a_plain_ratio() -> None:
    expected = tuple(
        f"ring_input_noise_gain_{r}_measured" for r in ("mid1", "mid2", "high", "outer")
    )
    assert expected == NAMES
    for name in NAMES:
        assert MetricsRegistry.is_registered(name)
        assert POOLED[name] is False


def test_reachable_from_a_cold_import_of_the_metrics_package() -> None:
    """Registered is not reachable: this process has imported the module itself."""
    code = (
        "import spectramr.core.metrics as m;"
        "from spectramr.core.metrics.registry import MetricsRegistry as R;"
        f"print(all(R.is_registered(n) for n in {NAMES!r}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"


@pytest.mark.parametrize("a", [1.0, 0.37, -0.5, 2.0])
def test_a_model_that_scales_its_input_reads_its_scale_in_every_ring(a: float) -> None:
    _, y1, y2, mask, _ = _pair()
    for name in NAMES:
        assert _value(name, a * y1, a * y2, y1, y2, mask) == pytest.approx(a, rel=1e-5)


@pytest.mark.parametrize("k", [2, 3])
def test_the_target_leak_optimum_reads_one_over_k(k: int) -> None:
    """Noise-only ring (x = 0 contributes nothing to y1 - y2); m is independent per forward."""
    _, y1, y2, mask, g = _pair()
    m1 = _cn(*y1.shape, generator=g)
    m2 = _cn(*y1.shape, generator=g)
    f1 = (1 - 1 / k) * m1 + y1 / k
    f2 = (1 - 1 / k) * m2 + y2 / k
    for name in NAMES:
        assert _value(name, f1, f2, y1, y2, mask) == pytest.approx(1 / k, abs=0.04)


def test_an_output_blind_to_the_input_noise_reads_zero() -> None:
    x, y1, y2, mask, g = _pair()
    noisy_1 = x + 0.3 * _cn(*x.shape, generator=g)
    noisy_2 = x + 0.3 * _cn(*x.shape, generator=g)
    for name in NAMES:
        assert _value(name, x, x, y1, y2, mask) == 0.0
        assert _value(name, noisy_1, noisy_2, y1, y2, mask) == pytest.approx(0.0, abs=0.03)


def test_only_measured_acquired_bins_are_scored() -> None:
    """A model that writes garbage on unmeasured bins and on padded columns reads unchanged."""
    _, y1, y2, mask, g = _pair(batch=8)
    y2 = y2.clone()
    y2[..., :, :3] = 0  # never-acquired columns (structural zeros of heldout_a)
    junk = (1 - mask) * 50 * _cn(*y1.shape, generator=g)
    for name in NAMES:
        clean = _value(name, 0.5 * y1, 0.5 * y2, y1, y2, mask)
        assert _value(name, 0.5 * y1 + junk, 0.5 * y2, y1, y2, mask) == pytest.approx(clean)


def test_identical_repetitions_read_nan() -> None:
    """Declared degenerate case: no noise power to divide by."""
    _, y1, _, mask, _ = _pair(batch=2)
    for name in NAMES:
        assert math.isnan(_value(name, y1, y1, y1, y1, mask))


def test_context_free_is_nan_and_a_missing_second_prediction_raises() -> None:
    _, y1, y2, mask, _ = _pair(batch=2)
    metric = MetricsRegistry.get(NAMES[0])
    assert math.isnan(metric(y1, None))
    ctx = MetricContext(pred_kspace=y1, y_kspace=y1 * mask, heldout_a=y2, mask=mask)
    with pytest.raises(ValueError, match="pred_alt"):
        metric(y1, None, context=ctx)


def test_layouts_must_agree() -> None:
    _, y1, y2, mask, _ = _pair(batch=2)
    with pytest.raises(ValueError, match="one layout"):
        gain.gain_statistics(y1, y1[:1], y1 * mask, y2, mask)


def test_pooled_over_batches_equals_the_whole_set() -> None:
    """Uneven batches pooled through the pass columns give the ratio of whole-set sums."""
    _, y1, y2, mask, g = _pair(batch=12)
    f1 = 0.4 * y1 + _cn(*y1.shape, generator=g)
    f2 = 0.4 * y2 + _cn(*y1.shape, generator=g)
    rows = []
    for rows_slice in (slice(0, 3), slice(3, 12)):
        ctx = MetricContext(
            pred_kspace=f1[rows_slice],
            y_kspace=(y1 * mask)[rows_slice],
            heldout_a=y2[rows_slice],
            pred_alt=f2[rows_slice],
            mask=mask[rows_slice],
        )
        cols = gain.gain_sum_columns(NAMES, f1[rows_slice], ctx)
        rows.append({f"val_{k}": float(v) for k, v in cols.items()})
    whole = gain.gain_statistics(f1, f2, y1 * mask, y2, mask)
    passed = {}
    for key in rows[0]:
        if key == f"val_{SLICES_KEY}":
            continue
        passed[key] = part_mean(key, rows)
    passed.update({f"val_{n}": 0.0 for n in NAMES})
    pool_ratio_columns(passed)
    for column, name in enumerate(NAMES):
        num, den = whole[:, column].tolist()
        assert passed[f"val_{name}"] == pytest.approx(num / den, rel=1e-5)


def test_sum_columns_are_empty_when_no_gain_is_asked_for() -> None:
    y1 = _pair(batch=2)[1]
    assert gain.gain_sum_columns(("psnr",), y1, MetricContext()) == {}
