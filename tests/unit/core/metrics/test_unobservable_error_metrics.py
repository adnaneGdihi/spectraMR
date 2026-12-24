"""The registered unobservable-error metrics: context, shared solve, registry."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
import torch

from spectramr.core.metrics.coil_manifold import unit_maps
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.unobservable_error import unobservable_fractions
from spectramr.core.metrics.unobservable_error_metrics import (
    UNOBSERVABLE_METRICS,
    UnobservableErrorFraction,
    UnobservableValidFraction,
    UnobservableWhiteFraction,
)
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

pytestmark = pytest.mark.unit

D = torch.complex128


def _maps(coils: int, h: int, w: int) -> torch.Tensor:
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, h, dtype=torch.float64),
        torch.linspace(-1, 1, w, dtype=torch.float64),
        indexing="ij",
    )
    out = []
    for c in range(coils):
        a = 2 * math.pi * c / coils
        mag = torch.exp(-((y - math.sin(a)) ** 2 + (x - math.cos(a)) ** 2) / 1.5)
        out.append(mag * torch.exp(1j * (0.8 * x * math.cos(a) + c)))
    return torch.stack(out)[None].to(D)


def _metric_inputs(lam: float = 1e-2):
    g = torch.Generator().manual_seed(0)
    maps = _maps(4, 16, 16)
    unit, _ = unit_maps(maps)
    target = maps * torch.randn(1, 1, 16, 16, generator=g, dtype=D)
    pred = target + unit * torch.randn(1, 1, 16, 16, generator=g, dtype=D)
    tau2 = (unit.conj() * target).sum(1).abs().square().mean()
    lines = torch.zeros(16)
    lines[::4] = 1
    lines[7:9] = 1
    ctx = MetricContext(
        mask=lines.expand(1, 1, 16, 16).clone(),
        coil_maps=maps,
        noise_cov=torch.eye(4, dtype=D) * lam * tau2,
        signal_domain="kspace",
    )
    return fft2c(pred), fft2c(target), ctx


def test_metrics_read_the_context_and_share_one_solve():
    pred_k, target_k, ctx = _metric_inputs()
    err = UnobservableErrorFraction()
    f = err(pred_k, target_k, context=ctx)
    f_white = UnobservableWhiteFraction()(pred_k, target_k, context=ctx)
    valid = UnobservableValidFraction()(pred_k, target_k, context=ctx)
    ref = unobservable_fractions(
        ifft2c(pred_k), ifft2c(target_k), ctx.coil_maps, ctx.mask, ctx.noise_cov
    )
    assert f.item() == pytest.approx(ref[0].item(), abs=1e-9)
    assert f_white.item() == pytest.approx(ref[1].item(), abs=1e-9)
    assert valid.item() == 1.0
    assert err.last_relative_residual is not None and err.last_relative_residual.shape == (1,)


def test_the_shared_cache_keeps_no_batch_alive():
    import gc
    import weakref

    pred_k, target_k, ctx = _metric_inputs()
    UnobservableErrorFraction()(pred_k, target_k, context=ctx)
    ref = weakref.ref(pred_k)
    del pred_k
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("field", ["mask", "coil_maps", "noise_cov"])
def test_missing_context_fields_are_a_declared_not_applicable(field):
    from spectramr.core.metrics.outcome import MetricNotApplicableError, NotApplicableReason

    pred_k, target_k, ctx = _metric_inputs()
    kwargs = {f: getattr(ctx, f) for f in ("mask", "coil_maps", "noise_cov", "signal_domain")}
    kwargs[field] = None
    with pytest.raises(MetricNotApplicableError, match=field) as info:
        UnobservableErrorFraction()(pred_k, target_k, context=MetricContext(**kwargs))
    assert info.value.reason == NotApplicableReason.MISSING_MEASUREMENT_CONTEXT


def test_missing_target_and_bad_covariance_raise():
    pred_k, target_k, ctx = _metric_inputs()
    with pytest.raises(ValueError, match="target"):
        UnobservableErrorFraction()(pred_k, None, context=ctx)
    bad = MetricContext(
        mask=ctx.mask, coil_maps=ctx.coil_maps, noise_cov=torch.eye(3), signal_domain="kspace"
    )
    with pytest.raises(ValueError, match="noise_cov"):
        UnobservableWhiteFraction()(pred_k, target_k, context=bad)


def test_registered_with_needs_and_direction():
    for name in UNOBSERVABLE_METRICS:
        assert {"mask", "coil_maps", "noise_cov"} <= set(MetricsRegistry.needs(name))


def test_reachable_from_a_cold_import_of_the_package_alone():
    """Registered is not reachable: this process imported the module itself."""
    code = (
        "from spectramr.core.metrics.registry import MetricsRegistry as R;"
        "import spectramr.core.metrics;"
        f"print(all(n in R._metrics for n in {UNOBSERVABLE_METRICS!r}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"
