"""Ring power metrics on per-coil k-space: identity, analytic low-pass, PE exclusion, noise floor."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.ring_power import (
    EDGES,
    RING_PARTITION,
    noise_floor,
    ring_partition,
    ring_statistics,
)
from spectramr.core.metrics.ring_power_metrics import RING_METRICS

H = W = 64
_KY = torch.arange(H) - H // 2
_KX = torch.arange(W) - W // 2
_RHO = torch.sqrt((_KY[:, None] ** 2 + _KX[None, :] ** 2).float()) / (min(H, W) / 2)


def _kspace(batch: int = 2, coils: int = 4, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(
        torch.randn(batch, coils, H, W, generator=g), torch.randn(batch, coils, H, W, generator=g)
    )


def _value(name: str, pred: torch.Tensor, target: torch.Tensor) -> float:
    return RING_METRICS[name]()(pred, target, context=MetricContext(pred_kspace=pred))


def test_identity_gives_unit_ratio_zero_error_and_finite_snr() -> None:
    k = _kspace()
    for ring in ("mid1", "mid2", "high"):
        assert _value(f"ring_power_ratio_{ring}", k, k) == pytest.approx(1.0, rel=1e-6)
        assert _value(f"ring_nrmse_{ring}", k, k) == pytest.approx(0.0, abs=1e-6)
        assert math.isfinite(_value(f"ring_target_snr_{ring}", k, k))


def test_low_pass_keeps_mid1_and_removes_mid2_and_high_exactly() -> None:
    k = _kspace()
    low = k * (_RHO < 0.25)
    assert _value("ring_power_ratio_mid1", low, k) == pytest.approx(1.0, rel=1e-6)
    assert _value("ring_power_ratio_mid2", low, k) == pytest.approx(0.0, abs=1e-9)
    assert _value("ring_power_ratio_high", low, k) == pytest.approx(0.0, abs=1e-9)
    assert _value("ring_nrmse_mid2", low, k) == pytest.approx(1.0, rel=1e-6)


def test_uniform_half_amplitude_gives_quarter_power_and_half_nrmse() -> None:
    k = _kspace()
    half = 0.5 * k
    for ring in ("mid1", "mid2", "high"):
        assert _value(f"ring_power_ratio_{ring}", half, k) == pytest.approx(0.25, rel=1e-5)
        assert _value(f"ring_nrmse_{ring}", half, k) == pytest.approx(0.5, rel=1e-5)


def test_never_acquired_phase_encode_columns_are_excluded() -> None:
    target = _kspace()
    target[..., 40:] = 0  # never-acquired PE columns: exact zeros in every coil
    clean = 0.5 * target
    polluted = clean.clone()
    polluted[..., 40:] = 1e3  # a hallucination on the unacquired columns must not count
    for name in ("ring_nrmse_mid1", "ring_power_ratio_mid2", "ring_nrmse_high"):
        assert _value(name, polluted, target) == pytest.approx(_value(name, clean, target))


def test_noise_floor_recovers_white_noise_variance() -> None:
    torch.manual_seed(0)
    sigma2 = 2.0
    shape = (4, 8, 256, 256)
    scale = math.sqrt(sigma2 / 2)
    noise = torch.complex(torch.randn(shape) * scale, torch.randn(shape) * scale)
    estimate = noise_floor(noise)
    assert estimate.shape == (4,)
    assert torch.allclose(estimate, torch.full_like(estimate, sigma2), rtol=0.05)


def test_batched_statistics_equal_the_per_sample_sum() -> None:
    target = _kspace(batch=3)
    pred = target * (_RHO < 0.3)
    batched = ring_statistics(pred, target)
    parts = [ring_statistics(pred[i : i + 1], target[i : i + 1]) for i in range(3)]
    for key in ("error", "target", "prediction", "count"):
        assert torch.allclose(batched[key], sum(p[key] for p in parts), rtol=1e-5)


def test_directions_and_names_are_declared() -> None:
    assert RING_METRICS["ring_nrmse_mid2"]().higher_is_better is False
    assert RING_METRICS["ring_power_ratio_mid2"]().higher_is_better is True
    assert RING_METRICS["ring_target_snr_high"]().name == "ring_target_snr_high"
    assert RING_METRICS["ring_nrmse_mid2"]().name == "ring_nrmse_mid2"


def test_without_the_k_space_context_the_value_is_nan() -> None:
    """PLANTED: a context-free image pass must not score rings on images."""
    k = _kspace()
    assert math.isnan(RING_METRICS["ring_nrmse_mid1"]()(k, k))
    assert math.isnan(RING_METRICS["ring_nrmse_mid1"]()(k[:, :2], k))
    assert math.isnan(RING_METRICS["ring_nrmse_mid1"]()(k, None))


def test_the_ring_metrics_share_one_pass_and_an_in_place_edit_invalidates_it(monkeypatch) -> None:
    import spectramr.core.metrics.ring_power_metrics as rp

    calls: list[int] = []
    real = rp.ring_statistics

    def _spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(rp, "ring_statistics", _spy)
    pred, target = _kspace(seed=1), _kspace(seed=2)
    first = {name: _value(name, pred, target) for name in RING_METRICS}
    assert len(calls) == 1
    pred.mul_(0.5)
    second = {name: _value(name, pred, target) for name in RING_METRICS}
    assert len(calls) == 2
    assert second["ring_power_ratio_mid1"] == pytest.approx(first["ring_power_ratio_mid1"] * 0.25)
    # A different pair is never served the cached statistics.
    other = _kspace(seed=3)
    assert _value("ring_nrmse_mid1", other, target) != second["ring_nrmse_mid1"]
    assert len(calls) == 3


# --- measured / unmeasured split -------------------------------------------------------------

_SPLIT_NAMES = [
    f"ring_power_ratio_{r}_{s}"
    for r in ("mid1", "mid2", "high")
    for s in ("measured", "unmeasured")
]


def _column_mask(every: int = 3) -> torch.Tensor:
    """``[1, 1, 1, W]`` line mask: every third column plus a 4-line centre, both sets in every ring."""
    m = torch.zeros(1, 1, 1, W)
    m[..., ::every] = 1
    m[..., W // 2 - 2 : W // 2 + 2] = 1
    return m


def _split(name: str, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    value = RING_METRICS[name]()(pred, target, context=MetricContext(pred_kspace=pred, mask=mask))
    return float(value)


def _ratios(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    return {
        n.removeprefix("ring_power_ratio_"): _split(n, pred, target, mask) for n in _SPLIT_NAMES
    }


@pytest.mark.parametrize("axis", [-1, -2])
def test_both_sets_are_populated_in_every_ring(axis: int) -> None:
    mask = _column_mask() if axis == -1 else _column_mask().transpose(-1, -2)
    split = ring_statistics(_kspace(), _kspace(), mask=mask)["split"]
    assert (split[:, 3] > 0).all()


@pytest.mark.parametrize("axis", [-1, -2])
def test_identity_reads_one_on_both_splits(axis: int) -> None:
    mask = _column_mask() if axis == -1 else _column_mask().transpose(-1, -2)
    k = _kspace()
    for value in _ratios(k, k, mask).values():
        assert value == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("axis", [-1, -2])
def test_zero_filled_reads_one_measured_and_zero_unmeasured(axis: int) -> None:
    mask = _column_mask() if axis == -1 else _column_mask().transpose(-1, -2)
    k = _kspace()
    zf = k * mask
    for ring in ("mid1", "mid2", "high"):
        assert _split(f"ring_power_ratio_{ring}_measured", zf, k, mask) == pytest.approx(
            1.0, rel=1e-6
        )
        assert _split(f"ring_power_ratio_{ring}_unmeasured", zf, k, mask) == 0.0


def _wiener_defect(k: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Measured bins at half amplitude, unmeasured bins exact."""
    return k * (0.5 * mask + (1 - mask))


@pytest.mark.parametrize("axis", [-1, -2])
def test_halved_measured_bins_read_quarter_measured_and_one_unmeasured(axis: int) -> None:
    """The Wiener-DC defect signature: measured power lost, unmeasured content intact."""
    mask = _column_mask() if axis == -1 else _column_mask().transpose(-1, -2)
    k = _kspace()
    for ring in ("mid1", "mid2", "high"):
        assert _split(f"ring_power_ratio_{ring}_measured", _wiener_defect(k, mask), k, mask) == (
            pytest.approx(0.25, rel=1e-5)
        )
        assert _split(f"ring_power_ratio_{ring}_unmeasured", _wiener_defect(k, mask), k, mask) == (
            pytest.approx(1.0, rel=1e-5)
        )


def test_swapped_mask_polarity_fails_the_wiener_signature() -> None:
    """PLANTED: scoring against the complement swaps the two readings, so the 0.25/1 check fails."""
    mask = _column_mask()
    k = _kspace()
    swapped = _ratios(_wiener_defect(k, mask), k, 1 - mask)
    assert swapped["high_measured"] == pytest.approx(1.0, rel=1e-5)
    assert swapped["high_unmeasured"] == pytest.approx(0.25, rel=1e-5)
    assert swapped["high_measured"] != pytest.approx(0.25, rel=1e-2)


def test_the_split_adds_up_to_the_unsplit_ring_and_leaves_it_unchanged() -> None:
    target = _kspace(batch=3)
    pred = target * (_RHO < 0.4) + 0.1 * _kspace(batch=3, seed=7)
    plain = ring_statistics(pred, target)
    masked = ring_statistics(pred, target, mask=_column_mask())
    for column, key in enumerate(("error", "target", "prediction", "count")):
        # Not torch.equal: the two matrix products differ in size, and BLAS may split them differently.
        assert torch.allclose(plain[key], masked[key], rtol=1e-6)
        assert torch.allclose(masked["split"][:, column].sum(dim=0), masked[key], rtol=1e-5)
    assert "split" not in plain


def test_a_rung_with_no_unmeasured_bin_is_nan_not_a_number() -> None:
    k = _kspace()
    full = torch.ones(1, 1, H, W)
    for ring in ("mid1", "mid2", "high"):
        assert _split(f"ring_power_ratio_{ring}_measured", k, k, full) == pytest.approx(
            1.0, rel=1e-6
        )
        assert math.isnan(_split(f"ring_power_ratio_{ring}_unmeasured", k, k, full))


def test_split_without_a_mask_or_k_space_context_is_nan() -> None:
    k = _kspace()
    metric = RING_METRICS["ring_power_ratio_high_measured"]()
    assert math.isnan(metric(k, k, context=MetricContext(pred_kspace=k)))
    assert math.isnan(metric(k, k, context=MetricContext(mask=_column_mask())))
    assert math.isnan(metric(k, None, context=MetricContext(pred_kspace=k, mask=_column_mask())))


def test_split_returns_a_device_scalar_tensor_not_a_host_float() -> None:
    k = _kspace()
    value = RING_METRICS["ring_power_ratio_mid2_unmeasured"]()(
        k, k, context=MetricContext(pred_kspace=k, mask=_column_mask())
    )
    assert isinstance(value, torch.Tensor) and value.dim() == 0 and value.device == k.device


def test_all_fifteen_with_a_mask_share_one_pass(monkeypatch) -> None:
    import spectramr.core.metrics.ring_power_metrics as rp

    calls: list[int] = []
    real = rp.ring_statistics

    def _spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(rp, "ring_statistics", _spy)
    pred, target = _kspace(seed=4), _kspace(seed=5)
    context = MetricContext(pred_kspace=pred, mask=_column_mask())
    assert len(RING_METRICS) == 15
    for name in RING_METRICS:
        RING_METRICS[name]()(pred, target, context=context)
    assert len(calls) == 1


def test_split_statistics_build_every_operand_on_the_input_device() -> None:
    """A CPU operand mixed into a CUDA op raises on the first GPU pass; meta stands in for CUDA."""
    from torch.utils._python_dispatch import TorchDispatchMode

    import spectramr.core.metrics.ring_power as rp

    class _SameDevice(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            flat = torch.utils._pytree.tree_leaves((args, kwargs or {}))
            devices = {t.device for t in flat if isinstance(t, torch.Tensor) and t.dim() > 0}
            assert len(devices) <= 1, f"{func} mixes devices {devices}"
            return func(*args, **(kwargs or {}))

    meta = torch.device("meta")
    k = torch.empty(2, 3, 16, 16, dtype=torch.complex64, device=meta)
    mask = torch.empty(1, 1, 1, 16, device=meta)
    rp._edges.cache_clear()
    try:
        with _SameDevice():
            stats = ring_statistics(k, k, mask=mask, with_noise=False)
    finally:
        rp._edges.cache_clear()
    assert stats["split"].device.type == "meta" and stats["split"].shape == (2, 4, 3)


def test_the_six_split_names_resolve_from_a_cold_import_of_the_package() -> None:
    import subprocess
    import sys

    code = (
        "import spectramr.core.metrics as m;"
        "from spectramr.core.metrics.registry import MetricsRegistry as R;"
        f"names = {_SPLIT_NAMES!r};"
        "print(all(R.is_registered(n) for n in names),"
        " sorted({tuple(R.needs(n)) for n in names}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True [('pred_kspace', 'mask')]"


@pytest.mark.parametrize(("height", "width"), [(64, 64), (40, 24), (17, 33)])
def test_the_partition_puts_every_bin_in_exactly_one_named_ring(height: int, width: int) -> None:
    part = ring_partition(height, width, torch.device("cpu"))
    assert part.dtype == torch.int64 and part.shape == (height * width,)
    membership = torch.nn.functional.one_hot(part, len(RING_PARTITION))
    assert torch.equal(membership.sum(dim=1), torch.ones(height * width, dtype=torch.int64))
    ky = torch.arange(height) - height // 2
    kx = torch.arange(width) - width // 2
    rho = torch.sqrt((ky[:, None] ** 2 + kx[None, :] ** 2).float()).flatten()
    rho = rho / (min(height, width) / 2)
    bounds = (0.0, *EDGES, math.inf)
    for index in range(len(RING_PARTITION)):
        inside = (rho >= bounds[index]) & (rho < bounds[index + 1])
        assert torch.equal(part == index, inside)


def test_ring_statistics_is_bit_identical_to_the_pre_partition_slot_rule() -> None:
    """The removed ``torch.where(... _DUMP)`` slot rule, inlined, against the live statistics."""
    target = _kspace(seed=7)
    pred = target * 0.5 + _kspace(seed=8) * 0.1
    ring = torch.bucketize(_RHO.flatten(), torch.tensor(EDGES), right=True) - 1
    slot = torch.where((ring >= 0) & (ring < 3), ring, torch.full_like(ring, 3))
    acquired = torch.ones(2, H * W)
    p_pow = target.abs().pow(2).sum(dim=1).reshape(2, -1)
    q_pow = pred.abs().pow(2).sum(dim=1).reshape(2, -1)
    e_pow = (pred - target).abs().pow(2).sum(dim=1).reshape(2, -1)
    features = torch.stack([e_pow, p_pow, q_pow, torch.ones_like(p_pow)], dim=1)
    features = (acquired[:, None, None, :] * features[:, None, :, :]).flatten(1, 2)
    membership = torch.nn.functional.one_hot(slot, 4).to(features.dtype)
    summed = torch.matmul(features, membership)[:, :, :3].sum(dim=0).view(1, 4, 3)
    stats = ring_statistics(pred, target, with_noise=False)
    for index, key in enumerate(("error", "target", "prediction", "count")):
        assert torch.equal(stats[key], summed[0, index]), key


def test_ring_values_are_device_scalars_for_the_fused_transfer() -> None:
    """No per-metric ``.tolist()``: the computer's single fused host transfer reads them."""
    k = _kspace()
    for kind in ("power_ratio", "nrmse", "target_snr"):
        value = RING_METRICS[f"ring_{kind}_mid1"]()(k, k, context=MetricContext(pred_kspace=k))
        assert isinstance(value, torch.Tensor) and value.dim() == 0
    empty = torch.zeros_like(k)
    assert math.isnan(_value("ring_nrmse_mid1", k, empty))


def test_one_statistics_pass_reads_the_acquired_bins_once(monkeypatch) -> None:
    import spectramr.core.metrics.acquired_bin_error as abe
    import spectramr.core.metrics.ring_power as rp

    target = _kspace(seed=4)
    target[..., 40:] = 0
    expected = noise_floor(target).nanmean()
    calls: list[int] = []
    real = abe.acquirable_bins
    for module in (abe, rp):
        monkeypatch.setattr(module, "acquirable_bins", lambda k: calls.append(1) or real(k))
    stats = ring_statistics(target * 0.5, target)
    assert len(calls) == 1
    assert torch.equal(stats["sigma2"], expected)


def test_the_radius_is_built_once_per_shape_outside_inference_mode() -> None:
    from spectramr.core.metrics.ring_power import _radius

    cpu = torch.device("cpu")
    _radius.cache_clear()
    with torch.inference_mode():
        first = _radius(H, W, cpu)
    assert _radius(H, W, cpu) is first
    assert not first.is_inference()
    assert torch.equal(first, _RHO.flatten())
