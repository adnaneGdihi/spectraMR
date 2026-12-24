"""U1 kernel: characterization of kappa_residual / ndcr (green) and the dc_residual_sums kernel."""

import ast
import inspect

import pytest
import torch

import spectramr.core.metrics.dc_residual as dcr
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.dc_residual import dc_residual_sums
from spectramr.core.metrics.nr_consistency import NormalisedDataConsistencyResidual
from spectramr.infrastructure.calibration.scores import kappa_residual

EPS = 1e-8
KAPPA_B1 = [1.4382482767]
KAPPA_B3 = [1.4709721803, 1.3069374561, 1.3179162740]
NDCR_B1 = 1.4382482767
NDCR_B3 = 1.3586308954


def _data(b: int):
    g = torch.Generator().manual_seed(0)
    y = torch.randn(b, 4, 8, 8, 2, generator=g)
    k = torch.randn(b, 4, 8, 8, 2, generator=g)
    m = (torch.rand(8, 8, generator=g) > 0.5).float()
    return torch.view_as_complex(k), torch.view_as_complex(y), m


def _ndcr(k, y, m) -> float:
    ctx = MetricContext(y_kspace=y, mask=m, pred_kspace=k)
    return NormalisedDataConsistencyResidual()(k, None, context=ctx)


def test_kappa_residual_is_pinned_per_sample():
    for b, pin in ((1, KAPPA_B1), (3, KAPPA_B3)):
        k, y, m = _data(b)
        out = kappa_residual(k, y, mask=m)
        assert out.shape == (b,)
        assert out.tolist() == pytest.approx(pin, abs=1e-5)


def test_ndcr_is_pinned_batch_scalar():
    for b, pin in ((1, NDCR_B1), (3, NDCR_B3)):
        k, y, m = _data(b)
        assert _ndcr(k, y, m) == pytest.approx(pin, abs=1e-5)


# Pre-routing float32 values (hex), B=3, per mask kind; a complex mask weighs by its real part.
_KAPPA_PRE = {
    "bin": ("0x1.7891a2p+0", "0x1.4e9374p+0", "0x1.5162f6p+0"),
    "none": ("0x1.6673b4p+0", "0x1.597664p+0", "0x1.62c83cp+0"),
    "soft": ("0x1.76c76ap+0", "0x1.4f7828p+0", "0x1.52e8e0p+0"),
}
_NDCR_PRE = {"bin": "0x1.5bcf3cp+0", "none": "0x1.60da0ep+0", "soft": "0x1.5c41d6p+0"}


@pytest.mark.parametrize("kind", ["bin", "none", "soft", "cplx"])
def test_kappa_and_ndcr_values_are_unchanged_to_float32_rounding(kind):
    k, y, m = _data(3)
    mask = {"bin": m, "none": None, "soft": m * 0.37 + 0.1, "cplx": torch.complex(m, torch.full_like(m, 0.7))}[kind]
    ref = "bin" if kind == "cplx" else kind
    kappa = kappa_residual(k, y, mask=mask).tolist()
    # abs() is a hypot and the sums reduce per sample first, so values move by <=2 float32 ulp.
    assert kappa == pytest.approx([float.fromhex(h) for h in _KAPPA_PRE[ref]], rel=3e-7)
    assert _ndcr(k, y, mask) == pytest.approx(float.fromhex(_NDCR_PRE[ref]), rel=3e-7)


def test_ndcr_and_kappa_agree_at_batch_one_and_differ_at_three():
    k, y, m = _data(1)
    assert _ndcr(k, y, m) == pytest.approx(float(kappa_residual(k, y, mask=m)[0]), abs=1e-6)
    k, y, m = _data(3)
    assert abs(_ndcr(k, y, m) - float(kappa_residual(k, y, mask=m).mean())) > 1e-3


def test_prototype_is_not_reachable_through_the_metric_registry():
    from spectramr.core.metrics.registry import MetricsRegistry

    assert not any("dc_residual" in n for n in MetricsRegistry.list_available())


# --- the property checker, and the shapes it must refuse (green) ------------------------------
def _violations(fn) -> list[str]:
    out = []
    k, y, m = _data(3)
    num2, den2 = fn(k, y, m)
    if num2.shape != (3,) or den2.shape != (3,):
        out.append("not one value per sample")
        return out
    ref = kappa_residual(k, y, mask=m)
    if not torch.allclose(num2.sqrt() / (den2.sqrt() + EPS), ref, atol=1e-5):
        out.append("not per-sample kappa")
    if not torch.allclose(
        num2.sum().sqrt() / (den2.sum().sqrt() + EPS), torch.tensor(NDCR_B3), atol=1e-5
    ):
        out.append("pooled value is not ndcr")
    return out


def _per_pixel(k, y, m):
    d = (k - y) * m
    return d.abs() ** 2, (y * m).abs() ** 2


def _batch_pooled(k, y, m):
    d = ((k - y) * m).abs().pow(2).sum()
    n = ((y * m).abs() ** 2).sum()
    return d.expand(k.shape[0]), n.expand(k.shape[0])


def _first_coil_only(k, y, m):
    d = ((k[:, 0] - y[:, 0]) * m).abs().pow(2).sum(dim=(1, 2))
    return d, ((y[:, 0] * m).abs() ** 2).sum(dim=(1, 2))


def test_the_checker_refuses_planted_bad_kernels():
    assert "not one value per sample" in _violations(_per_pixel)
    assert "not per-sample kappa" in _violations(_batch_pooled)
    assert "not per-sample kappa" in _violations(_first_coil_only)


def test_the_checker_accepts_a_reference_kernel():
    def ref(k, y, m):
        d = ((k - y) * m).abs().pow(2).sum(dim=(1, 2, 3))
        return d, ((y * m).abs() ** 2).sum(dim=(1, 2, 3))

    assert _violations(ref) == []


# --- the kernel (U1 implemented; plants flipped green) -------------------------------------------
def test_sums_give_one_value_per_sample_matching_kappa_and_ndcr():
    assert _violations(dc_residual_sums) == []


def test_sums_per_sample_shape_b3():
    k, y, m = _data(3)
    num2, den2 = dc_residual_sums(k, y, m)
    assert num2.shape == den2.shape == (3,)


def test_sums_pool_batch_like_ndcr():
    k, y, m = _data(3)
    num2, den2 = dc_residual_sums(k, y, m)
    pooled = float(num2.sum().sqrt() / (den2.sum().sqrt() + EPS))
    assert pooled == pytest.approx(_ndcr(k, y, m), abs=1e-6)


def test_sums_reproduce_kappa_residual():
    k, y, m = _data(3)
    num2, den2 = dc_residual_sums(k, y, m)
    assert (num2.sqrt() / (den2.sqrt() + EPS)).tolist() == pytest.approx(KAPPA_B3, abs=1e-5)


def test_volume_score_pools_slices_and_coils_into_one_sample():
    k, y, m = _data(2)  # [B, C, H, W]; fold slices into a [B, S, C, H, W] volume
    kv, yv = k.unsqueeze(1).repeat(1, 3, 1, 1, 1), y.unsqueeze(1).repeat(1, 3, 1, 1, 1)
    num2, den2 = dc_residual_sums(kv, yv, m)
    n1, d1 = dc_residual_sums(k, y, m)
    assert num2.shape == (2,)
    assert torch.allclose(num2, 3 * n1) and torch.allclose(den2, 3 * d1)


def _host_syncs(src: str) -> list[str]:
    bad = {"item", "cpu", "numpy"}
    return [
        n.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute) and n.attr in bad
    ]


def test_no_host_sync_in_module_source_and_checker_catches_one():
    assert _host_syncs(inspect.getsource(dcr)) == []
    assert _host_syncs("def f(x):\n    return x.sum().item()\n") == ["item"]
