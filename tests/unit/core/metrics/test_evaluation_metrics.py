"""Tests for the gradient-based focus / edge metrics.

Grounds the gradient metric family the sim2rank zero-metric review asked about:

* ``gradient_error`` — Sobel gradient-magnitude L1 (full-reference). Already
  present; pinned here as a regression guard.
* ``gradient_entropy`` — Shannon entropy of the gradient-magnitude histogram.
  This is Atkinson's *Entropy Focus Criterion* family, the validated MRI motion
  autofocus metric (Atkinson et al., IEEE TMI 1997). Already present.
* ``normalized_gradient_squared`` — newly added. The lower-cost autofocus
  counterpart to gradient entropy (McGee et al., JMRI 2000): gradient energy
  normalized by image energy, so it is intensity-scale-invariant and higher for
  sharper images.
"""

from __future__ import annotations

import math
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from spectramr.core.metrics.registry import MetricsRegistry


def _disk(h=64, w=64):
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij"
    )
    return (torch.sqrt(xx**2 + yy**2) < 0.6).float().unsqueeze(0).unsqueeze(0)


def _blur(img, k=5):
    import torch.nn.functional as F

    kernel = torch.ones(1, 1, k, k) / (k * k)
    return F.conv2d(img, kernel, padding=k // 2)


def test_gradient_error_is_zero_on_identity_and_grows():
    metric = MetricsRegistry.get("gradient_error")
    clean = _disk()
    deg = (clean + 0.2 * torch.randn_like(clean)).clamp(0, None)
    assert float(metric(clean, clean)) == pytest.approx(0.0, abs=1e-5)
    assert float(metric(deg, clean)) > 0.0


def test_gradient_entropy_is_finite_and_responds_to_structure():
    metric = MetricsRegistry.get("gradient_entropy")
    sharp = _disk()
    smooth = _blur(sharp)
    v_sharp = float(metric(sharp, sharp))
    v_smooth = float(metric(smooth, smooth))
    assert math.isfinite(v_sharp) and v_sharp >= 0.0
    # Blurring changes the gradient-magnitude distribution → different entropy.
    assert abs(v_sharp - v_smooth) > 1e-3


def test_normalized_gradient_squared_higher_for_sharper():
    """NGS (gradient energy / image energy) must be larger for a sharp image
    than for its blurred version — the autofocus sharpness property."""
    metric = MetricsRegistry.get("normalized_gradient_squared")
    sharp = _disk()
    blurred = _blur(sharp)
    v_sharp = float(metric(sharp, sharp))
    v_blur = float(metric(blurred, blurred))
    assert math.isfinite(v_sharp) and v_sharp >= 0.0
    assert v_sharp > v_blur, f"sharp NGS {v_sharp} should exceed blurred {v_blur}"


# ---------------------------------------------------------------------------
# ClinicalSSIM default-data_range regression (WS-2 core-metrics fix).
#
# Before the fix, ClinicalSSIM.compute_metric resolved its data range with
# ``dr = data_range or self.data_range``. A default-constructed ClinicalSSIM
# (and the registry-built ``clinical_ssim``) has self.data_range=None, so dr
# stayed None and flowed into compute_ssim_map as ``(k1 * None) ** 2`` which
# raised TypeError — the metric was dead-by-default. The fix mirrors the parent
# SSIMMetric 3-way auto-detect (explicit arg → self.data_range → 2.0/1.0 from
# sign of target.min()), so a no-data_range ClinicalSSIM now returns a finite
# scalar in [-1, 1] instead of raising.
# ---------------------------------------------------------------------------


def test_clinical_ssim_default_data_range_finite_no_typeerror():
    """A default-constructed ClinicalSSIM (data_range=None) must not raise
    TypeError and must return a finite scalar in [-1, 1]."""
    from spectramr.core.metrics.evaluation_metrics import ClinicalSSIM

    torch.manual_seed(0)
    pred = torch.rand(2, 1, 32, 32)
    target = torch.rand(2, 1, 32, 32)

    metric = ClinicalSSIM()  # NO data_range -> self.data_range is None
    assert metric.data_range is None

    # Pre-fix this raised TypeError inside compute_ssim_map.
    value = metric(pred, target)
    v = float(value)
    assert math.isfinite(v), f"ClinicalSSIM returned non-finite value {v}"
    assert -1.0 <= v <= 1.0, f"SSIM value {v} outside [-1, 1]"


def test_clinical_ssim_default_data_range_via_registry():
    """The registry-built ``clinical_ssim`` (also data_range=None) is the path
    that was dead-by-default; it must compute a finite scalar in [-1, 1]."""
    torch.manual_seed(0)
    pred = torch.rand(1, 1, 48, 48)
    target = torch.rand(1, 1, 48, 48)

    metric = MetricsRegistry.get("clinical_ssim")
    value = metric(pred, target)
    v = float(value)
    assert math.isfinite(v)
    assert -1.0 <= v <= 1.0


def test_clinical_ssim_default_data_range_identical_is_one():
    """SSIM of an image against itself must be ~1.0 even when data_range is
    auto-detected (the masked-mean of an all-ones SSIM map)."""
    from spectramr.core.metrics.evaluation_metrics import ClinicalSSIM

    torch.manual_seed(1)
    img = torch.rand(1, 1, 32, 32)

    metric = ClinicalSSIM()
    v = float(metric(img, img))
    assert math.isfinite(v)
    assert v == pytest.approx(1.0, abs=1e-3), f"identical SSIM {v} should be ~1.0"


# ---------------------------------------------------------------------------
# AMP-fp16 overflow regression (ms_ssim breakage sweep, 2026-07-04).
#
# compute_ssim_map is the shared chokepoint for the ms_ssim loss (SSIMLoss /
# MSSSIMLoss) and the in-house SSIM metric. The loss is evaluated *inside* an
# active fp16 autocast for image-space arms; ``img1 * img1`` on an off-scale
# prediction overflowed the fp16 range (max ~6.5e4) → ``Inf - Inf = NaN``. The
# fix disables autocast and upcasts to float32 for the whole computation, so a
# fp16 off-scale input yields a finite float32 map (a genuine NaN model output
# still propagates — we upcast the artifact, never a real signal).
# ---------------------------------------------------------------------------


def test_compute_ssim_map_fp16_offscale_finite_and_float32():
    """fp16 off-scale inputs must yield a finite float32 SSIM map."""
    from spectramr.core.metrics.evaluation_metrics import (
        compute_ssim_map,
        gaussian_kernel,
    )

    torch.manual_seed(0)
    scale = 1e3  # (1e3)^2 = 1e6, well past the fp16 ceiling
    img1 = (torch.rand(2, 1, 64, 64) * scale).half()
    img2 = (torch.rand(2, 1, 64, 64) * scale).half()
    window = gaussian_kernel(11, 1.5, torch.device("cpu"))

    out = compute_ssim_map(img1, img2, window, data_range=float(scale))

    assert out.dtype == torch.float32, "SSIM map must upcast off fp16"
    assert torch.isfinite(out).all(), "fp16 off-scale SSIM map went non-finite"


def test_compute_ssim_map_genuine_nan_input_still_propagates():
    """The fp32 upcast must not mask a real NaN in the model output — a NaN
    input must still yield a non-finite map (honest failure, not pitfall #9)."""
    from spectramr.core.metrics.evaluation_metrics import (
        compute_ssim_map,
        gaussian_kernel,
    )

    torch.manual_seed(0)
    img1 = torch.rand(1, 1, 64, 64)
    img1[0, 0, 0, 0] = float("nan")
    img2 = torch.rand(1, 1, 64, 64)
    window = gaussian_kernel(11, 1.5, torch.device("cpu"))

    out = compute_ssim_map(img1, img2, window, data_range=1.0)
    assert not torch.isfinite(out).all(), "a genuine NaN input must surface"


def _phantom_on_background() -> torch.Tensor:
    """A textured square on zero background covering 75 % of the slice (#2274)."""
    g = torch.Generator().manual_seed(0)
    x = torch.zeros(2, 1, 96, 96)
    x[:, :, 24:72, 24:72] = torch.rand(2, 1, 48, 48, generator=g) * 0.8 + 0.1
    return x


class TestSSIMIdentityOnBackground:
    """SSIM(x, x) is exactly 1 on flat background (#2274).

    An extra ``+1e-8`` in the denominator was the size of ``C1*C2`` at
    ``data_range=1`` (8.1e-8), so every flat window scored 0.89 against itself.
    """

    def test_map_is_one_on_flat_windows(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import compute_ssim_map, gaussian_kernel

        x = _phantom_on_background()
        window = gaussian_kernel(11, 1.5, torch.device("cpu"))
        ssim_map = compute_ssim_map(x, x, window, data_range=1.0)
        assert torch.allclose(ssim_map, torch.ones_like(ssim_map), atol=1e-6)

    def test_metric_is_one(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import SSIMMetric

        x = _phantom_on_background()
        assert float(SSIMMetric(data_range=1.0).compute_metric(x, x)) == pytest.approx(1.0, abs=1e-6)

    def test_loss_is_zero(self) -> None:
        from spectramr.models.losses.ssim_loss import MSSSIMLoss, SSIMLoss

        x = _phantom_on_background()
        assert float(SSIMLoss()(x, x)) <= 1e-6
        assert float(MSSSIMLoss()(x, x)) <= 1e-6

    def test_all_zero_pair_is_one_not_nan(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import SSIMMetric
        from spectramr.models.losses.ssim_loss import SSIMLoss

        z = torch.zeros(1, 1, 32, 32)
        assert float(SSIMMetric().compute_metric(z, z)) == 1.0
        assert float(SSIMLoss()(z, z)) == 0.0

    def test_non_positive_data_range_raises(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import compute_ssim_map, gaussian_kernel

        x = _phantom_on_background()
        window = gaussian_kernel(11, 1.5, torch.device("cpu"))
        with pytest.raises(ValueError, match="data_range must be > 0"):
            compute_ssim_map(x, x, window, data_range=0.0)


def test_nrmse_normalizes_by_measured_target_range() -> None:
    """NRMSE must divide RMSE by the target's actual (max - min) range.

    Regression: the previous heuristic assumed a range of 1.0 (or 2.0 for signed
    data), so a target confined to ``[0, 0.5]`` was normalised by 1.0 and the
    score came out 2x too small. Here a constant 0.1 error against a target of
    range 0.5 must give NRMSE = 0.1 / 0.5 = 0.2, not 0.1.
    """
    from spectramr.core.metrics.evaluation_metrics import NRMSE

    target = torch.linspace(0.0, 0.5, steps=64).reshape(1, 1, 8, 8)
    pred = target + 0.1  # RMSE = 0.1 exactly

    nrmse = float(NRMSE()(pred, target))
    assert nrmse == pytest.approx(0.2, rel=1e-4)


def test_nrmse_zero_range_target_returns_unnormalised_rmse() -> None:
    """A constant target has no range; the zero-range branch returns plain RMSE."""
    from spectramr.core.metrics.evaluation_metrics import NRMSE

    target = torch.full((1, 1, 4, 4), 0.5)
    pred = target + 0.1
    assert float(NRMSE()(pred, target)) == pytest.approx(0.1, rel=1e-5)


# ---------------------------------------------------------------------------
# MS-SSIM / UQI backbone caching (WS-2 6.2): the torchmetrics backbone is
# built ONCE in __init__ and reused (``self._impl``) across compute calls,
# not re-instantiated per validation step. torchmetrics may be unavailable in
# CI, so we inject a fake backbone to assert the object-identity contract
# independently of the real dependency.
# ---------------------------------------------------------------------------


class _FakeBackbone(torch.nn.Module):
    """nn.Module stand-in whose ``.to`` returns self and forward is constant."""

    n_constructed = 0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        type(self).n_constructed += 1

    def forward(self, preds, target):  # noqa: ANN001
        return torch.tensor(0.5)


@pytest.mark.parametrize(
    "cls_name, backbone_attr",
    [
        ("UQI", "UniversalImageQualityIndex"),
    ],
)
def test_torchmetrics_backbone_built_once_and_cached(
    cls_name, backbone_attr, monkeypatch
) -> None:
    import spectramr.core.metrics.evaluation_metrics as em
    from spectramr.core.metrics.evaluation_metrics import torchmetrics_gate

    _FakeBackbone.n_constructed = 0
    monkeypatch.setattr(torchmetrics_gate, "TORCHMETRICS_AVAILABLE", True)
    # The backbone is imported lazily from torchmetrics.image at construction, so
    # a stand-in package in sys.modules is what the import resolves to (works
    # whether or not torchmetrics is installed).
    fake_image = types.ModuleType("torchmetrics.image")
    setattr(fake_image, backbone_attr, _FakeBackbone)
    fake_pkg = types.ModuleType("torchmetrics")
    fake_pkg.image = fake_image
    monkeypatch.setitem(sys.modules, "torchmetrics", fake_pkg)
    monkeypatch.setitem(sys.modules, "torchmetrics.image", fake_image)

    metric = getattr(em, cls_name)()
    impl = metric._impl
    assert impl is not None
    # Exactly one backbone was constructed at __init__ time.
    assert _FakeBackbone.n_constructed == 1

    p = torch.zeros(1, 1, 176, 176)  # above ms_ssim's 161 px floor
    t = torch.zeros(1, 1, 176, 176)
    metric.compute_metric(p, t)
    metric.compute_metric(p, t)

    # Same cached object across both calls; no per-call re-instantiation.
    assert metric._impl is impl
    assert _FakeBackbone.n_constructed == 1


# ── ALLOWS_UNEQUAL_SAMPLE_COUNT: the narrow shape opt-out ─────────────────


class TestUnequalSampleCountOptOut:
    """``_check_shapes`` must free ONLY the leading sample axis under the narrow
    opt-out. The wide opt-out (``REQUIRES_MATCHING_SHAPES = False``) returns
    immediately and checks nothing, which is why a distribution metric that needed
    "dim 0 may differ" ended up accepting a channel mismatch too."""

    @staticmethod
    def _metric(**attrs):
        import torch

        from spectramr.core.metrics.evaluation_metrics import BaseMetric

        class _Probe(BaseMetric):
            def compute_metric(self, preds, target, **_):
                return torch.zeros(())

        for k, v in attrs.items():
            setattr(_Probe, k, v)
        return _Probe()

    def test_default_requires_exact_match(self):
        import pytest
        import torch

        m = self._metric()
        with pytest.raises(ValueError):
            m(torch.rand(4, 1, 8, 8), torch.rand(3, 1, 8, 8))

    def test_optout_allows_differing_sample_axis(self):
        import torch

        m = self._metric(ALLOWS_UNEQUAL_SAMPLE_COUNT=True)
        m(torch.rand(4, 1, 8, 8), torch.rand(3, 1, 8, 8))  # must not raise

    def test_optout_still_rejects_trailing_mismatch(self):
        import pytest
        import torch

        m = self._metric(ALLOWS_UNEQUAL_SAMPLE_COUNT=True)
        with pytest.raises(ValueError, match="trailing"):
            m(torch.rand(4, 2, 8, 8), torch.rand(3, 1, 8, 8))
        with pytest.raises(ValueError, match="trailing"):
            m(torch.rand(4, 1, 8, 8), torch.rand(4, 1, 16, 16))

    def test_base_default_is_off(self):
        from spectramr.core.metrics.evaluation_metrics import BaseMetric

        assert BaseMetric.ALLOWS_UNEQUAL_SAMPLE_COUNT is False
        assert BaseMetric.REQUIRES_MATCHING_SHAPES is True


class TestZipperDetectionIsReferenceFree:
    """``zipper_detection`` reads only ``preds``, and the registry must say so.

    The 2026-07-24 NR audit added a guard (``test_no_reference_specs_agree_with
    _registry``) for exactly this drift: a metric typed NO_REFERENCE in
    ``metrics_list`` while registered ``requires_reference=True``. It bit
    ``g_factor`` then and ``zipper_detection`` at the 2026-07-26 reconciliation,
    when the metric was first declared to sim2rank.
    """

    def test_registry_declares_it_reference_free(self):
        from spectramr.core.metrics.registry import MetricsRegistry

        assert MetricsRegistry.requires_reference("zipper_detection") is False

    def test_target_does_not_change_the_score(self):
        """The behavioural claim behind the flag -- not just the flag itself."""
        import torch

        from spectramr.core.metrics.registry import MetricsRegistry

        metric = MetricsRegistry.get("zipper_detection")
        preds = torch.rand(1, 1, 32, 32, generator=torch.Generator().manual_seed(0))
        a = float(metric(preds, torch.zeros_like(preds)))
        b = float(metric(preds, torch.rand_like(preds)))

        assert a == pytest.approx(b)

    def test_directional_corruption_raises_the_score(self):
        """A zipper is anisotropic: striping one axis must beat isotropic noise."""
        import torch

        from spectramr.core.metrics.registry import MetricsRegistry

        metric = MetricsRegistry.get("zipper_detection")
        gen = torch.Generator().manual_seed(0)
        base = torch.rand(1, 1, 64, 64, generator=gen)
        zipped = base.clone()
        zipped[..., ::2, :] += 0.5  # stripe every other row -> one-axis energy

        assert float(metric(zipped, base)) > float(metric(base, base))


# ---------------------------------------------------------------------------
# data_range resolution (issue #180).
#
# `dr = 2.0 if target.min() < 0 else 1.0` appeared at three sites (PSNR, SSIM,
# ClinicalSSIM). The sign test is a *proxy for a normalization contract*, and on
# data that honours no contract it does not fail — it silently returns 1.0. The
# `*_mno` cohort (train_mse = 458_341) then recorded val_psnr pegged at the -30 dB
# clamp floor and SSIM values of -653.8 and -958.3: not bad scores, impossible
# ones, written to CSV as if they were data.
#
# The contract these tests pin: a declared range wins; a *verified* contract is
# used; an unverifiable one is NOT_APPLICABLE. Deliberately NOT `max - min`, which
# would make PSNR incomparable across images and silently restate every number the
# corpus has recorded.
# ---------------------------------------------------------------------------


class TestDataRangeResolution:
    """`resolve_image_data_range` — the single fallback for range-sensitive metrics."""

    @staticmethod
    def _with_peak(peak: float, *, signed: bool = False):
        """A tensor whose extremum is exactly ``peak`` (not a sampled approximation)."""
        t = torch.zeros(1, 1, 4, 4)
        t[0, 0, 0, 0] = peak
        if signed:
            t[0, 0, 1, 1] = -peak
        return t

    def test_normalized_contracts_are_unchanged(self):
        """The whole point: correctly-normalized arms keep their historical values.

        A fix that silently restated every PSNR in the corpus would be worse than
        the bug, so [0,1] must still resolve 1.0 and [-1,1] must still resolve 2.0.
        """
        from spectramr.core.metrics.evaluation_metrics import resolve_image_data_range

        assert resolve_image_data_range(
            self._with_peak(1.0), None, metric_name="psnr"
        ) == pytest.approx(1.0)
        assert resolve_image_data_range(
            self._with_peak(1.0, signed=True), None, metric_name="psnr"
        ) == pytest.approx(2.0)

    def test_declared_range_wins_even_on_unnormalized_data(self):
        """`metrics.data_range` is the config surface for exactly this case.

        A user who states the scale is not second-guessed — declaring it is the
        documented escape hatch the not-applicable message points at.
        """
        from spectramr.core.metrics.evaluation_metrics import resolve_image_data_range

        assert resolve_image_data_range(
            self._with_peak(2479.0), 2479.0, metric_name="psnr"
        ) == pytest.approx(2479.0)

    def test_contract_tolerance_boundary_is_exact(self):
        """2.0 (== 6 dB of PSNR bias) is the documented cut, and it is closed."""
        from spectramr.core.metrics.evaluation_metrics import resolve_image_data_range
        from spectramr.core.metrics.outcome import MetricNotApplicableError

        assert (
            resolve_image_data_range(self._with_peak(2.0), None, metric_name="psnr")
            == 1.0
        )
        with pytest.raises(MetricNotApplicableError):
            resolve_image_data_range(self._with_peak(2.0001), None, metric_name="psnr")

    def test_unresolvable_range_carries_a_machine_readable_reason(self):
        """NOT_APPLICABLE + a declared reason, never a fabricated number."""
        from spectramr.core.metrics.evaluation_metrics import resolve_image_data_range
        from spectramr.core.metrics.outcome import (
            MetricNotApplicableError,
            NotApplicableReason,
        )

        with pytest.raises(MetricNotApplicableError) as exc:
            resolve_image_data_range(self._with_peak(2479.0), None, metric_name="psnr")
        assert exc.value.reason is NotApplicableReason.DATA_RANGE_UNRESOLVED
        # The message must name the escape hatch, or the error is a dead end.
        assert "metrics.data_range" in exc.value.detail


class TestUnnormalizedInputIsNotScored:
    """Issue #180 regression: the `*_mno` signature must not produce a number."""

    @staticmethod
    def _mno_like():
        """An unnormalized pair with the cohort's abs_max ~2479 signature."""
        gen = torch.Generator().manual_seed(0)
        target = torch.rand(2, 1, 32, 32, generator=gen) * 2479.0
        pred = target + 500.0 * torch.randn(2, 1, 32, 32, generator=gen)
        return pred, target

    @pytest.mark.parametrize("name", ["psnr", "ssim", "clinical_ssim"])
    def test_range_sensitive_metrics_report_not_applicable(self, name):
        """Pre-fix these returned -30.0 (clamp floor) and ~-653 (out of codomain)."""
        from spectramr.core.metrics.outcome import MetricNotApplicableError

        metric = MetricsRegistry.get(name)
        pred, target = self._mno_like()

        with pytest.raises(MetricNotApplicableError):
            metric(pred, target)

    def test_psnr_no_longer_saturates_at_the_clamp_floor(self):
        """The specific tell from #179/#180: every checkpoint scoring exactly -30.0.

        A selection metric pegged at a clamp bound carries no information, so
        best-checkpoint selection silently degrades to a tie-break. Refusing to
        score is what makes that visible.
        """
        from spectramr.core.metrics.outcome import MetricNotApplicableError

        psnr = MetricsRegistry.get("psnr")
        pred, target = self._mno_like()
        try:
            value = float(psnr(pred, target))
        except MetricNotApplicableError:
            return  # refused to score — the intended outcome
        pytest.fail(f"psnr returned {value} on unnormalized data (expected refusal)")


class TestDataRangeEscapeHatchesStillWork:
    """The two paths that legitimately bypass the contract check."""

    def test_kspace_domain_uses_its_own_peak(self):
        """k-space has no [0,1] contract to verify — its scale IS the acquisition's."""
        from spectramr.core.metrics.evaluation_metrics import PSNR

        gen = torch.Generator().manual_seed(0)
        target = torch.rand(1, 1, 16, 16, generator=gen) * 5000.0
        pred = target * 1.01

        value = float(PSNR(domain="kspace")(pred, target))
        assert math.isfinite(value)

    def test_use_target_max_opt_in_is_untouched(self):
        """An explicit per-image range is a caller decision, not a guess."""
        from spectramr.core.metrics.evaluation_metrics import PSNR

        gen = torch.Generator().manual_seed(0)
        target = torch.rand(1, 1, 16, 16, generator=gen) * 900.0
        pred = target * 1.01

        value = float(PSNR(use_target_max=True)(pred, target))
        assert math.isfinite(value)


class TestSSIMCodomainGuard:
    """An SSIM outside [-1, 1] is an upstream defect, not a low score."""

    def test_out_of_codomain_value_raises_rather_than_being_reported(self):
        """Backstop for the class of defect, independent of its known cause.

        `resolve_image_data_range` closes the route #180 found. This keeps a
        different route from quietly writing -653 into a CSV again.
        """
        from spectramr.core.metrics.evaluation_metrics.ssim_core import _guard_ssim_codomain

        with pytest.raises(ValueError, match="codomain"):
            _guard_ssim_codomain(torch.tensor(-653.8), metric_name="ssim")

    def test_in_codomain_value_passes_through_unchanged(self):
        from spectramr.core.metrics.evaluation_metrics.ssim_core import _guard_ssim_codomain

        v = torch.tensor(0.87)
        assert _guard_ssim_codomain(v, metric_name="ssim") is v

    @pytest.mark.parametrize("value, bound", [(1.0 + 1e-6, 1.0), (-1.0 - 1e-6, -1.0)])
    def test_float_rounding_past_the_bound_is_clamped_not_refused(self, value, bound):
        """A mean SSIM map of identical images can round past 1 in float32."""
        from spectramr.core.metrics.evaluation_metrics.ssim_core import _guard_ssim_codomain

        assert float(_guard_ssim_codomain(torch.tensor(value), metric_name="ssim")) == bound

    @pytest.mark.parametrize("value", [1.0 + 1e-3, -1.0 - 1e-3])
    def test_a_real_overshoot_still_raises(self, value):
        from spectramr.core.metrics.evaluation_metrics.ssim_core import _guard_ssim_codomain

        with pytest.raises(ValueError, match="codomain"):
            _guard_ssim_codomain(torch.tensor(value), metric_name="ssim")

    def test_nonfinite_value_is_also_refused(self):
        """NaN is not a score either — it is 'the metric did not measure'."""
        from spectramr.core.metrics.evaluation_metrics.ssim_core import _guard_ssim_codomain

        with pytest.raises(ValueError):
            _guard_ssim_codomain(torch.tensor(float("nan")), metric_name="ssim")


# ---------------------------------------------------------------------------
# PSNR is unbounded (issue #179), and the two PSNRs measure different things.
#
# `torch.clamp(psnr, -30.0, 100.0)` sat in both implementations. Nine
# `experiment_vf_*` arms monitored a PSNR and recorded `early_stopping_best_value`
# of exactly -30.0: once every checkpoint scores the bound, "best checkpoint" is
# decided by tie-break order, so those arms had no model selection at all.
# ---------------------------------------------------------------------------


class TestPSNRIsUnbounded:
    @pytest.mark.parametrize("name", ["psnr", "robust_mri_psnr"])
    def test_scores_below_the_old_floor_stay_distinct(self, name):
        """The floor's real cost was ties, not the number: -47 and -112 dB are
        both terrible and are NOT the same terrible."""
        metric = MetricsRegistry.get(name)
        target = torch.rand(1, 1, 32, 32, generator=torch.Generator().manual_seed(0))

        scores = [
            float(metric(target + offset, target)) for offset in (50.0, 200.0, 1000.0)
        ]

        assert all(s < -30.0 for s in scores), f"{name} still bounded below: {scores}"
        assert len(set(scores)) == len(scores), (
            f"{name} returned duplicate scores {scores} — a saturated selection "
            "metric makes best-checkpoint selection a tie-break"
        )
        assert scores == sorted(scores, reverse=True), "worse input must score lower"

    @pytest.mark.parametrize("name", ["psnr", "robust_mri_psnr"])
    def test_ordinary_scores_are_unchanged(self, name):
        """Removing a bound must not move any value that was inside it."""
        metric = MetricsRegistry.get(name)
        gen = torch.Generator().manual_seed(0)
        target = torch.rand(1, 1, 64, 64, generator=gen)
        pred = (target + 0.05 * torch.randn(1, 1, 64, 64, generator=gen)).clamp(0, 1)

        value = float(metric(pred, target))
        assert 15.0 < value < 40.0, f"{name} moved out of its ordinary range: {value}"


class TestExactMatchOutranksEveryImperfectPrediction:
    """The `mse == 0` sentinel did not survive the clamp it was calibrated to.

    `torch.clamp(psnr, max=100.0)` and `if mse == 0: return 100.0` encoded the
    same constant for different reasons. Removing the clamp left the sentinel
    behind, and it inverted the order these metrics exist to impose: an exact
    match scored 100.0 dB while a prediction with 1e-7 noise scored 139.7 dB.
    Both are `higher_is_better`, so best-checkpoint selection preferred the
    imperfect model by ~40 dB, in exactly the near-perfect regime where identity
    collapse and pass-through facades live (pitfall #20).

    Under the clamp the two merely TIED, which is why the sentinel looked
    harmless for as long as the bound was there.
    """

    @pytest.mark.parametrize("name", ["psnr", "robust_mri_psnr"])
    def test_a_perfect_prediction_scores_strictly_highest(self, name):
        metric = MetricsRegistry.get(name)
        gen = torch.Generator().manual_seed(0)
        target = torch.rand(1, 1, 32, 32, generator=gen) + 0.2

        exact = float(metric(target.clone(), target))
        # 1e-7 is the regime the sentinel got wrong; the coarser scales guard
        # against a fix that only reorders the extreme end.
        worse = [
            float(
                metric(
                    target + sigma * torch.randn(target.shape, generator=gen), target
                )
            )
            for sigma in (1e-7, 1e-5, 1e-3)
        ]

        assert all(exact > w for w in worse), (
            f"{name}: exact match scored {exact}, below {worse}. A worse "
            "reconstruction outranking a perfect one inverts model selection."
        )

    @pytest.mark.parametrize("name", ["psnr", "robust_mri_psnr"])
    def test_the_exact_match_score_is_finite(self, name):
        """`inf` would read as 'best' to a human and as 'skip' to the NaN gate.

        `training_loop` gates `save_best` on `math.isfinite(monitor_value)`, so
        returning `inf` for a perfect match would silently refuse to checkpoint
        the one model that earned it.
        """
        metric = MetricsRegistry.get(name)
        target = torch.rand(1, 1, 16, 16, generator=torch.Generator().manual_seed(1))

        value = float(metric(target.clone(), target))

        assert math.isfinite(value), f"{name} returned {value} on an exact match"

    @pytest.mark.parametrize("name", ["psnr", "robust_mri_psnr"])
    def test_scores_are_monotone_in_error(self, name):
        """Monotonicity is the only property selection actually needs."""
        metric = MetricsRegistry.get(name)
        gen = torch.Generator().manual_seed(2)
        target = torch.rand(1, 1, 32, 32, generator=gen) + 0.2

        scores = [
            float(
                metric(
                    target + sigma * torch.randn(target.shape, generator=gen), target
                )
            )
            for sigma in (1e-4, 1e-3, 1e-2, 1e-1)
        ]

        assert scores == sorted(
            scores, reverse=True
        ), f"{name} not monotone in error: {scores}"


class TestTheTwoPSNRsMeasureDifferentThings:
    """`psnr` is canonical whole-image; `robust_mri_psnr` is foreground-restricted.

    They are SUPPOSED to disagree. Pinned so a future "reconciliation" cannot
    quietly collapse one into the other.
    """

    @staticmethod
    def _phantom(h=128, w=128):
        """Mostly-black MRI-like frame with a bright anatomy disk."""
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij"
        )
        disk = (torch.sqrt(xx**2 + yy**2) < 0.55).float()
        gen = torch.Generator().manual_seed(0)
        amp = 0.6 + 0.4 * torch.rand(h, w, generator=gen)
        return (disk * amp).unsqueeze(0).unsqueeze(0)

    def test_background_only_noise_penalizes_whole_image_psnr_but_not_the_robust_one(
        self,
    ):
        """The defining behaviour: corrupting air must not cost anatomical fidelity."""
        target = self._phantom()
        background = (target < 1e-5).float()
        gen = torch.Generator().manual_seed(1)
        noisy_air = (
            target + 0.2 * torch.randn(target.shape, generator=gen) * background
        ).clamp(0, 1)

        plain = float(MetricsRegistry.get("psnr")(noisy_air, target))
        robust = float(MetricsRegistry.get("robust_mri_psnr")(noisy_air, target))

        assert (
            plain < 30.0
        ), f"whole-image psnr should be penalized by air noise, got {plain}"
        assert robust > plain + 20.0, (
            f"robust_mri_psnr ({robust}) must ignore background corruption that "
            f"whole-image psnr ({plain}) is penalized by — that is the whole point"
        )

    def test_both_degrade_together_when_the_anatomy_itself_is_corrupted(self):
        """Restricting to tissue must not make the metric blind to tissue error."""
        target = self._phantom()
        gen = torch.Generator().manual_seed(2)
        noisy = (target + 0.05 * torch.randn(target.shape, generator=gen)).clamp(0, 1)

        plain = float(MetricsRegistry.get("psnr")(noisy, target))
        robust = float(MetricsRegistry.get("robust_mri_psnr")(noisy, target))

        assert abs(plain - robust) < 6.0, (
            f"under uniform noise the two should track within a few dB "
            f"(psnr={plain}, robust={robust})"
        )


class TestImportWritesNoEnvironment:
    """Importing this module must not mutate the process environment (#1250).

    The module head used to run, at import time::

        os.environ.setdefault("TMPDIR", "/tmp/<username>")
        if torch.cuda.is_available():
            os.environ["TORCH_CUDA_EAGER_CACHE_MANAGER"] = "1"

    Three separate defects, and the third is what made it invisible:

    * ``/tmp/<username>`` hardcoded one developer's username; ``/tmp`` is sticky,
      so on a shared node that directory belongs to whoever created it first.
    * ``TMPDIR`` is *tier 2* of ``env_resolver.resolve_cache_root``. A metrics
      import therefore silently redirected the framework-wide cache root, and
      whether it won depended on import order -- which no caller controls.
    * the assignment sat *below* this module's own ``import torch``. PyTorch
      reads these variables when the CUDA allocator initialises, so the write
      was inert on its own terms. ``main.py`` says exactly this in a comment
      and puts its equivalent line above ``import torch``.

    Checked in a subprocess rather than with ``importlib.reload``: reloading
    re-runs this module's ``@register_metric`` decorators and trips duplicate
    registration, so a reload-based test would fail for a reason unrelated to
    what it claims to measure.
    """

    #: Every variable the deleted block touched, plus the resolver tier it fed.
    FORBIDDEN = ("TMPDIR", "TORCH_CUDA_EAGER_CACHE_MANAGER", "SPECTRAMR_CACHE_ROOT")

    def _import_in_clean_subprocess(self) -> set[str]:
        """Import the module with the forbidden vars unset; report which appear."""
        import json
        import os
        import subprocess
        import sys

        import spectramr

        # Point the child at the SAME tree this test imported from. In a git
        # worktree an inherited PYTHONPATH otherwise resolves to the main
        # checkout, and the child would import a different file than the parent.
        src_root = str(pathlib.Path(spectramr.__file__).resolve().parent.parent)

        env = {k: v for k, v in os.environ.items() if k not in self.FORBIDDEN}
        env["PYTHONPATH"] = os.pathsep.join(p for p in (src_root, env.get("PYTHONPATH", "")) if p)

        code = (
            "import os, json, sys\n"
            f"forbidden = {list(self.FORBIDDEN)!r}\n"
            "import spectramr.core.metrics.evaluation_metrics  # noqa: F401\n"
            "json.dump([v for v in forbidden if v in os.environ], sys.stdout)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
        )
        assert proc.returncode == 0, f"import failed:\n{proc.stderr[-4000:]}"
        return set(json.loads(proc.stdout))

    def test_import_sets_no_cache_environment_variables(self) -> None:
        written = self._import_in_clean_subprocess()
        assert written == set(), (
            f"importing spectramr.core.metrics.evaluation_metrics set "
            f"{sorted(written)}. main.py owns this bootstrap -- it calls "
            "configure_cache_environment() above `import torch`, and every "
            "entry point reaches it. A write here is both import-order-"
            "dependent and (being below `import torch`) inert."
        )

    def test_module_body_contains_no_environment_write(self) -> None:
        """No import-time ``os.environ`` write, checked structurally.

        Deliberately an AST walk and not a substring search. The module
        docstring quotes the three removed lines -- with the username placeheld,
        the rest byte-for-byte -- so the next reader knows what was there -- a text search cannot tell that
        explanation apart from live code, and would fail on the fixed file.
        Only the parsed module body distinguishes the two.

        Scope is the module body, not the whole file: a write inside a function
        is a different (and legitimate) thing. What was wrong here was that it
        ran on ``import``.
        """
        from pathlib import Path

        from spectramr.core.metrics import evaluation_metrics
        from tests.fixtures.package_scan import module_level_environ_writes

        # The whole package: getsource() of a package is only its __init__.py.
        em = Path(evaluation_metrics.__file__)
        offenders = module_level_environ_writes(em.parent if em.name == "__init__.py" else em)
        assert offenders == [], (
            f"module-level os.environ write(s) reintroduced: {offenders}. "
            "main.py owns environment bootstrap; see this module's docstring."
        )


# ---------------------------------------------------------------------------
# Issue #1347 — PSNR is graded per sample, then averaged.
#
# ``20*log10(DR/sqrt(MSE))`` is concave in MSE, so reducing MSE over a whole
# batch and taking the log ONCE is not the mean of the per-sample scores. The
# published number then depends on how the loader happened to group the images:
# 14.3 dB across batch_size 1 -> 24 on a heterogeneous 24-image set, with the
# predictions held bit-identical.
#
# The effect is driven by heterogeneity ACROSS samples and nearly vanishes on
# uniform synthetic data (0.005 dB), which is why every fixture in this suite
# was blind to it. Every fixture below is therefore deliberately heterogeneous.
# ---------------------------------------------------------------------------


def _heterogeneous_pair(n=24, h=8, w=8, seed=11):
    """``(preds, target)`` whose per-image error spans three decades."""
    g = torch.Generator().manual_seed(seed)
    target = torch.rand(n, 1, h, w, generator=g)
    scales = torch.logspace(-3, -0.5, n).view(n, 1, 1, 1)
    preds = (target + scales * torch.randn(n, 1, h, w, generator=g)).clamp(0, 1)
    return preds, target


def _sample_weighted_epoch(metric, preds, target, batch_size):
    """What ``_run_validation`` now computes: sum(score * n) / sum(n)."""
    total = 0.0
    seen = 0
    for start in range(0, preds.shape[0], batch_size):
        chunk = slice(start, start + batch_size)
        n = preds[chunk].shape[0]
        total += float(metric(preds[chunk], target[chunk])) * n
        seen += n
    return total / seen


class TestPSNRIsGradedPerSample:
    def test_batch_size_does_not_move_the_epoch_score(self):
        """The defect, stated as the property it violates.

        Bit-identical predictions, eight groupings, one number. At the parent
        commit the same loop spans ~14 dB.
        """
        from spectramr.core.metrics.evaluation_metrics import PSNR

        preds, target = _heterogeneous_pair()
        metric = PSNR(data_range=1.0)
        grouping = (1, 2, 3, 4, 6, 8, 12, 24)
        scores = [_sample_weighted_epoch(metric, preds, target, bs) for bs in grouping]
        assert max(scores) - min(scores) < 1e-4, (
            "epoch PSNR moved with batch_size on bit-identical predictions: "
            f"{[round(s, 4) for s in scores]}"
        )

    def test_a_batch_score_is_the_mean_of_its_per_image_scores(self):
        """Jensen, pinned directly: no batch-level MSE reduction survives."""
        from spectramr.core.metrics.evaluation_metrics import PSNR

        preds, target = _heterogeneous_pair()
        metric = PSNR(data_range=1.0)
        per_image = torch.tensor(
            [float(metric(preds[i : i + 1], target[i : i + 1])) for i in range(24)]
        )
        assert float(metric(preds, target)) == pytest.approx(float(per_image.mean()), abs=1e-4)

    def test_a_single_sample_batch_reproduces_the_pre_fix_formula(self):
        """The old formula is the ``N == 1`` case of the new one.

        This is the invariant that covers every per-image caller at once --
        sim2rank grades one image at a time, and its ~137 metrics must not move.
        """
        import torch.nn.functional as F

        from spectramr.core.metrics.evaluation_metrics import PSNR

        preds, target = _heterogeneous_pair(n=1)
        mse = F.mse_loss(preds, target, reduction="mean")
        expected = 20 * torch.log10(torch.tensor(1.0) / (torch.sqrt(mse) + 1e-10))
        assert float(PSNR(data_range=1.0)(preds, target)) == pytest.approx(
            float(expected), abs=1e-6
        )

    def test_a_tensor_with_no_sample_axis_is_one_sample(self):
        """A bare ``(C, H, W)`` must not have its channel axis read as a batch.

        ``reduction="mean"`` was dimension-agnostic; a per-sample reduction is
        not, so a direct caller passing an unbatched image is exactly where the
        fix could re-create the defect one layer down.
        """
        from spectramr.core.metrics.evaluation_metrics import PSNR

        metric = PSNR(data_range=1.0)
        g = torch.Generator().manual_seed(3)
        target = torch.rand(4, 8, 8, generator=g)  # 4 channels, spanning ranges
        target[0] *= 0.01  # one very dark channel -> a batch reading would move
        preds = (target + 0.05 * torch.randn(4, 8, 8, generator=g)).clamp(0, 1)
        assert float(metric(preds, target)) == pytest.approx(
            float(metric(preds.unsqueeze(0), target.unsqueeze(0))), abs=1e-6
        )

    def test_kspace_data_range_is_resolved_per_sample(self):
        """``domain="kspace"`` derives its range from the target's peak.

        Taken over the batch, the loudest spectrum sets the reference for every
        other one -- the same batch-composition dependence, arriving through the
        range instead of the reduction.
        """
        from spectramr.core.metrics.evaluation_metrics import PSNR

        metric = PSNR(domain="kspace")
        g = torch.Generator().manual_seed(5)
        quiet = torch.rand(1, 1, 8, 8, generator=g) * 0.01
        loud = torch.rand(1, 1, 8, 8, generator=g) * 100.0
        target = torch.cat([quiet, loud])
        preds = target * 0.9
        alone = [float(metric(preds[i : i + 1], target[i : i + 1])) for i in range(2)]
        assert float(metric(preds, target)) == pytest.approx(sum(alone) / 2, abs=1e-4)

    def test_use_target_max_range_is_resolved_per_sample(self):
        """``use_target_max`` is documented as a per-IMAGE range. Make it one."""
        from spectramr.core.metrics.evaluation_metrics import PSNR

        metric = PSNR(use_target_max=True)
        g = torch.Generator().manual_seed(6)
        dark = torch.rand(1, 1, 8, 8, generator=g) * 0.2
        bright = torch.rand(1, 1, 8, 8, generator=g)
        target = torch.cat([dark, bright])
        preds = (target + 0.02 * torch.randn(2, 1, 8, 8, generator=g)).clamp(min=0)
        alone = [float(metric(preds[i : i + 1], target[i : i + 1])) for i in range(2)]
        assert float(metric(preds, target)) == pytest.approx(sum(alone) / 2, abs=1e-4)

    def test_the_contract_range_is_deliberately_not_per_sample(self):
        """The default path resolves a CONTRACT, not an extent -- keep it batch-wide.

        A per-sample sign test would read an all-positive sample of a [-1, 1]
        dataset as [0, 1] and halve its range. This pins the decision, not an
        accident: sample 0 is all-positive, sample 1 is signed, and both must be
        graded at DR = 2.
        """
        from spectramr.core.metrics.evaluation_metrics import PSNR

        metric = PSNR()
        g = torch.Generator().manual_seed(7)
        positive = torch.rand(1, 1, 8, 8, generator=g)
        signed = torch.rand(1, 1, 8, 8, generator=g) * 2.0 - 1.0
        target = torch.cat([positive, signed])
        preds = target.clone()
        preds[0, 0, 0, 0] += 0.1
        batched = float(metric(preds, target))
        # Sample 0 alone resolves DR = 1 (it has no negatives), so a per-sample
        # range would score it 20*log10(2) = 6.02 dB lower than the batch does.
        alone = float(metric(preds[:1], target[:1]))
        assert alone < batched
        two = float(metric(preds[:1], target[:1], data_range=2.0))
        assert two - alone == pytest.approx(20 * math.log10(2.0), abs=1e-4)

    def test_an_all_zero_kspace_sample_stays_finite(self):
        """The empty-spectrum fallback survives the vectorised range."""
        from spectramr.core.metrics.evaluation_metrics import PSNR

        target = torch.cat([torch.zeros(1, 1, 8, 8), torch.rand(1, 1, 8, 8)])
        preds = target + 0.01
        assert math.isfinite(float(PSNR(domain="kspace")(preds, target)))

    def test_the_per_image_range_paths_no_longer_sync(self):
        """Both per-image range branches used ``.item()`` on a device tensor.

        That is one GPU sync per range-sensitive metric per validation batch
        (non-negotiable 9). Vectorising the range removed them; pin it by AST so
        a future edit cannot put a sync back while the numbers stay right.
        """
        import ast
        import inspect
        import textwrap

        from spectramr.core.metrics.evaluation_metrics import PSNR

        tree = ast.parse(textwrap.dedent(inspect.getsource(PSNR.compute_metric)))
        syncs = [
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"item", "tolist", "cpu", "numpy"}
        ]
        assert syncs == [], f"host sync reintroduced into PSNR.compute_metric: {syncs}"


def test_power_spectrum_radial_profile_matches_per_bin_loop() -> None:
    """The scatter-based profile equals the per-bin, per-sample mask loop it replaced."""
    import torch

    from spectramr.core.metrics.evaluation_metrics import PowerSpectrumConsistency
    from spectramr.infrastructure.physics.fft_ops import fft2c

    torch.manual_seed(0)
    m = PowerSpectrumConsistency(num_bins=12)
    img = torch.randn(3, 2, 33, 40)
    power = (torch.abs(fft2c(img)) ** 2).mean(dim=1)
    H, W = img.shape[-2:]
    cy, cx = H // 2, W // 2
    yy, xx = torch.meshgrid(torch.arange(H) - cy, torch.arange(W) - cx, indexing="ij")
    r = torch.sqrt(xx**2 + yy**2).float()
    edges = torch.linspace(0, min(cy, cx), 13)
    ref = torch.zeros(3, 12)
    for i in range(12):
        mask = (r >= edges[i]) & (r < edges[i + 1])
        for b in range(3):
            if mask.sum() > 0:
                ref[b, i] = power[b][mask].mean()
    torch.testing.assert_close(m.radial_profile(img), ref, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(
    "shape",
    [(1, 1, 64, 64), (1, 1, 128, 128), (1, 1, 192, 192, 16), (1, 1, 16, 192, 192)],
)
def test_ms_ssim_declares_images_below_the_scale_floor_not_applicable(shape) -> None:
    from spectramr.core.metrics.outcome import MetricNotApplicableError, NotApplicableReason

    ms_ssim = MetricsRegistry.get("ms_ssim")
    x = torch.rand(*shape)
    with pytest.raises(MetricNotApplicableError) as exc:
        ms_ssim.compute_metric(x, x)
    assert exc.value.reason == NotApplicableReason.IMAGE_TOO_SMALL_FOR_METRIC


def test_ms_ssim_still_scores_a_large_enough_image() -> None:
    ms_ssim = MetricsRegistry.get("ms_ssim")
    x = torch.rand(1, 1, 176, 176)
    assert float(ms_ssim.compute_metric(x, x)) == pytest.approx(1.0, abs=1e-4)


def _stub_med_fid_extractor(monkeypatch) -> None:
    """Stand in for Inception (no download): the Frechet maths runs on 7x7 pooled pixels."""
    import torch.nn.functional as F

    from spectramr.core.metrics.evaluation_metrics import MedFID

    monkeypatch.setattr(MedFID, "_setup_extractor", lambda self: setattr(self, "_model_available", True))
    monkeypatch.setattr(
        MedFID,
        "extract_features",
        lambda self, img: F.adaptive_avg_pool2d(img, (7, 7)).flatten(1),
    )


def test_med_fid_computes_on_current_scipy(monkeypatch) -> None:
    """``sqrtm(..., disp=False)`` raised TypeError on SciPy >= 1.18, so every MedFID read NaN."""
    import torch

    from spectramr.core.metrics.evaluation_metrics import MedFID

    _stub_med_fid_extractor(monkeypatch)
    metric = MedFID(feature_dim=49)
    g = torch.Generator().manual_seed(0)
    metric.update(torch.rand(40, 1, 14, 14, generator=g), torch.rand(40, 1, 14, 14, generator=g) + 0.5)
    value = float(metric.compute())
    assert math.isfinite(value) and value > 0


def test_cjv_scores_a_non_contiguous_image() -> None:
    import torch

    torch.manual_seed(0)
    img = torch.rand(1, 1, 48, 64)
    view = img.transpose(-1, -2)  # the fov_foldover sweep hands over a strided view
    assert not view.is_contiguous()
    metric = MetricsRegistry.get("cjv")
    assert float(metric(view, view)) == pytest.approx(
        float(metric(view.contiguous(), view.contiguous())), nan_ok=True
    )


def _mixed_scale_pair(n=6, seed=3):
    """Targets whose range and error both differ per image."""
    import torch

    g = torch.Generator().manual_seed(seed)
    scales = torch.logspace(-2, 0, n).view(n, 1, 1, 1)
    target = torch.rand(n, 1, 16, 16, generator=g) * scales
    preds = target + 0.1 * scales.flip(0) * torch.randn(n, 1, 16, 16, generator=g)
    return preds, target


def test_nrmse_of_a_batch_is_the_mean_of_its_per_image_scores() -> None:
    import torch

    preds, target = _mixed_scale_pair()
    metric = MetricsRegistry.get("nrmse")
    per_image = torch.stack([metric(preds[i : i + 1], target[i : i + 1]) for i in range(len(preds))])
    assert float(metric(preds, target)) == pytest.approx(float(per_image.mean()), rel=1e-5)


@pytest.mark.parametrize("two_channel", [False, True])
def test_robust_mri_psnr_of_a_batch_is_the_mean_of_its_per_image_scores(two_channel) -> None:
    import torch

    preds, target = _mixed_scale_pair()
    if two_channel:  # real/imag encoding: the magnitude drops the channel axis
        preds, target = torch.cat([preds, 0.5 * preds], 1), torch.cat([target, 0.5 * target], 1)
    metric = MetricsRegistry.get("robust_mri_psnr")
    per_image = torch.stack([metric(preds[i : i + 1], target[i : i + 1]) for i in range(len(preds))])
    assert float(metric(preds, target)) == pytest.approx(float(per_image.mean()), rel=1e-5)


def test_robust_mri_psnr_scores_an_empty_slice_beside_a_tissue_slice() -> None:
    import torch

    preds, target = _mixed_scale_pair(n=2)
    target[0] = 0.0
    metric = MetricsRegistry.get("robust_mri_psnr")
    per_image = torch.stack([metric(preds[i : i + 1], target[i : i + 1]) for i in range(2)])
    assert float(metric(preds, target)) == pytest.approx(float(per_image.mean()), rel=1e-5)


def test_nmse_of_a_batch_is_the_mean_of_its_per_image_scores() -> None:
    import torch

    preds, target = _mixed_scale_pair()
    metric = MetricsRegistry.get("nmse")
    per_image = torch.stack([metric(preds[i : i + 1], target[i : i + 1]) for i in range(len(preds))])
    assert float(metric(preds, target)) == pytest.approx(float(per_image.mean()), rel=1e-5)


def test_nmse_of_an_all_zero_target_is_its_plain_mse() -> None:
    """An empty slice used to score mse / 1e-10 and swamp every epoch mean it joined."""
    preds, target = _mixed_scale_pair(n=2)
    target[0] = 0.0
    metric = MetricsRegistry.get("nmse")
    alone = float(metric(preds[:1], target[:1]))
    assert alone == pytest.approx(float(preds[0].pow(2).mean()), rel=1e-5)
    both = float(metric(preds, target))
    assert both == pytest.approx((alone + float(metric(preds[1:], target[1:]))) / 2, rel=1e-5)


@pytest.mark.parametrize("name", ["fsim", "vif"])
def test_eight_bit_constants_follow_the_declared_data_range(name) -> None:
    """The same image pair on a [0, 1] and a [0, 255] scale is the same score."""
    import torch

    g = torch.Generator().manual_seed(5)
    target = torch.rand(2, 1, 48, 48, generator=g)
    preds = (target + 0.2 * torch.randn(2, 1, 48, 48, generator=g)).clamp(0, 1)
    metric = MetricsRegistry.get(name)
    unit = float(metric(preds, target, data_range=1.0))
    eight_bit = float(metric(preds * 255, target * 255, data_range=255.0))
    assert unit == pytest.approx(eight_bit, abs=2e-3)
    assert unit < 0.99  # the constants no longer drown a visibly degraded image


@pytest.mark.parametrize("name", ["fsim", "vif"])
def test_fsim_and_vif_are_the_mean_of_their_per_sample_scores(name) -> None:
    """A bright and a dim sample pooled together used to be graded by the bright one."""
    import torch

    g = torch.Generator().manual_seed(11)
    target = torch.rand(2, 1, 48, 48, generator=g)
    target[1] *= 0.05
    noise = torch.randn(2, 1, 48, 48, generator=g)
    preds = target + torch.tensor([0.02, 0.2]).view(2, 1, 1, 1) * target * noise
    metric = MetricsRegistry.get(name)
    each = [float(metric(preds[i : i + 1], target[i : i + 1], data_range=1.0)) for i in range(2)]
    assert abs(each[0] - each[1]) > 1e-3
    both = float(metric(preds, target, data_range=1.0))
    assert both == pytest.approx(sum(each) / 2, abs=1e-5)


def test_ms_ssim_honours_the_declared_data_range() -> None:
    """Rescaling a pair and declaring the new range leaves the score where it was."""
    import torch

    g = torch.Generator().manual_seed(7)
    target = torch.rand(2, 1, 176, 176, generator=g)
    preds = (target + 0.1 * torch.randn(2, 1, 176, 176, generator=g)).clamp(0, 1)
    metric = MetricsRegistry.get("ms_ssim")
    unit = float(metric(preds, target, data_range=1.0))
    scaled = float(metric(preds * 4, target * 4, data_range=4.0))
    assert unit == pytest.approx(scaled, abs=1e-5)
    assert float(metric(preds, target, data_range=4.0)) > unit + 1e-3


@pytest.mark.parametrize(
    "name", ["clinical_ssim", "gradient_error", "gmsd", "fsim", "vif", "hfen"]
)
def test_core_metrics_score_a_depth_last_volume_as_its_slices(name: str) -> None:
    """A ``[B, C, H, W, D]`` volume grades like its ``(H, W)`` slices stacked in the batch."""
    from spectramr.core.metrics import evaluation_metrics, hfen

    gen = torch.Generator().manual_seed(0)
    target = torch.rand(2, 1, 32, 32, 3, generator=gen)
    preds = (target + 0.1 * torch.rand(2, 1, 32, 32, 3, generator=gen)).clamp(0, 1)
    from spectramr.core.volume_layout import fold_depth_into_batch

    (preds_2d, target_2d), depth = fold_depth_into_batch(preds, target)
    assert depth == 3

    if name == "hfen":
        metric = hfen.HFENMetric()
        volume, slices = metric(preds, target), metric(preds_2d, target_2d)
    else:
        cls = {
            "clinical_ssim": evaluation_metrics.ClinicalSSIM,
            "gradient_error": evaluation_metrics.GradientError,
            "gmsd": evaluation_metrics.GMSD,
            "fsim": evaluation_metrics.FSIM,
            "vif": evaluation_metrics.VIF,
        }[name]
        metric = cls()
        volume = metric.compute_metric(preds, target, data_range=1.0)
        slices = metric.compute_metric(preds_2d, target_2d, data_range=1.0)
    torch.testing.assert_close(torch.as_tensor(volume), torch.as_tensor(slices))


def _med_fid_without_inception(monkeypatch):  # stubbed extractor, no weights
    from spectramr.core.metrics.evaluation_metrics import MedFID

    _stub_med_fid_extractor(monkeypatch)
    return MedFID()


def test_med_fid_refuses_a_single_image(monkeypatch):
    """One image has no covariance; the metric used to stall in sqrtm on a NaN matrix."""
    import pytest
    import torch

    metric = _med_fid_without_inception(monkeypatch)
    image = torch.rand(1, 1, 16, 16)
    with pytest.raises(ValueError, match="at least two images"):
        metric.compute_metric(image, image)


def test_med_fid_scores_a_batch(monkeypatch):
    import torch

    metric = _med_fid_without_inception(monkeypatch)
    torch.manual_seed(0)
    value = metric.compute_metric(torch.rand(4, 1, 16, 16), torch.rand(4, 1, 16, 16))
    assert torch.isfinite(value)


# ---------------------------------------------------------------------------
# Per-slice clinical_ssim, complex kspace_error, relative-threshold phase_mse.
# ---------------------------------------------------------------------------
def _phantom_pair(seed: int, level: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 48), torch.linspace(-1, 1, 48), indexing="ij")
    disk = ((yy / 0.8) ** 2 + (xx / 0.6) ** 2 < 1).float()
    target = level * disk * (0.6 + 0.4 * torch.rand(48, 48, generator=g))
    pred = target + 0.05 * level * torch.randn(48, 48, generator=g)
    return pred[None, None], target[None, None]


def _peak(t: torch.Tensor) -> torch.Tensor:
    return t.abs().reshape(t.shape[0], -1).amax(dim=1)


class TestClinicalSSIMPerSlice:
    """A slice's score must not depend on the slices it shares a batch with."""

    def test_dim_slice_scores_the_same_next_to_a_bright_batch_mate(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import ClinicalSSIM

        p_dim, t_dim = _phantom_pair(0, level=0.5)
        p_bright, t_bright = _phantom_pair(1, level=1.0)
        pred, target = torch.cat([p_dim, p_bright]), torch.cat([t_dim, t_bright])
        metric = ClinicalSSIM()
        alone = [
            float(metric(p, t, slice_data_range=_peak(t)))
            for p, t in ((p_dim, t_dim), (p_bright, t_bright))
        ]
        batched = float(metric(pred, target, slice_data_range=_peak(target)))
        assert batched == pytest.approx(sum(alone) / 2, abs=1e-6)
        # PLANTED: the batch peak as the range (the old path) moves the dim slice.
        pooled_range = float(metric(p_dim, t_dim, data_range=float(target.abs().max())))
        assert pooled_range != pytest.approx(alone[0], abs=1e-3)

    def test_auto_mask_and_mean_are_per_slice_without_a_slice_range(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import ClinicalSSIM

        p_a, t_a = _phantom_pair(2, level=0.04)
        p_b, t_b = _phantom_pair(3, level=1.0)
        metric = ClinicalSSIM(data_range=1.0)
        alone = [float(metric(p_a, t_a)), float(metric(p_b, t_b))]
        batched = float(metric(torch.cat([p_a, p_b]), torch.cat([t_a, t_b])))
        assert batched == pytest.approx(sum(alone) / 2, abs=1e-6)

    def test_identical_is_one_and_an_empty_slice_drops_out(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import ClinicalSSIM

        _, t = _phantom_pair(4)
        metric = ClinicalSSIM(data_range=1.0)
        assert float(metric(t, t)) == pytest.approx(1.0, abs=1e-5)
        pred = torch.cat([t, torch.rand_like(t)])
        target = torch.cat([t, torch.zeros_like(t)])
        assert float(metric(pred, target)) == pytest.approx(1.0, abs=1e-5)
        assert math.isnan(float(metric(torch.rand_like(t), torch.zeros_like(t))))


class TestKSpaceErrorIsComplex:
    def test_global_phase_rotation_is_caught(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import KSpaceError
        from spectramr.infrastructure.physics.fft_ops import fft2c

        _, t = _phantom_pair(5)
        target = t.to(torch.complex64)
        rotated = target * torch.exp(torch.tensor(1j * math.pi / 3))
        metric = KSpaceError()
        expected = float(fft2c(target).abs().mean()) * abs(complex(math.cos(math.pi / 3), math.sin(math.pi / 3)) - 1)
        assert float(metric(rotated, target)) == pytest.approx(expected, rel=1e-5)
        assert float(metric(target, target)) == pytest.approx(0.0, abs=1e-7)
        # The magnitudes agree, so a magnitude spectrum would read 0: refused instead.
        from spectramr.core.metrics.complex_input import PhaseBlindInputError

        with pytest.raises(PhaseBlindInputError):
            metric(rotated.abs(), target.abs())

    def test_kspace_domain_is_compared_as_given(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import KSpaceError

        k = torch.randn(1, 1, 8, 8, dtype=torch.complex64)
        assert float(KSpaceError()(k + 1.0, k, domain="kspace")) == pytest.approx(1.0, rel=1e-6)

    def test_registered_requires_complex(self) -> None:
        assert MetricsRegistry.requires_complex("kspace_error")


class TestKSpaceErrorCombinedVersusPerCoil:
    """Two definitions, two names: the coil count of the input decides which one applies."""

    def test_per_coil_is_the_mean_of_each_coils_error(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import KSpaceErrorPerCoil

        k = torch.randn(2, 4, 8, 8, dtype=torch.complex64)
        shift = torch.tensor([0.5, 1.0, 2.0, 4.0]).view(1, 4, 1, 1)  # a known error per coil
        value = float(KSpaceErrorPerCoil()(k + shift, k, domain="kspace"))
        assert value == pytest.approx(float(shift.mean()), rel=1e-6)
        assert float(KSpaceErrorPerCoil()(k, k, domain="kspace")) == 0.0

    def test_zero_inputs_score_zero(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import (
            KSpaceErrorCombined,
            KSpaceErrorPerCoil,
        )

        z1 = torch.zeros(1, 1, 8, 8, dtype=torch.complex64)
        z4 = torch.zeros(1, 4, 8, 8, dtype=torch.complex64)
        assert float(KSpaceErrorCombined()(z1, z1)) == 0.0
        assert float(KSpaceErrorPerCoil()(z4, z4)) == 0.0

    def test_combined_refuses_per_coil_input(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import KSpaceErrorCombined

        k = torch.randn(1, 4, 8, 8, dtype=torch.complex64)
        with pytest.raises(ValueError, match="kspace_error_per_coil"):
            KSpaceErrorCombined()(k, k)

    def test_per_coil_refuses_a_combined_image(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import KSpaceErrorPerCoil

        x = torch.randn(1, 1, 8, 8, dtype=torch.complex64)
        with pytest.raises(ValueError, match="kspace_error_combined"):
            KSpaceErrorPerCoil()(x, x)

    def test_registered_requires_complex(self) -> None:
        assert MetricsRegistry.requires_complex("kspace_error_combined")
        assert MetricsRegistry.requires_complex("kspace_error_per_coil")


class TestPhaseMSEPerSlice:
    def test_scale_does_not_move_the_support(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import PhaseMSE

        _, t = _phantom_pair(6)
        target = t.to(torch.complex64)
        pred = target * torch.exp(torch.tensor(1j * 0.3))
        for scale in (1e-3, 1.0, 1e3):
            assert float(PhaseMSE()(scale * pred, scale * target)) == pytest.approx(0.09, rel=1e-4)

    def test_slice_independent_of_batch_mate_and_nan_when_empty(self) -> None:
        from spectramr.core.metrics.evaluation_metrics import PhaseMSE

        _, t = _phantom_pair(7)
        a = t.to(torch.complex64)
        b = 0.01 * a
        pred = torch.cat([a * torch.exp(torch.tensor(1j * 0.2)), b * torch.exp(torch.tensor(1j * 0.4))])
        assert float(PhaseMSE()(pred, torch.cat([a, b]))) == pytest.approx((0.04 + 0.16) / 2, rel=1e-4)
        assert math.isnan(float(PhaseMSE()(a, torch.zeros_like(a))))


def test_legacy_unregistered_hfen_class_stays_deleted() -> None:
    """``hfen`` has one owner, ``core/metrics/hfen.py``; the unregistered L2 copy was dead."""
    from spectramr.core.metrics import evaluation_metrics

    assert not hasattr(evaluation_metrics, "HFEN")


def test_psnr_exact_match_is_finite_and_above_an_imperfect_score() -> None:
    """No mse == 0 sentinel: an exact match scores 200 dB at dr=1, above any imperfect one."""
    from spectramr.core.metrics.evaluation_metrics import PSNR

    target = torch.rand(1, 1, 8, 8, generator=torch.Generator().manual_seed(0))
    exact = float(PSNR(data_range=1.0)(target.clone(), target))
    worse = float(PSNR(data_range=1.0)(target + 0.01, target))
    assert math.isfinite(exact)
    assert exact > worse


def test_med_fid_refuses_when_inception_weights_cannot_load(monkeypatch):
    """No weights -> RuntimeError naming the cause (finalize records NaN), never pooled pixels."""
    import pytest
    import torch

    from spectramr.core.metrics import evaluation_metrics as em
    from spectramr.core.metrics.evaluation_metrics import med_fid

    def _no_weights(*args, **kwargs):
        raise OSError("weights download blocked")

    monkeypatch.setattr(med_fid, "inception_v3", _no_weights)
    metric = em.MedFID()
    assert metric._model_available is False
    with pytest.raises(RuntimeError, match="weights download blocked"):
        metric.update(torch.rand(4, 1, 16, 16), torch.rand(4, 1, 16, 16))
    with pytest.raises(RuntimeError, match="weights download blocked"):
        metric.compute()
    with pytest.raises(RuntimeError, match="weights download blocked"):
        metric.compute_metric(torch.rand(4, 1, 16, 16), torch.rand(4, 1, 16, 16))
