"""The measurement-aware metrics seam on the cold-diffusion validation path.

The trust functionals have been registered with ``needs=("mask", ...)`` since the
trust-functional work, and ``kspace_filling/PAPER.md`` advertises them as
reported, but **no shipped config could reach them** (2026-09-16). Three
independent reasons, one test each below:

1. ``_MEASUREMENT_AWARE_METRICS`` listed only two of the five names.
2. ``only=`` is an INTERSECTION with the computer's configured specs, and the
   validation computer is configured from ``validation.scoring.compute`` -- not
   ``metrics.compute``, which this seam's own comment named.
3. The context-free pass computes the same names as ``nan`` and its write-back
   ran *after* the seam, overwriting the measurement with the NaN.

These tests use the REAL ``ValidationMetricsComputer``. The stub they replaced
ignored ``only=`` and returned hard-coded values, so it proved the seam builds a
context and nothing at all about reachability from a YAML (non-negotiable 15:
a gate is only a gate for the violation shape you have watched it fail on).
"""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.core.metrics.acquired_bin_error import acquirable_bins
from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.heldout_ring_judge import HELDOUT_RING_METRICS
from spectramr.core.metrics.heldout_sampler_judge import KINDS as SAMPLER_KINDS
from spectramr.core.metrics.heldout_sampler_judge import SAMPLER_JUDGE_METRICS
from spectramr.core.metrics.heldout_selector import COMPOSITES
from spectramr.core.metrics.guide_gain import GUIDE_GAIN_METRICS
from spectramr.core.metrics.input_noise_gain import INPUT_NOISE_GAIN_METRICS
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.types import MetricSpec, ValidationMetricsConfig
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    merge_metric_passes,
)

WANTED = DiffusionTrainingStrategy._MEASUREMENT_AWARE_METRICS
_JUDGE = frozenset(HELDOUT_RING_METRICS) | frozenset(COMPOSITES)
_SAMPLER_STEMS = {
    stem for kind, (stem, *_) in SAMPLER_KINDS.items() if kind not in ("selector", "rings_closed")
}

#: What the ten attention_shootout arms actually declare today.
_SHIPPED_SCORING_COMPUTE = ["psnr", "robust_mri_psnr", "hfen"]
#: ``_batch``'s 8-line centre band measures every bin at rho < 1/2, so these rings have no
#: unmeasured bin and are NaN by declaration, not by failure.
_EMPTY_BY_CONSTRUCTION = frozenset(
    {
        "ring_power_ratio_mid1_unmeasured",
        "ring_power_ratio_mid2_unmeasured",
        *(
            f"{stem}_{ring}_unmeasured"
            for stem in (
                "ring_heldout_slope",
                "ring_unsupported_power",
                "ring_power_over_signal",
                "ring_heldout_slope_dev",
                "ring_power_over_signal_dev",
                "ring_guide_gain",
                "ring_guide_error_gap",
            )
            for ring in ("mid1", "mid2")
        ),
        # The selector averages three rings and is NaN when any ring is.
        "heldout_slope_dev_unmeasured",
        # The sampler judge on the same empty rings; its composite needs all three, and the
        # high ring's coherence needs mean power there, which a zero-filled mean has none of.
        *(f"{name}_{ring}" for name in _SAMPLER_STEMS for ring in ("mid1", "mid2")),
        "ring_coherence_gap_high",
        "heldout_sampler_spread_dev_unmeasured",
    }
)


class _Recorder:
    """Minimal logging_service stand-in: the seam warns through it."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def log_warning(self, msg: str) -> None:
        self.warnings.append(msg)


class _SpyComputer:
    """Records the call the seam makes, so the context itself can be asserted.

    Configured without the held-out judge unless ``judge`` is set: its names need references
    these tests do not serve, and the seam computes their pooling sums.
    """

    def __init__(self, judge: bool = False) -> None:
        self.calls: list[dict] = []
        self.judge = judge

    def compute(self, pred, target, *, only=None, **kwargs):
        self.calls.append({"pred": pred, "target": target, "only": only, **kwargs})
        names = [n for n in only or () if self.judge or n not in _JUDGE]
        return dict.fromkeys(names, 0.5)


def _computer(names: list[str]) -> ValidationMetricsComputer:
    return ValidationMetricsComputer(
        config=ValidationMetricsConfig(metrics=[MetricSpec.from_name(n) for n in names])
    )


def _host(logging_service: _Recorder | None = None) -> DiffusionTrainingStrategy:
    host = DiffusionTrainingStrategy.__new__(DiffusionTrainingStrategy)
    host._select_batch_compatible_smaps = lambda batch: None  # single-coil surrogate
    host.logging_service = logging_service or _Recorder()
    return host


def _interleaved(k: torch.Tensor) -> torch.Tensor:
    """Complex ``[B,C,H,W]`` -> real/imag interleaved ``[B,2C,H,W]`` (the model's layout)."""
    return torch.cat([k.real, k.imag], dim=1)


def _context(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> MetricContext:
    """Every field the seam's names read: the held-out judge's references and Sigma_n too."""
    return MetricContext(
        mask=mask,
        y_kspace=fft2c(target) * mask,
        pred_kspace=pred,
        heldout_a=target,
        heldout_b=target,
        acquirable=acquirable_bins(target),
        pred_alt=0.5 * pred,
        pred_null_guide=0.5 * pred,
        # A residual sampler's members: two draws around pred on the unmeasured bins.
        members=pred + 0.1 * torch.randn(2, *pred.shape, dtype=pred.dtype) * (1.0 - mask),
        mu=pred,
        residual_free=mask == 0,
        residual_gate=mask == 0,
        member_noise_factor=torch.eye(pred.shape[1], dtype=torch.complex64),
        generator=torch.Generator().manual_seed(0),
        # The unobservable-error fractions: one uniform coil and a white noise level.
        coil_maps=torch.ones_like(target),
        noise_cov=0.01 * torch.eye(pred.shape[1], dtype=torch.complex64),
    )


def _batch(fill: float = 1.0, h: int = 16, w: int = 16):
    """A hard-DC reconstruction whose null band is filled to ``fill`` x the truth."""
    torch.manual_seed(0)
    target = torch.randn(1, 1, h, w, dtype=torch.complex64)
    mask = torch.zeros(1, 1, h, w)
    mask[..., h // 2 - 4 : h // 2 + 4, :] = 1.0
    k = fft2c(target)
    pred = ifft2c(k * mask + fill * k * (1.0 - mask))
    measured = ifft2c(k * mask)
    return pred, target, measured, mask


# --- 1. the reachability bug -------------------------------------------------
def test_the_shipped_configured_set_intersects_to_nothing() -> None:
    """PLANTED: what every arm in the cohort got. Not NaN -- nothing at all."""
    pred, target, _, mask = _batch(fill=0.0)
    ctx = MetricContext(mask=mask, y_kspace=fft2c(target) * mask, pred_kspace=pred)
    out = _computer(_SHIPPED_SCORING_COMPUTE).compute(pred, target, only=WANTED, context=ctx)
    assert out == {}, (
        "an arm whose validation.scoring.compute omits these names must get NOTHING "
        "from the seam -- if this starts returning values, `only=` has stopped "
        "being an intersection and the seam has become a second owner of "
        "'which metrics does this arm grade on' (non-negotiable 17)"
    )


def test_the_widened_set_scores_on_the_context() -> None:
    """The fires-test: every declared name resolves to a finite number."""
    pred, target, _, mask = _batch(fill=0.0)
    ctx = _context(pred, target, mask)
    out = _computer([*_SHIPPED_SCORING_COMPUTE, *WANTED]).compute(
        pred, target, only=WANTED, context=ctx
    )
    assert set(out) == set(WANTED)
    assert all(math.isfinite(v) for k, v in out.items() if k not in _EMPTY_BY_CONSTRUCTION), out
    assert all(math.isnan(out[k]) for k in _EMPTY_BY_CONSTRUCTION), out
    # mid1 and mid2 have no unmeasured bin, so the gate opened nothing there.
    assert out["heldout_sampler_rings_closed"] == 2.0
    # The do-nothing signature, on a literally zero-filled reconstruction. ndcr is not
    # in it once the seam hands over pred_kspace: it then reads the coil k-space, not the image.
    assert out["eta_null"] == pytest.approx(0.0, abs=1e-5)
    assert out["nse_hall"] == pytest.approx(1.0, abs=1e-3)
    assert out["null_band_energy_deficit"] == pytest.approx(1.0, abs=1e-5)


def test_without_the_context_every_name_is_nan() -> None:
    """PLANTED: the value the context-free write-back used to win with."""
    pred, target, _, _ = _batch(fill=0.0)
    out = _computer([*_SHIPPED_SCORING_COMPUTE, *WANTED]).compute(pred, target, only=WANTED)
    assert set(out) == set(WANTED)
    assert all(math.isnan(v) for v in out.values()), out


def test_the_measurement_aware_pass_owns_its_keys() -> None:
    """PLANTED: the overwrite, through the helper the production path calls.

    ``_compute_validation_metrics`` runs the context-free pass over every
    configured spec and then writes it back as ``val_<k>``. For a
    ``needs=("mask",)`` name that pass is structurally NaN, so whichever dict
    wins decides whether the column carries a number or a hole. Reverting
    ``merge_metric_passes`` to ``{**measurement_aware, **context_free}`` turns
    this red.
    """
    pred, target, _, mask = _batch(fill=0.0)
    computer = _computer([*_SHIPPED_SCORING_COMPUTE, *WANTED])
    ctx = _context(pred, target, mask)

    context_free = dict(computer.compute(pred, target))
    measurement_aware = dict(computer.compute(pred, target, only=WANTED, context=ctx))
    assert all(math.isnan(context_free[k]) for k in WANTED), (
        "precondition: without a context these names ARE NaN -- if that stops "
        "being true this test no longer exercises the overwrite"
    )

    merged = merge_metric_passes(context_free, measurement_aware)
    finite = (k for k in WANTED if k not in _EMPTY_BY_CONSTRUCTION)
    assert all(math.isfinite(merged[k]) for k in finite), merged
    # The names the main pass owns are untouched by the merge. (Compared
    # NaN-aware: robust_mri_psnr is itself N/A on this synthetic complex input,
    # and ``nan == nan`` is False -- which would make this assert about float
    # semantics rather than about ownership.)
    for name in _SHIPPED_SCORING_COMPUTE:
        before, after = context_free[name], merged[name]
        assert after == before or (math.isnan(before) and math.isnan(after)), name


def test_the_declared_names_cover_the_claims_the_cohort_publishes() -> None:
    """PLANTED: shrinking the tuple back to its 2026-09-02 pair turns this red.

    Every other test here reads ``WANTED`` off the class, so it would narrow
    silently with the tuple. This one pins the CONTENT against what
    ``experiments/inprogress/kspace_filling/PAPER.md`` promises the report gives
    -- the null-space error fraction and the data-consistency residual -- plus
    the two that answer "how much of this was filled in" at all.
    """
    assert set(WANTED) >= {
        "ndcr",
        "nse_hall",
        "eta_null",
        "fabrication_excess",
        "null_band_energy_deficit",
    }


# --- 2. the tuple stays honest ----------------------------------------------
def test_every_declared_name_is_registered_and_needs_the_measurement() -> None:
    """A name here that the context-free pass can compute does not belong here.

    The seam exists only for metrics the main pass cannot serve. Adding a plain
    full-reference metric to the tuple would make this seam a second owner of it.
    """
    assert len(WANTED) == len(set(WANTED))
    for name in WANTED:
        assert MetricsRegistry.is_registered(name), name
        assert MetricsRegistry.needs(name), f"{name} declares no measurement context"


# --- 3. the mask is declared, never inferred --------------------------------
def test_the_seam_uses_the_declared_mask_rather_than_the_measurement_support() -> None:
    """A partial readout window must not be read as unacquired lines.

    M4Raw stores 195 of 256 readout columns, so ~24.5% of every measurement is a
    structural zero. Inferring the support from non-zeros folds that window into
    the null band, and every null-band metric then reads it as invented content.
    """
    pred, target, measured, mask = _batch(fill=0.0)
    # A readout window: columns outside it are structurally zero in the
    # measurement, but they are NOT unacquired phase-encode lines.
    window = torch.zeros_like(mask)
    window[..., 3:13] = 1.0
    measured = ifft2c(fft2c(measured) * window)

    spy = _SpyComputer()
    declared = (mask * window).clamp(0.0, 1.0)
    _host()._measurement_aware_metrics(
        _interleaved(pred), _interleaved(target), _interleaved(measured), spy, declared
    )
    call = spy.calls[0]
    assert torch.equal(call["context"].mask, declared.to(torch.float32))
    assert torch.equal(spy.calls[1]["context"].mask, call["context"].mask)

    spy_inferred = _SpyComputer()
    _host()._measurement_aware_metrics(
        _interleaved(pred), _interleaved(target), _interleaved(measured), spy_inferred, None
    )
    inferred = spy_inferred.calls[0]["context"].mask
    assert not torch.equal(inferred, declared), (
        "the inferred support must differ from the declared one here -- if it "
        "does not, this test has stopped exercising the readout-window shape"
    )


def test_the_seam_reports_an_absent_mask_instead_of_inferring_in_silence() -> None:
    """Absent is a state to report, never a state to infer (non-negotiable 18)."""
    pred, target, measured, _ = _batch(fill=0.0)
    recorder = _Recorder()
    _host(recorder)._measurement_aware_metrics(
        _interleaved(pred), _interleaved(target), _interleaved(measured), _SpyComputer(), None
    )
    assert len(recorder.warnings) == 1
    assert "rung mask" in recorder.warnings[0]

    recorder_ok = _Recorder()
    _, _, _, mask = _batch(fill=0.0)
    _host(recorder_ok)._measurement_aware_metrics(
        _interleaved(pred), _interleaved(target), _interleaved(measured), _SpyComputer(), mask
    )
    assert recorder_ok.warnings == []


def test_the_seam_passes_complex_images_and_the_acquired_kspace() -> None:
    """Plumbing: the null-space projector needs phase, which the arm's transform drops."""
    pred, target, measured, mask = _batch(fill=0.0)
    spy = _SpyComputer()
    out = _host()._measurement_aware_metrics(
        _interleaved(pred), _interleaved(target), _interleaved(measured), spy, mask
    )
    # No second forward ran, so neither gain is asked for at all.
    gains = set(INPUT_NOISE_GAIN_METRICS) | set(GUIDE_GAIN_METRICS)
    assert set(out) == set(WANTED) - _JUDGE - gains - set(SAMPLER_JUDGE_METRICS)
    call, k_call = spy.calls
    image_wanted = tuple(n for n in WANTED if n not in DiffusionTrainingStrategy._K_SPACE_METRICS)
    assert call["only"] == image_wanted
    # The acquired / unacquired bins are scored on the per-coil k-space, not the image.
    # The sampler judge only on the model's own pass (score_sampler), never by default.
    assert k_call["only"] == tuple(
        n
        for n in DiffusionTrainingStrategy._K_SPACE_METRICS
        if n not in gains and n not in SAMPLER_JUDGE_METRICS
    )
    assert k_call["pred"].shape == (1, 1, 16, 16) and torch.is_complex(k_call["pred"])
    ctx = call["context"]
    assert isinstance(ctx, MetricContext)
    assert torch.is_complex(ctx.y_kspace) and ctx.y_kspace.shape == (1, 1, 16, 16)
    assert torch.is_complex(call["pred"]) and call["pred"].shape == (1, 1, 16, 16)


def test_the_seam_hands_ndcr_the_prediction_kspace_before_the_coil_combine() -> None:
    """``pred_kspace`` keeps every coil, so ndcr's residual is not floored (#2316)."""
    torch.manual_seed(0)
    k = torch.randn(2, 4, 8, 8, dtype=torch.complex64)
    # The model layout: [r0, i0, r1, i1, ...] per coil.
    stacked = torch.stack([k.real, k.imag], dim=2).flatten(1, 2)
    host = _host()
    host._select_batch_compatible_smaps = lambda batch: torch.full(
        (2, 4, 8, 8), 0.5, dtype=torch.complex64
    )
    spy = _SpyComputer()
    host._measurement_aware_metrics(stacked, stacked, stacked, spy, torch.ones(2, 1, 8, 8))
    ctx = spy.calls[0]["context"]
    assert ctx.pred_kspace.shape == ctx.y_kspace.shape == (2, 4, 8, 8)
    assert torch.equal(ctx.pred_kspace, k)
    assert spy.calls[0]["pred"].shape == (2, 1, 8, 8)


def test_the_acquired_bin_metrics_are_scored_on_the_per_coil_kspace_not_the_images() -> None:
    """PLANTED: a hard-DC output through the real seam and the real computer.

    Two coils, acquired bins carry the noisy measurement, unacquired are exact. The
    image-domain pass would smear the noise over every k-space bin of the combined
    image; the k-space pass must put all of it on the acquired bins.
    """
    from spectramr.core.metrics.acquired_bin_error import ACQUIRED_NAME, UNACQUIRED_NAME

    torch.manual_seed(1)
    coils, h, w = 2, 16, 16
    target = torch.randn(1, coils, h, w, dtype=torch.complex64)
    mask = torch.zeros(1, 1, h, w)
    mask[..., ::2] = 1.0
    noise = 0.3 * torch.randn(1, coils, h, w, dtype=torch.complex64)
    pred = torch.where(mask > 0, target + noise, target)

    def stack(k: torch.Tensor) -> torch.Tensor:
        return torch.stack([k.real, k.imag], dim=2).flatten(1, 2)

    host = _host()
    host._select_batch_compatible_smaps = lambda batch: torch.full(
        (1, coils, h, w), 0.5, dtype=torch.complex64
    )
    out = host._measurement_aware_metrics(
        stack(pred), stack(target), stack(pred), _computer([ACQUIRED_NAME, UNACQUIRED_NAME]), mask
    )
    sel = (mask > 0).expand_as(target)
    expected = float((noise[sel].abs().pow(2).sum() / target[sel].abs().pow(2).sum()).sqrt())
    assert out[ACQUIRED_NAME] == pytest.approx(expected, rel=1e-4)
    assert out[UNACQUIRED_NAME] == pytest.approx(0.0, abs=1e-5)


# --- 4. the held-out judge reaches the seam -----------------------------------
def test_the_seam_hands_the_heldout_repetitions_to_the_kspace_pass() -> None:
    """``references`` arrive as complex coils in the context of both passes."""
    pred, target, measured, mask = _batch(fill=0.0)
    spy = _SpyComputer(judge=True)
    present = torch.tensor([True])
    refs = {
        "heldout_a": _interleaved(target),
        "heldout_b": _interleaved(2 * target),
        "heldout_b_present": present,
    }
    out = _host()._measurement_aware_metrics(
        _interleaved(pred), _interleaved(target), _interleaved(measured), spy, mask, references=refs
    )
    ctx = spy.calls[1]["context"]
    assert torch.equal(ctx.heldout_a, target) and torch.equal(ctx.heldout_b, 2 * target)
    assert ctx.heldout_b_present is present
    # Every judge name the k-space pass returned carries its pooling sums, as host floats.
    for name in HELDOUT_RING_METRICS:  # a composite has no sums of its own
        assert isinstance(out[f"{name}_num"], float) and isinstance(out[f"{name}_den"], float)


def test_declaring_only_the_selector_emits_its_constituent_sums_and_pools() -> None:
    """PLANTED against ``judge_sum_columns(tuple(k_space))``: the selector alone must still bring
    its three rings' sums, or the pass keeps the mean of per-batch ratios."""
    from spectramr.core.metrics.pooled_ratio import pool_ratio_columns

    (selector,) = COMPOSITES
    pred, target, measured, _ = _batch(fill=0.9, h=32, w=32)
    mask = torch.zeros(1, 1, 32, 32)
    mask[..., 14:18, :] = 1.0
    mask[..., ::4, :] = 1.0
    refs = {
        "heldout_a": _interleaved(target),
        "heldout_b": _interleaved(target),
        "heldout_b_present": torch.tensor([True]),
    }
    out = _host()._measurement_aware_metrics(
        _interleaved(pred),
        _interleaved(target),
        _interleaved(measured),
        _computer([selector]),
        mask,
        references=refs,
    )
    sums = {f"{n}{p}" for n in COMPOSITES[selector] for p in ("_num", "_den")}
    assert sums <= set(out), sorted(set(out))
    assert math.isfinite(out[selector])
    pooled = pool_ratio_columns({f"val_{k}": v for k, v in out.items()})
    assert pooled[f"val_{selector}"] == pytest.approx(out[selector], rel=1e-5)


@pytest.mark.parametrize(
    ("name", "field"),
    [
        ("ring_heldout_slope_high_unmeasured", "heldout_a"),
        ("ring_unsupported_power_high_unmeasured", "heldout_b"),
        ("ring_heldout_slope_high_unmeasured", "heldout_b"),
    ],
)
def test_a_declared_judge_without_its_reference_stops_the_validation(name, field) -> None:
    """PLANTED: the real computer re-raises a ValueError, so a starved judge is never NaN."""
    pred, target, measured, mask = _batch(fill=0.0)
    refs = {"heldout_a": _interleaved(target)} if field != "heldout_a" else {}
    with pytest.raises(ValueError, match=field):
        _host()._measurement_aware_metrics(
            _interleaved(pred),
            _interleaved(target),
            _interleaved(measured),
            _computer([name]),
            mask,
            references=refs,
        )


def test_the_judge_is_routed_through_the_kspace_pass() -> None:
    from spectramr.core.metrics.heldout_ring_judge import HELDOUT_RING_METRICS

    k_space = set(DiffusionTrainingStrategy._K_SPACE_METRICS)
    assert set(HELDOUT_RING_METRICS) <= k_space
    assert not MetricsRegistry.is_registered("whitened_dc_residual")  # returns with Sigma_n
    assert DiffusionTrainingStrategy.routes_context_metric("ring_unsupported_power_high_unmeasured")


def test_the_seam_hands_the_per_coil_acquirable_plane_to_both_passes() -> None:
    """Never-acquired lines are read off the per-coil target; the combined image smears them."""
    from spectramr.core.metrics.acquired_bin_error import acquirable_bins

    pred, target, measured, mask = _batch(fill=0.0)
    target = target.clone()
    target[..., :3] = 0  # never-acquired columns
    spy = _SpyComputer()
    _host()._measurement_aware_metrics(
        _interleaved(pred), _interleaved(target), _interleaved(measured), spy, mask
    )
    expected = acquirable_bins(target)
    assert not expected[..., :3].any()
    for call in spy.calls:
        assert torch.equal(call["context"].acquirable, expected)


@pytest.mark.parametrize("interleaved", [False, True])
def test_baseline_and_model_pass_form_the_target_terms_once(monkeypatch, interleaved) -> None:
    """One target, two passes: one SENSE image, spectrum, bin plane and noise floor of it."""
    from spectramr.core.metrics import acquired_bin_error, batch_memo, ring_power
    from spectramr.infrastructure.physics import fft_ops

    names = ["null_band_energy_deficit", "nse_hall", "unacquired_bin_nrmse", "ring_target_snr_high"]
    batch_memo.clear()
    pred, target, measured, mask = _batch(fill=0.5)
    if interleaved:
        pred, target, measured = (_interleaved(t) for t in (pred, target, measured))
    alone = []
    for p in (measured, pred):
        batch_memo.clear()
        alone.append(
            _host()._measurement_aware_metrics(p, target, measured, _computer(names), mask)
        )
    batch_memo.clear()

    calls: dict[str, int] = {}

    def spy(module, name: str) -> None:
        real = getattr(module, name)

        def counted(*args, **kwargs):
            calls[name] = calls.get(name, 0) + 1
            return real(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    spy(acquired_bin_error, "acquirable_bins")
    spy(ring_power, "noise_floor")
    spy(fft_ops, "fft2c")
    held = [target]
    del target
    shared = [
        _host()._measurement_aware_metrics(p, held[0], measured, _computer(names), mask)
        for p in (measured, pred)
    ]
    assert shared == alone and all(math.isfinite(v) for out in shared for v in out.values())
    # Three spectra: the target's, the baseline's and the prediction's.
    assert calls == {"acquirable_bins": 1, "noise_floor": 1, "fft2c": 3}
    held.clear()
    for slot in ("measurement_target_kspace", "measurement_target_image", "noise_floor"):
        assert not batch_memo._SLOTS[slot], slot
