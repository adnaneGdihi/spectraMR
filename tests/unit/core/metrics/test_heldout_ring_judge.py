"""The held-out ring judge on an exact Gaussian posterior (REPORT s8.2, toy_B/metrics_dc.py).

The fixture is the toy's construction on the 24x24 grid ``ring_power`` rings: an object with
compact image support, so the posterior mean fills unmeasured bins, three noisy repetitions
(input y0, held-out y1 and y2), and the exact posterior mean and covariance. Each planted
output must move the judge the way its definition says, and the honest one must not.
"""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.core.metrics import heldout_ring_judge as judge
from spectramr.core.metrics.acquired_bin_error import acquirable_bins
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.core.metrics.registry import MetricsRegistry

H = W = 24
N = 400
MEASURED, UNMEASURED = 0, 1
MID2, HIGH = 1, 2


def _centred_dft(m: int) -> torch.Tensor:
    eye = torch.eye(m, dtype=torch.complex128)
    return torch.fft.fftshift(
        torch.fft.fft(torch.fft.ifftshift(eye, dim=0), dim=0, norm="ortho"), dim=0
    )


def _cn(*shape: int) -> torch.Tensor:
    return torch.complex(
        torch.randn(*shape, dtype=torch.float64), torch.randn(*shape, dtype=torch.float64)
    ) / math.sqrt(2)


def _plane(reference: torch.Tensor) -> torch.Tensor:
    """The pass's acquirable plane, read off ``reference`` as the strategy reads the target."""
    return acquirable_bins(_as_complex_image(reference))


def _judge(z, a, b, mask, present=None) -> torch.Tensor:
    return judge.judge_statistics(z, a, b, mask, present, acquirable=_plane(a))


@pytest.fixture(scope="module")
def toy() -> dict[str, torch.Tensor]:
    """Exact Gaussian posterior; high ring at ~0.1 SNR per unmeasured bin, sigma^2 = 1."""
    torch.manual_seed(0)
    n = H * W
    ky = torch.arange(H) - H // 2
    kx = torch.arange(W) - W // 2
    radius = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2).double().flatten()
    amp = 25.0 * (1 + radius) ** -1.9
    dft = torch.kron(_centred_dft(H), _centred_dft(W))
    support = torch.zeros(H, W)
    support[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4] = 1
    prior = dft @ torch.diag(support.flatten().to(torch.complex128)) @ dft.conj().T
    prior_root = prior @ torch.diag(amp.to(torch.complex128))
    cov = prior_root @ prior_root.conj().T
    rows = torch.zeros(H, dtype=torch.bool)
    rows[H // 2 - 2 : H // 2 + 3] = True
    rows[::4] = True
    meas = rows[:, None].expand(H, W).flatten()
    pick = torch.eye(n, dtype=torch.complex128)[meas]
    gain = (
        cov
        @ pick.conj().T
        @ torch.linalg.inv(pick @ cov @ pick.conj().T + torch.eye(int(meas.sum())))
    )
    post = cov - gain @ pick @ cov
    vals, vecs = torch.linalg.eigh((post + post.conj().T) / 2)
    post_root = vecs @ torch.diag(vals.clamp_min(0).sqrt().to(torch.complex128))
    x = _cn(N, n) @ prior_root.T
    y0, y1, y2 = (x + _cn(N, n) for _ in range(3))
    mean = (y0 @ pick.T) @ gain.T
    unm = (~meas).to(torch.complex128)
    # Texture matched to a 3-repetition NEX target's spectrum on the unmeasured bins.
    gap = (cov.diagonal().real + 1 / 3 - (mean.abs() ** 2).mean(0)).clamp_min(0)

    def img(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(N, 1, H, W).to(torch.complex64)

    return {
        "mean": img(mean),
        "mean_x1.3": img(mean * (1 + 0.3 * unm)),
        "sample": img(mean + _cn(N, n) @ post_root.T),
        "texture": img(mean + _cn(N, n) * gap.sqrt() * unm),
        "hard_dc": img(torch.where(meas, y0, mean)),
        "y_a": img(y2),
        "y_b": img(y1),
        "mask": rows.float()[None, None, :, None].expand(1, 1, H, W).contiguous(),
    }


def _stats(toy: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    return _judge(toy[name], toy["y_a"], toy["y_b"], toy["mask"])


def _value(toy: dict[str, torch.Tensor], name: str, kind: str, split: int, ring: int) -> float:
    return float(judge.judge_value(_stats(toy, name), kind, split, ring))


@pytest.mark.parametrize("split", [MEASURED, UNMEASURED])
@pytest.mark.parametrize("ring", [MID2, HIGH])
def test_the_posterior_mean_is_fully_supported(toy, split: int, ring: int) -> None:
    assert _value(toy, "mean", "slope", split, ring) == pytest.approx(1.0, abs=0.05)
    assert _value(toy, "mean", "unsupported", split, ring) == pytest.approx(0.0, abs=0.05)


@pytest.mark.parametrize("ring", [MID2, HIGH])
def test_over_commitment_by_1_3_reads_a_slope_of_0_77(toy, ring: int) -> None:
    """Planted: the unmeasured fill scaled by 1.3 -- exactly 1/1.3 of the mean's slope."""
    scaled = _value(toy, "mean_x1.3", "slope", UNMEASURED, ring)
    assert scaled / _value(toy, "mean", "slope", UNMEASURED, ring) == pytest.approx(
        1 / 1.3, rel=1e-4
    )
    assert scaled == pytest.approx(0.77, abs=0.04)


def test_spectrum_matched_texture_is_unsupported_in_the_low_snr_ring(toy) -> None:
    """Planted: texture that a NEX-target power ratio scores as perfect."""
    assert _value(toy, "texture", "unsupported", UNMEASURED, HIGH) > 2.0
    assert _value(toy, "texture", "power", UNMEASURED, HIGH) > 2.0
    assert _value(toy, "texture", "slope", UNMEASURED, HIGH) < 0.3


def test_an_exact_posterior_sample_has_the_true_signal_power(toy) -> None:
    """I1: an exact sample carries the true ring power and pays V/P, below 1, in U."""
    for ring in (MID2, HIGH):
        assert _value(toy, "sample", "power", UNMEASURED, ring) == pytest.approx(1.0, abs=0.12)
        assert 0.0 < _value(toy, "sample", "unsupported", UNMEASURED, ring) < 1.0


def test_hard_dc_keeps_the_measured_noise_and_reads_a_low_measured_slope(toy) -> None:
    """Planted: the input's measured bins pasted back; the unmeasured split is untouched."""
    assert _value(toy, "hard_dc", "slope", MEASURED, HIGH) < 0.2
    assert _value(toy, "hard_dc", "slope", MEASURED, MID2) < 0.6
    assert _value(toy, "hard_dc", "slope", UNMEASURED, HIGH) == pytest.approx(
        _value(toy, "mean", "slope", UNMEASURED, HIGH), rel=1e-6
    )


def test_a_ring_with_no_bin_in_the_split_is_nan(toy) -> None:
    """The fixture's mid1 ring lies inside the measured centre: no unmeasured bin."""
    for kind in judge.KINDS:
        assert math.isnan(_value(toy, "mean", kind, UNMEASURED, 0))


def test_degenerate_outputs() -> None:
    """All-zero output: slope undefined, nothing unsupported, no power; zero reference: NaN."""
    torch.manual_seed(1)
    ref = torch.randn(2, 1, H, W, dtype=torch.complex64)
    mask = torch.ones(1, 1, H, W)
    zero = torch.zeros_like(ref)
    sums = _judge(zero, ref, ref, mask)
    assert math.isnan(float(judge.judge_value(sums, "slope", MEASURED, HIGH)))
    assert float(judge.judge_value(sums, "unsupported", MEASURED, HIGH)) == 0.0
    assert float(judge.judge_value(sums, "power", MEASURED, HIGH)) == 0.0
    silent = _judge(ref, ref, torch.zeros_like(ref), mask)
    assert math.isnan(float(judge.judge_value(silent, "power", MEASURED, HIGH)))


def test_without_heldout_b_no_sample_is_eligible() -> None:
    """Eligibility is the second held-out repetition, for every kind (the slope included)."""
    ref = torch.randn(2, 1, H, W, dtype=torch.complex64)
    sums = _judge(ref, ref, None, torch.ones(1, 1, H, W))
    for kind in judge.KINDS:
        assert math.isnan(float(judge.judge_value(sums, kind, MEASURED, HIGH))), kind


def test_padded_columns_are_not_scored() -> None:
    """Zero readout columns off the acquirable plane are excluded, not a deficit."""
    from spectramr.core.metrics import ring_power

    torch.manual_seed(2)
    full = torch.randn(2, 1, H, W, dtype=torch.complex64)
    padded = full.clone()
    padded[..., :5] = 0
    mask = torch.ones(1, 1, H, W)
    counts = _judge(full, padded, padded, mask)[MEASURED, 3]
    rho = ring_power._radius(H, W, torch.device("cpu")).view(H, W)
    ring = torch.bucketize(rho, torch.tensor(ring_power.EDGES), right=True) - 1
    kept = torch.arange(W)[None, :] >= 5
    expected = torch.stack([2.0 * ((ring == j) & kept).sum() for j in range(3)])
    torch.testing.assert_close(counts, expected)
    assert counts[HIGH] < _judge(full, full, full, mask)[MEASURED, 3, HIGH]


def test_the_judge_counts_the_pass_plane_not_one_of_its_own() -> None:
    """One owner: a heldout_a zero line the pass plane counts is scored, as the plane says."""
    torch.manual_seed(2)
    full = torch.randn(2, 1, H, W, dtype=torch.complex64)
    padded = full.clone()
    padded[..., :5] = 0
    mask = torch.ones(1, 1, H, W)
    plane = _plane(full)
    from_pass = judge.judge_statistics(full, padded, padded, mask, acquirable=plane)
    from_full = judge.judge_statistics(full, full, full, mask, acquirable=plane)
    torch.testing.assert_close(from_pass[MEASURED, 3], from_full[MEASURED, 3])
    # PLANTED: re-deriving the bins from heldout_a drops its zero lines from the count.
    assert not torch.equal(from_pass, _judge(full, padded, padded, mask))


def test_the_seam_raises_without_the_pass_plane(toy) -> None:
    ctx = MetricContext(
        pred_kspace=toy["mean"], mask=toy["mask"], heldout_a=toy["y_a"], heldout_b=toy["y_b"]
    )
    with pytest.raises(ValueError, match="acquirable"):
        _metric("ring_heldout_slope_high_unmeasured")(toy["mean"], None, context=ctx)


def test_interleaved_coils_score_like_complex_coils() -> None:
    torch.manual_seed(3)
    z, a, b = (torch.randn(2, 2, H, W, dtype=torch.complex64) for _ in range(3))
    mask = torch.ones(1, 1, H, W)

    def inter(t: torch.Tensor) -> torch.Tensor:
        return torch.stack([t.real, t.imag], dim=2).flatten(1, 2)

    torch.testing.assert_close(
        _judge(inter(z), inter(a), inter(b), mask),
        _judge(z, a, b, mask),
    )


def _metric(name: str):
    return MetricsRegistry.get(name)


def test_a_context_free_pass_returns_nan_and_the_kspace_seam_raises_without_references(toy) -> None:
    metric = _metric("ring_unsupported_power_high_unmeasured")
    assert math.isnan(metric(toy["mean"], None, context=MetricContext()))
    held_a = MetricContext(
        pred_kspace=toy["mean"], mask=toy["mask"], heldout_a=toy["y_a"], acquirable=_plane(toy["y_a"])
    )
    for name in ("ring_unsupported_power_high_unmeasured", "ring_heldout_slope_high_unmeasured"):
        with pytest.raises(ValueError, match="heldout_b"):
            _metric(name)(toy["mean"], None, context=held_a)
    both = MetricContext(
        pred_kspace=toy["mean"],
        mask=toy["mask"],
        heldout_a=toy["y_a"],
        heldout_b=toy["y_b"],
        acquirable=_plane(toy["y_a"]),
    )
    slope = _metric("ring_heldout_slope_high_unmeasured")(toy["mean"], None, context=both)
    assert float(slope) == pytest.approx(1.0, abs=0.05)


def test_a_reference_of_another_shape_raises(toy) -> None:
    ctx = MetricContext(
        pred_kspace=toy["mean"],
        mask=toy["mask"],
        heldout_a=toy["y_a"][:1],
        heldout_b=toy["y_b"],
        acquirable=_plane(toy["y_a"]),
    )
    with pytest.raises(ValueError, match="does not match"):
        _metric("ring_heldout_slope_high_measured")(toy["mean"], None, context=ctx)


def test_the_shared_pass_is_recomputed_after_an_in_place_edit() -> None:
    z = torch.randn(2, 1, H, W, dtype=torch.complex64)
    a = z.clone()
    ctx = MetricContext(
        pred_kspace=z, mask=torch.ones(1, 1, H, W), heldout_a=a, heldout_b=z, acquirable=_plane(a)
    )
    metric = _metric("ring_heldout_slope_high_measured")
    assert float(metric(z, None, context=ctx)) == pytest.approx(1.0)
    a.mul_(0.5)
    assert float(metric(z, None, context=ctx)) == pytest.approx(0.5)


def test_an_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="unknown judge kind"):
        judge.judge_value(torch.zeros(2, 4, 3), "fabrication", 0, 0)


def test_every_name_declares_what_it_reads_and_its_direction() -> None:
    assert len(judge.HELDOUT_RING_METRICS) == 30
    for name in judge.HELDOUT_RING_METRICS:
        needs = set(MetricsRegistry.needs(name))
        assert needs == {"pred_kspace", "mask", "heldout_a", "heldout_b"}
        lower = name.startswith("ring_unsupported_power") or "_dev_" in name
        assert _metric(name).higher_is_better is (not lower)


def test_the_names_resolve_from_a_cold_import_of_the_package() -> None:
    import subprocess
    import sys

    code = (
        "import spectramr.core.metrics;"
        "from spectramr.core.metrics.registry import MetricsRegistry as R;"
        f"names = {sorted(judge.HELDOUT_RING_METRICS)!r};"
        "print(all(R.is_registered(n) for n in names))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"


# --- per-sample presence and pooling ------------------------------------------
def _mixed(toy, name: str) -> tuple[torch.Tensor, ...]:
    """Samples 0-39 are T1-like (a and b), 40-79 FLAIR-like (a only, b zero-filled)."""
    z, a = toy[name][:80], toy["y_a"][:80]
    b = toy["y_b"][:80].clone()
    b[40:] = 0
    return z, a, b, torch.arange(80) < 40


@pytest.mark.parametrize("kind", ["unsupported", "power", "power_dev"])
def test_a_mixed_batch_pools_the_two_repetition_judges_over_the_t1_sample_alone(toy, kind) -> None:
    """PLANTED: the FLAIR-like sample's zero heldout_b must not enter numerator or denominator."""
    z, a, b, present = _mixed(toy, "texture")
    mixed = _judge(z, a, b, toy["mask"], present=present)
    alone = _judge(z[:40], a[:40], b[:40], toy["mask"])
    for split in (MEASURED, UNMEASURED):
        torch.testing.assert_close(
            judge.judge_value(mixed, kind, split, HIGH), judge.judge_value(alone, kind, split, HIGH)
        )
    # Anti-vacuity: ignoring the flag changes the value.
    unflagged = _judge(z, a, b, toy["mask"])
    assert not torch.allclose(
        judge.judge_value(unflagged, kind, UNMEASURED, HIGH),
        judge.judge_value(alone, kind, UNMEASURED, HIGH),
    )


def test_a_mixed_batch_pools_the_slope_over_the_t1_samples_alone(toy) -> None:
    """PLANTED: a FLAIR-like sample's heldout_a is the rep_pair target; it must not enter."""
    z, a, b, present = _mixed(toy, "texture")
    mixed = _judge(z, a, b, toy["mask"], present=present)
    alone = _judge(z[:40], a[:40], b[:40], toy["mask"])
    unflagged = _judge(z, a, b, toy["mask"])
    for kind in ("slope", "slope_dev"):
        torch.testing.assert_close(
            judge.judge_value(mixed, kind, UNMEASURED, HIGH),
            judge.judge_value(alone, kind, UNMEASURED, HIGH),
        )
    assert not torch.allclose(mixed, unflagged)  # anti-vacuity: the flag mattered


def test_a_flair_only_batch_contributes_nothing_to_any_sum(toy) -> None:
    """PLANTED: every sum, the slope's included, is zero; every kind reads NaN."""
    z, a, b, _ = _mixed(toy, "mean")
    absent = torch.zeros(80, dtype=torch.bool)
    sums = _judge(z, a, torch.zeros_like(b), toy["mask"], present=absent)
    assert not sums.any()
    for kind in judge.KINDS:
        assert math.isnan(float(judge.judge_value(sums, kind, UNMEASURED, HIGH))), kind


def test_the_deviation_forms_are_distance_from_one(toy) -> None:
    sums = _stats(toy, "mean_x1.3")
    slope = float(judge.judge_value(sums, "slope", UNMEASURED, HIGH))
    power = float(judge.judge_value(sums, "power", UNMEASURED, HIGH))
    assert float(judge.judge_value(sums, "slope_dev", UNMEASURED, HIGH)) == pytest.approx(
        abs(slope - 1)
    )
    assert float(judge.judge_value(sums, "power_dev", UNMEASURED, HIGH)) == pytest.approx(
        abs(power - 1)
    )


def test_the_sum_columns_are_the_ratio_parts_per_slice(toy) -> None:
    z, a, b, present = _mixed(toy, "texture")
    ctx = MetricContext(
        pred_kspace=z,
        mask=toy["mask"],
        heldout_a=a,
        heldout_b=b,
        heldout_b_present=present,
        acquirable=_plane(a),
    )
    name = "ring_unsupported_power_high_unmeasured"
    cols = judge.judge_sum_columns([name, "psnr"], z, ctx)
    assert set(cols) == {f"{name}_num", f"{name}_den", judge.SLICES_KEY}
    assert float(cols[judge.SLICES_KEY]) == z.shape[0]
    value = _metric(name)(z, None, context=ctx)
    torch.testing.assert_close(cols[f"{name}_num"] / cols[f"{name}_den"], value)
