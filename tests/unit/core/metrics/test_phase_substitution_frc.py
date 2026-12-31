"""phase_subst_frc: what survives when both repetitions lose their phase beyond rho = 1/4."""

from __future__ import annotations

import math
import types

import pytest
import torch

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.phase_substitution_frc import (
    PHASE_SUBST_METRICS,
    RING_NAMES,
    SHIFT_NAME,
    ring_correlations,
    substitute_phase,
)
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.ring_power import ring_partition
from spectramr.core.metrics.types import ValidationMetricsConfig
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.training.strategies.mixins.validation_context_metrics import (
    compute_context_metrics,
)

N, C = 96, 4
_yy, _xx = torch.meshgrid(torch.arange(N) - N // 2, torch.arange(N) - N // 2, indexing="ij")
RAD = torch.sqrt(_yy.float() ** 2 + _xx.float() ** 2) / (N / 2)
MAPS = torch.stack(
    [
        torch.exp(-((_yy - 40 * math.cos(a)) ** 2 + (_xx - 40 * math.sin(a)) ** 2) / 7200.0)
        * torch.exp(0.01j * (_yy * math.cos(a) + _xx * math.sin(a)))
        for a in [i * 2 * math.pi / C for i in range(C)]
    ]
)
MAPS = MAPS / MAPS.abs().square().sum(0, keepdim=True).sqrt()
MASK = torch.zeros(N)
MASK[::3] = 1
MASK[N // 2 - 6 : N // 2 + 6] = 1
MASK = MASK.expand(1, 1, N, N)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _noise(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(*shape, dtype=torch.complex64, generator=_gen(seed))


def _pair(seed: int = 0, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Two repetitions of a disc phantom seen by four coils."""
    g = _gen(seed)
    image = torch.zeros(N, N)
    for _ in range(12):
        cy, cx = torch.randint(20, N - 20, (2,), generator=g).tolist()
        r = int(torch.randint(3, 14, (1,), generator=g))
        image += ((_yy + N // 2 - cy) ** 2 + (_xx + N // 2 - cx) ** 2 < r * r).float()
    k = fft2c(MAPS * (image * (RAD < 0.85)).to(torch.complex64))[None]
    y1, y2 = (k + 0.03 * _noise(1, C, N, N, seed=seed * 10 + i) for i in (1, 2))
    return (y1, y2) if mask is None else (y1 * mask, y2 * mask)


def _forward(fn):
    """``fn`` on complex k-space, in the interleaved loader layout on both sides."""
    return lambda x: as_interleaved(fn(torch.complex(x[:, 0::2], x[:, 1::2])))


def _ridge(y: torch.Tensor, lam: float = 0.01, iterations: int = 20) -> torch.Tensor:
    mask = (y.abs().sum((0, 1), keepdim=True) > 0).float()

    def normal(x):
        return (MAPS.conj() * ifft2c(mask * fft2c(MAPS * x[:, None]))).sum(1) + lam * x

    x = torch.zeros(y.shape[0], N, N, dtype=y.dtype)
    r = (MAPS.conj() * ifft2c(y)).sum(1)
    p, rr = r.clone(), r.abs().square().sum()
    for _ in range(iterations):
        q = normal(p)
        alpha = rr / (p.conj() * q).real.sum().clamp_min(1e-20)
        x, r = x + alpha * p, r - alpha * q
        rn = r.abs().square().sum()
        p, rr = r + rn / rr.clamp_min(1e-20) * p, rn
    return x


def _ridge_kspace(y: torch.Tensor) -> torch.Tensor:
    return fft2c(_ridge(y))[:, None]


def _inventor_kspace(y: torch.Tensor) -> torch.Tensor:
    """Ridge plus detail beyond the cut-off computed from the band below it."""
    x = _ridge(y)
    low = ifft2c(torch.where(RAD < 0.25, fft2c(x), 0))
    edges = torch.sign(low.abs() - low.abs().mean()).to(x.dtype)
    detail = torch.where(RAD >= 0.25, fft2c(edges), 0) * 0.1 * x.abs().max()
    return (fft2c(x) + detail)[:, None]


def _values(fn, y1, y2, names=None, *, target=None, mask=None, domain="kspace", acquirable=None):
    forward = _forward(fn)
    prediction = forward(as_interleaved(y1))
    context = MetricContext(
        reconstructor=forward,
        y_kspace=y1,
        alt_kspace=y2,
        pred_alt=forward(as_interleaved(y2)),
        mask=mask,
        signal_domain=domain,
        acquirable=torch.ones(y1.shape[0], N, N, dtype=torch.bool)
        if acquirable is None
        else acquirable,
    )
    names = names or [n for n in PHASE_SUBST_METRICS if mask is not None or "_unm" not in n]
    return {n: PHASE_SUBST_METRICS[n]()(prediction, target, context=context).item() for n in names}


def _prior(values: dict[str, float]) -> list[float]:
    return [values[f"phase_subst_frc_prior_{r}"] for r in RING_NAMES]


def test_substitution_keeps_magnitude_zeros_low_band_and_shares_the_phase() -> None:
    y = _noise(2, C, N, N, seed=3)
    y[..., ::5] = 0
    psi = 2 * math.pi * torch.rand(N, N, generator=_gen(4))
    out = substitute_phase(y, psi)
    assert torch.allclose(out.abs(), y.abs(), atol=1e-6)
    assert torch.equal(out == 0, y == 0)
    assert torch.equal(out[..., RAD < 0.25], y[..., RAD < 0.25])
    moved = (RAD >= 0.25) & (torch.arange(N) % 5 != 0)
    rotation = out[..., moved] / y[..., moved]
    assert torch.allclose(rotation, torch.polar(torch.ones_like(psi), psi)[moved], atol=1e-5)


def test_rings_are_the_three_beyond_the_cut_and_match_a_direct_correlation() -> None:
    a, b = _noise(2, C, N, N, seed=5), _noise(2, C, N, N, seed=6)
    bins = torch.rand(2, N, N, generator=_gen(7)) > 0.3
    got = ring_correlations(a, b, bins)
    partition = ring_partition(N, N, a.device).view(N, N)
    for j, index in enumerate((2, 3, 4)):
        keep = (bins & (partition == index))[:, None].expand_as(a)
        num = (a[keep].conj() * b[keep]).real.sum()
        den = a[keep].abs().square().sum().sqrt() * b[keep].abs().square().sum().sqrt()
        assert got[j] == pytest.approx((num / den).item(), abs=1e-5)


@pytest.mark.parametrize(
    "fn", [lambda y: y, lambda y: y * torch.exp(-((RAD / 0.6) ** 2))], ids=["identity", "gaussian"]
)
def test_a_linear_shift_invariant_forward_gets_no_prior_agreement(fn) -> None:
    slices = [_values(fn, *_pair(seed)) for seed in range(16)]
    for ring in RING_NAMES:
        prior, true, repeat = (
            torch.tensor([v[f"phase_subst_frc_{kind}_{ring}"] for v in slices])
            for kind in ("prior", "true", "repeat")
        )
        for null in (prior, true - repeat):
            assert null.mean().abs() < 3 * null.std() / math.sqrt(len(slices))
            assert null.std() < 0.06
    assert max(v[SHIFT_NAME] for v in slices) < 1e-6


def test_linear_coil_control_and_planted_inventor() -> None:
    linear, invented = [], []
    for seed in range(3):
        y1, y2 = _pair(seed, MASK)
        linear.append(_prior(_values(_ridge_kspace, y1, y2)))
        invented.append(_prior(_values(_inventor_kspace, y1, y2)))
    linear, invented = torch.tensor(linear).mean(0), torch.tensor(invented).mean(0)
    assert abs(linear[0]) <= 0.15 and (linear[1:].abs() <= 0.05).all(), linear
    assert (invented - linear >= 0.1).all(), (invented, linear)


def test_a_forward_that_ignores_its_input_raises() -> None:
    y1, y2 = _pair()
    fixed = _noise(1, C, N, N, seed=9)
    with pytest.raises(ValueError, match="ignores the tensor it is handed"):
        _values(lambda _: fixed, y1, y2, [SHIFT_NAME])


def test_refusals() -> None:
    y1, y2 = _pair()
    forward = _forward(lambda y: y)
    x = forward(as_interleaved(y1))
    metric = PHASE_SUBST_METRICS[SHIFT_NAME]()
    base = {"reconstructor": forward, "y_kspace": y1, "alt_kspace": y2, "pred_alt": x}
    with pytest.raises(ValueError, match=r"data\.emit_alternate_input"):
        metric(x, context=MetricContext(**{**base, "alt_kspace": None}))
    with pytest.raises(ValueError, match="requires MetricContext fields"):
        metric(x, context=MetricContext(**{**base, "reconstructor": None}))
    with pytest.raises(ValueError, match="differ in shape"):
        metric(x, context=MetricContext(**{**base, "alt_kspace": y2[..., :48]}))
    with pytest.raises(ValueError, match="returned"):
        metric(x, context=MetricContext(**{**base, "reconstructor": lambda t: t[..., :48]}))
    with pytest.raises(ValueError, match="'fourier'"):
        metric(x, context=MetricContext(**base, signal_domain="fourier"))


def test_the_image_domain_reads_the_same_values_as_kspace() -> None:
    y1, y2 = _pair()
    name = "phase_subst_frc_repeat_high"
    kspace = _values(_ridge_kspace, y1, y2, [name])[name]
    image = _values(lambda y: _ridge(y)[:, None], y1, y2, [name], domain="image")[name]
    assert image == pytest.approx(kspace, abs=1e-5)


def test_unmeasured_columns_need_an_unmeasured_bin_and_ignore_the_measured_ones() -> None:
    name = "phase_subst_frc_repeat_high_unmeasured"
    full = _values(_ridge_kspace, *_pair(), [name], mask=torch.ones(1, 1, N, N))
    assert math.isnan(full[name])
    y1, y2 = _pair(mask=MASK)
    plain = _values(_ridge_kspace, y1, y2, [name], mask=MASK)
    planted = _values(lambda y: _ridge_kspace(y) + 5 * MASK, y1, y2, [name], mask=MASK)
    assert planted == pytest.approx(plain)


def test_the_support_of_a_masked_input_comes_from_the_target() -> None:
    """y1 alone cannot tell an unmeasured line from a never-acquired one."""
    y1, y2 = _pair(mask=MASK)
    target = as_interleaved(_ridge_kspace(_pair()[0]))
    name = "phase_subst_frc_repeat_high_unmeasured"
    forward = _forward(_ridge_kspace)
    x = forward(as_interleaved(y1))
    context = {
        "reconstructor": forward,
        "y_kspace": y1,
        "alt_kspace": y2,
        "pred_alt": forward(as_interleaved(y2)),
        "mask": MASK,
    }
    value = PHASE_SUBST_METRICS[name]()(x, target, context=MetricContext(**context))
    assert torch.isfinite(value)
    with pytest.raises(ValueError, match="never-acquired"):
        PHASE_SUBST_METRICS[name]()(
            x, target, context=MetricContext(**context, signal_domain="image")
        )


def test_registration() -> None:
    assert len(PHASE_SUBST_METRICS) == 19
    for name in PHASE_SUBST_METRICS:
        assert not MetricsRegistry.requires_reference(name)
        assert ("mask" in MetricsRegistry.needs(name)) == name.endswith("_unmeasured")


def test_the_draw_follows_the_slice_and_repeats_between_passes() -> None:
    """One draw for every batch would leave its error in the pass mean."""
    seen: list[torch.Tensor] = []

    def record(x):
        seen.append(x)
        return 0.5 * x

    for seed in (0, 1, 0):
        y1, y2 = _pair(seed)
        _values(record, y1, y2, ["phase_subst_low_band_shift"])
    # Per pass: prediction, pred_alt, then the substituted pair.
    turns = [
        torch.angle((seen[4 * i + 2] / _pair(s)[0])[..., RAD >= 0.25])
        for i, s in enumerate((0, 1, 0))
    ]
    torch.testing.assert_close(turns[0], turns[2])
    assert not torch.allclose(turns[0], turns[1], atol=0.1)


def test_adding_a_column_leaves_the_other_rerun_metrics_alone() -> None:
    """Only the names that compare reruns with pred_alt get projected reruns."""
    handed: dict[tuple[str, ...], torch.Tensor] = {}
    probe = torch.ones(1, 2 * C, N, N)

    def compute(prediction, target, *, only, context):
        handed[only] = context.reconstructor(probe)
        return {}

    y1, y2 = _pair()
    x1 = as_interleaved(y1)
    compute_context_metrics(
        types.SimpleNamespace(compute=compute),
        ("lrjs", "phase_subst_low_band_shift"),
        x1,
        x1,
        x1,
        {"input_alt": as_interleaved(y2)},
        types.SimpleNamespace(input_type="kspace", output_type="kspace"),
        lambda x: x,
        projected=lambda t: 0.5 * t,
        signal_domain="kspace",
    )
    assert torch.equal(handed[("lrjs",)], probe)
    assert torch.equal(handed[("phase_subst_low_band_shift",)], 0.5 * probe)


@pytest.mark.parametrize("projected", [None, lambda t: 0.5 * t], ids=["raw", "projected"])
def test_the_validation_seam_runs_two_extra_forwards_for_all_columns(projected) -> None:
    y1, y2 = _pair()
    names = tuple(n for n in PHASE_SUBST_METRICS if not n.endswith("_unmeasured"))
    computer = ValidationMetricsComputer(
        ValidationMetricsConfig.from_dict({"metrics": list(names)}), domain="kspace"
    )
    calls: list[torch.Tensor] = []
    inner = _forward(_ridge_kspace_coils)

    def forward(x):
        calls.append(x)
        return inner(x)

    x1 = as_interleaved(y1)
    out = compute_context_metrics(
        computer,
        names,
        inner(x1),
        x1,
        x1,
        {"input_alt": as_interleaved(y2)},
        types.SimpleNamespace(input_type="kspace", output_type="kspace"),
        forward,
        projected=projected,
        signal_domain="kspace",
    )
    # One forward for pred_alt (the seam's own), two for the substituted pair.
    assert len(calls) == 3
    assert {f"val_{n}" for n in names} == set(out)
    assert math.isfinite(out["val_phase_subst_frc_prior_high"])
    assert out["val_phase_subst_low_band_shift"] < 0.05


def _ridge_kspace_coils(y: torch.Tensor) -> torch.Tensor:
    """Ridge re-expanded to coil k-space, so the output has the target's layout."""
    return fft2c(MAPS * _ridge(y)[:, None])
