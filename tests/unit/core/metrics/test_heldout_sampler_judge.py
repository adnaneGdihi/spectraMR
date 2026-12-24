"""The registered sampler-judge metrics: references, routing, per-batch values, pooled columns."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
import torch

from spectramr.core.metrics import batch_memo
from spectramr.core.metrics import heldout_sampler_judge as judge
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.ring_power import ring_partition

B, C, H, W, N = 3, 2, 32, 32, 4


def _batch(seed: int = 0, residual: float = 0.5**0.5) -> dict[str, torch.Tensor]:
    """x ~ CN(0, 1); mu = E[x | x + e] = (x + e) / 2; members = mu + residual * CN(0, 1) on free.

    mu is calibrated (b = 1) and the default residual has the posterior variance 1/2.
    """
    g = torch.Generator().manual_seed(seed)

    def cn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, dtype=torch.complex64, generator=g)

    x = cn(B, C, H, W)
    mu = 0.5 * (x + cn(B, C, H, W))
    mask = torch.zeros(B, 1, H, W)
    mask[..., ::4] = 1.0
    free = (mask == 0).expand(B, 1, H, W).clone()
    members = mu + residual * cn(N, B, C, H, W) * free
    return {
        "x": x, "mu": mu, "mask": mask, "free": free, "members": members,
        "heldout_a": x + 0.5 * cn(B, C, H, W), "heldout_b": x + 0.5 * cn(B, C, H, W),
    }  # fmt: skip


def _context(t: dict[str, torch.Tensor], **extra: object) -> MetricContext:
    return MetricContext(
        mask=t["mask"],
        pred_kspace=t["mu"],
        heldout_a=t["heldout_a"],
        heldout_b=t["heldout_b"],
        members=t["members"],
        mu=t["mu"],
        residual_free=t["free"],
        residual_gate=t.get("gate", t["free"]),
        **extra,  # type: ignore[arg-type]
    )


def _call(name: str, ctx: MetricContext) -> float:
    return float(MetricsRegistry.get(name)(ctx.mu, context=ctx))


def test_every_name_is_registered_from_a_cold_import() -> None:
    code = (
        "import spectramr.core.metrics\n"
        "from spectramr.core.metrics.registry import MetricsRegistry as R\n"
        "from spectramr.core.metrics.heldout_sampler_judge import SAMPLER_JUDGE_METRICS as S\n"
        "print(len(S), all(n in R._metrics for n in S))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split()[-2:] == ["20", "True"]
    assert all(n.startswith(("ring_", "heldout_")) for n in judge.SAMPLER_JUDGE_METRICS)


def test_a_context_free_pass_is_nan() -> None:
    value = MetricsRegistry.get("ring_spread_ratio_high")(torch.zeros(1, 2, 8, 8))
    assert math.isnan(value)


@pytest.mark.parametrize("missing", ["members", "mu", "residual_free", "heldout_b"])
def test_absent_references_raise(missing: str) -> None:
    ctx = _context(_batch())
    ctx = MetricContext(**{**ctx.__dict__, missing: None})
    with pytest.raises(ValueError, match=missing):
        _call("ring_spread_ratio_mid1", ctx)


def test_the_energy_score_needs_a_noise_factor_and_a_generator() -> None:
    ctx = _context(_batch())
    with pytest.raises(ValueError, match="member_noise_factor"):
        _call("ring_heldout_energy_score_high", ctx)
    noisy = _context(
        _batch(),
        member_noise_factor=0.5 * torch.eye(C, dtype=torch.complex64),
        generator=torch.Generator().manual_seed(3),
    )
    assert math.isfinite(_call("ring_heldout_energy_score_high", noisy))


def test_the_registered_spread_equals_the_direct_formula_on_its_ring() -> None:
    t = _batch()
    ring = (ring_partition(H, W, torch.device("cpu")) == 3).reshape(H, W)  # high
    sel = t["free"][:, 0] & ring
    spread = (t["members"] - t["mu"]).abs().square().sum(dim=2).mean(dim=0)[sel].sum()
    cross = ((t["heldout_a"] - t["mu"]).conj() * (t["heldout_b"] - t["mu"])).real.sum(1)[sel].sum()
    assert _call("ring_spread_ratio_high", _context(t)) == pytest.approx(
        float(spread / cross), rel=1e-4
    )
    assert _call("ring_residual_open_fraction_high", _context(t)) == pytest.approx(1.0)


def test_members_equal_to_mu_read_zero_spread() -> None:
    t = _batch(residual=0.0)
    assert _call("ring_spread_ratio_mid2", _context(t)) == 0.0
    assert _call(judge.COMPOSITE_NAME, _context(t)) == math.inf


def test_the_selector_is_the_mean_log_deviation_and_void_for_an_uncalibrated_mean() -> None:
    t = _batch()
    devs = [_call(f"ring_spread_log_dev_{r}", _context(t)) for r in ("mid1", "mid2", "high")]
    assert all(d < math.log(1.25) for d in devs), devs
    assert _call(judge.COMPOSITE_NAME, _context(t)) == pytest.approx(sum(devs) / 3, rel=1e-5)
    # PLANTED: mu x 1.3 (b = 0.77); members shifted with it, so the spread is unchanged.
    t["members"], t["mu"] = t["members"] + 0.3 * t["mu"], 1.3 * t["mu"]
    assert math.isnan(_call(judge.COMPOSITE_NAME, _context(t)))


def _interleave(k: torch.Tensor) -> torch.Tensor:
    """Complex ``[N, B, C, H, W]`` -> real ``[N, B, 2C, H, W]`` as (re, im) per coil."""
    return torch.view_as_real(k).permute(0, 1, 2, 5, 3, 4).flatten(2, 3)


def test_interleaved_members_score_as_their_complex_form() -> None:
    """PLANTED: noise added before the layout conversion dropped the factor's phase."""
    t = _batch()
    factor = torch.tensor([[1.0, 0.0], [0.5j, 1.0]], dtype=torch.complex64)
    scores = []
    for members in (t["members"], _interleave(t["members"])):
        ctx = _context({**t, "members": members}, member_noise_factor=factor,
                       generator=torch.Generator().manual_seed(4))  # fmt: skip
        scores.append(_call("ring_heldout_energy_score_high", ctx))
    assert math.isfinite(scores[0])
    assert scores[1] == pytest.approx(scores[0], rel=1e-5)


def test_a_closed_ring_has_open_fraction_zero_and_nan_spread() -> None:
    t = _batch()
    ring = (ring_partition(H, W, torch.device("cpu")) == 1).reshape(1, 1, H, W)  # mid1
    t["free"] = t["free"] & ~ring
    t["members"] = torch.where(ring, t["mu"], t["members"])
    assert _call("ring_residual_open_fraction_mid1", _context(t)) == 0.0
    assert math.isnan(_call("ring_spread_ratio_mid1", _context(t)))


def test_a_ring_closed_on_every_slice_leaves_the_selector_to_the_open_rings() -> None:
    """PLANTED: dd = cross = 0 in a data-closed ring made the whole selector NaN."""
    t = _batch()
    partition = ring_partition(H, W, torch.device("cpu"))
    mid1 = (partition == 1).reshape(1, 1, H, W)
    t["free"] = t["gate"] = t["free"] & ~mid1
    t["members"] = torch.where(mid1, t["mu"], t["members"])
    open_devs = [
        abs(math.log(_call(f"ring_spread_ratio_{r}", _context(t)))) for r in ("mid2", "high")
    ]
    value = _call(judge.COMPOSITE_NAME, _context(t))
    assert value == pytest.approx(sum(open_devs) / 2, rel=1e-5)
    assert _call(judge.RINGS_CLOSED_NAME, _context(t)) == 1.0
    assert _call(judge.RINGS_CLOSED_NAME, _context(_batch())) == 0.0
    every = (partition >= 1).reshape(1, 1, H, W)
    t["free"] = t["gate"] = t["free"] & ~every
    t["members"] = torch.where(every, t["mu"], t["members"])
    assert math.isnan(_call(judge.COMPOSITE_NAME, _context(t)))
    assert _call(judge.RINGS_CLOSED_NAME, _context(t)) == 3.0


def test_a_ring_the_data_opened_but_calibration_emptied_voids_the_selector() -> None:
    """PLANTED: kappa 0 on every mid1 cell must not drop mid1 from the model's own selector."""
    t = _batch()
    mid1 = (ring_partition(H, W, torch.device("cpu")) == 1).reshape(1, 1, H, W)
    t["gate"] = t["free"].clone()
    t["free"] = t["free"] & ~mid1
    t["members"] = torch.where(mid1, t["mu"], t["members"])
    assert math.isnan(_call(judge.COMPOSITE_NAME, _context(t)))
    assert _call(judge.RINGS_CLOSED_NAME, _context(t)) == 0.0


def _noisy(t: dict[str, torch.Tensor], generator: torch.Generator) -> MetricContext:
    factor = 0.5 * torch.eye(C, dtype=torch.complex64)
    return _context(t, member_noise_factor=factor, generator=generator)


@pytest.mark.parametrize("grad", [False, True])
def test_every_ring_reads_one_noise_draw_and_a_new_generator_draws_again(grad) -> None:
    t = _batch()
    t["members"].requires_grad_(grad)
    generator = torch.Generator().manual_seed(3)
    ctx = _noisy(t, generator)
    name = "ring_heldout_energy_score_high"
    first = _call(name, ctx)
    state = generator.get_state()
    assert _call(name, ctx) == first
    _call("ring_heldout_energy_score_mid1", ctx)
    assert torch.equal(generator.get_state(), state)
    assert _call(name, _noisy(t, torch.Generator().manual_seed(4))) != first


def test_the_sampler_sums_die_with_the_members() -> None:
    held = [_context(_batch())]
    _call("ring_spread_ratio_high", held[0])
    assert batch_memo._SLOTS["sampler_statistics"]
    held.clear()
    assert not batch_memo._SLOTS["sampler_statistics"]


def test_an_inference_tensor_raises_instead_of_redrawing_per_ring() -> None:
    with torch.inference_mode():
        t = _batch()
    with pytest.raises(RuntimeError, match="inference tensors do not track"):
        _call("ring_spread_ratio_high", _context(t))


def test_sum_columns_carry_every_part() -> None:
    cols = judge.sampler_sum_columns(
        [judge.COMPOSITE_NAME, "ring_coherence_gap_high"], _context(_batch())
    )
    assert {f"ring_coherence_gap_high_{p}" for p in ("ka", "kk", "ab", "ma", "mm")} <= set(cols)
    parts = {f"{p}_{r}" for r in ("mid1", "mid2", "high") for p in ("dd", "cx", "ma", "mm", "gn")}
    assert {f"{judge.COMPOSITE_NAME}_{p}" for p in parts} <= set(cols)


def test_the_noise_factor_guard_accepts_the_true_factor_and_refuses_a_wrong_one() -> None:
    from spectramr.core.metrics.heldout_sampler_sums import check_noise_factor

    g = torch.Generator().manual_seed(9)
    factor = torch.tensor([[1.0, 0.0], [0.6j, 0.8]], dtype=torch.complex64)
    x = torch.randn(8, C, H, W, dtype=torch.complex64, generator=g)
    a, b = (x + torch.einsum("cd,bdhw->bchw", factor,
                             torch.randn(8, C, H, W, dtype=torch.complex64, generator=g))
            for _ in range(2))  # fmt: skip
    mask = torch.zeros(8, 1, H, W)
    mask[..., ::4] = 1.0
    ratio = check_noise_factor(a, b, mask, factor)
    assert torch.allclose(ratio, torch.ones(C, dtype=ratio.dtype), atol=0.1)
    with pytest.raises(ValueError, match="does not match"):
        check_noise_factor(a, b, mask, 1.5 * factor)  # PLANTED: a scale left out
