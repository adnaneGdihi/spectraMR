"""``heldout_slope_dev_unmeasured``: the checkpoint selector built from the held-out judge.

The fixture is a slice set with a known signal ``x`` and two independent noisy repetitions
``y_a = x + n_a``, ``y_b = x + n_b``. ``x`` meets the posterior-mean identity
``E<z, y_a> = P(z)`` on every ring, so ``c * x`` has slope ``1/c``: 1.43 at ``c = 0.7``
(shrunk) and 0.77 at ``c = 1.3`` (over-committed).
"""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
import torch

from spectramr.config.schemas.early_stopping import EarlyStoppingConfigSchema
from spectramr.core.metrics import heldout_ring_judge as judge
from spectramr.core.metrics import pooled_ratio
from spectramr.core.metrics.acquired_bin_error import acquirable_bins
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.heldout_selector import (
    COMPOSITES,
    SELECTOR_NAME,
    HeldoutSlopeDeviationSelector,
    with_constituents,
)
from spectramr.core.metrics.metric_directions import metric_higher_is_better
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.infrastructure.services.early_stopping import EarlyStoppingService

H = W = 32
N = 200
RINGS = COMPOSITES[SELECTOR_NAME]


def _cn(*shape: int, generator: torch.Generator) -> torch.Tensor:
    re = torch.randn(*shape, generator=generator)
    im = torch.randn(*shape, generator=generator)
    return torch.complex(re, im) / math.sqrt(2)


@pytest.fixture(scope="module")
def toy() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    ky = torch.arange(H) - H // 2
    kx = torch.arange(W) - W // 2
    radius = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2).float()
    x = _cn(N, 1, H, W, generator=g) * 20.0 * (1 + radius) ** -1.0
    rows = torch.zeros(H)
    rows[H // 2 - 2 : H // 2 + 3] = 1
    rows[::4] = 1
    return {
        "x": x,
        "y_a": x + _cn(N, 1, H, W, generator=g),
        "y_b": x + _cn(N, 1, H, W, generator=g),
        "mask": rows[None, None, :, None].expand(1, 1, H, W).contiguous(),
    }


def _plane(reference: torch.Tensor) -> torch.Tensor:
    """The pass's acquirable plane, read off ``reference`` as the strategy reads the target."""
    return acquirable_bins(reference)


def _ctx(toy, z, present=None) -> MetricContext:
    return MetricContext(
        pred_kspace=z,
        mask=toy["mask"],
        heldout_a=toy["y_a"],
        heldout_b=toy["y_b"],
        heldout_b_present=present,
        acquirable=_plane(toy["y_a"]),
    )


def _score(toy, z, present=None) -> float:
    return float(HeldoutSlopeDeviationSelector()(z, None, context=_ctx(toy, z, present)))


# --- planted outputs -----------------------------------------------------------------
def test_the_posterior_mean_identity_scores_near_zero(toy) -> None:
    assert _score(toy, toy["x"]) < 0.03


@pytest.mark.parametrize(("scale", "dev"), [(0.7, 1 / 0.7 - 1), (1.3, 1 - 1 / 1.3)])
def test_a_shrunk_and_an_over_committed_output_both_score_worse(toy, scale, dev) -> None:
    """PLANTED: x0.7 (blur) and x1.3 (fabricated energy) lose to the mean, by |1/c - 1|."""
    scaled = _score(toy, toy["x"] * scale)
    assert scaled == pytest.approx(dev, abs=0.03)
    assert scaled > _score(toy, toy["x"]) + 0.15


def test_unsupported_power_would_have_selected_the_shrunk_output(toy) -> None:
    """Why the selector is the slope: U reads the x0.7 output as better than the mean."""

    def u(z) -> float:
        sums = judge.judge_statistics(
            z, toy["y_a"], toy["y_b"], toy["mask"], acquirable=_plane(toy["y_a"])
        )
        return sum(float(judge.judge_value(sums, "unsupported", 1, r)) for r in range(3))

    assert u(toy["x"] * 0.7) < u(toy["x"]) - 0.05


def test_a_ring_with_no_prediction_power_makes_the_selector_nan(toy) -> None:
    """PLANTED: emptying the high ring must not drop it from the mean and flatter the arm."""
    radius = torch.sqrt(
        (torch.arange(H) - H // 2)[:, None] ** 2 + (torch.arange(W) - W // 2)[None, :] ** 2
    ) / (min(H, W) / 2)
    z = toy["x"] * (radius < 0.5).to(torch.complex64)
    assert math.isnan(_score(toy, z))


def test_a_flair_only_pass_reads_nan(toy) -> None:
    assert math.isnan(_score(toy, toy["x"], present=torch.zeros(N, dtype=torch.bool)))


def test_a_context_free_pass_reads_nan(toy) -> None:
    assert math.isnan(float(HeldoutSlopeDeviationSelector()(toy["x"], None)))


# --- pooling ------------------------------------------------------------------------
def test_declaring_only_the_selector_emits_its_constituent_sums(toy) -> None:
    names = with_constituents((SELECTOR_NAME, "psnr"))
    assert names[:2] == (SELECTOR_NAME, "psnr") and set(RINGS) <= set(names)
    cols = judge.judge_sum_columns(names, toy["x"], _ctx(toy, toy["x"]))
    assert set(cols) == {judge.SLICES_KEY} | {f"{n}{p}" for n in RINGS for p in ("_num", "_den")}


def _pass_columns(toy, z, batches: int, suffix: str) -> dict[str, float]:
    """The train accumulator: sample-weighted means of each batch's per-slice sum columns."""
    acc: dict[str, float] = {}
    for part in torch.chunk(torch.arange(N), batches):
        ctx = MetricContext(
            pred_kspace=z[part],
            mask=toy["mask"],
            heldout_a=toy["y_a"][part],
            heldout_b=toy["y_b"][part],
            acquirable=_plane(toy["y_a"][part]),
        )
        cols = judge.judge_sum_columns(with_constituents((SELECTOR_NAME,)), z[part], ctx)
        for k, v in cols.items():
            key = f"val_{k}{suffix}"
            acc[key] = acc.get(key, 0.0) + float(v) * len(part) / N
    acc[f"val_{SELECTOR_NAME}{suffix}"] = -1.0  # a per-batch mean the pass must replace
    return acc


def test_the_pass_value_is_the_selector_on_the_pooled_set(toy) -> None:
    z = toy["x"] * 1.3
    cols = pooled_ratio.pool_ratio_columns(_pass_columns(toy, z, batches=7, suffix="_8x"))
    assert cols[f"val_{SELECTOR_NAME}_8x"] == pytest.approx(_score(toy, z), rel=1e-4)


def test_the_cascade_mean_is_the_mean_of_the_pooled_rungs(toy) -> None:
    cols = _pass_columns(toy, toy["x"] * 0.7, 3, "_4x") | _pass_columns(toy, toy["x"], 3, "_8x")
    cols[f"val_{SELECTOR_NAME}_mean"] = -1.0
    pooled_ratio.pool_ratio_columns(cols)
    rungs = (cols[f"val_{SELECTOR_NAME}_4x"], cols[f"val_{SELECTOR_NAME}_8x"])
    assert cols[f"val_{SELECTOR_NAME}_mean"] == pytest.approx(sum(rungs) / 2)


def test_a_pass_with_one_closed_ring_reads_nan() -> None:
    cols = {f"val_{SELECTOR_NAME}": 0.1}
    for name, den in zip(RINGS, (2.0, 2.0, 0.0), strict=True):
        cols |= {f"val_{name}_num": 2.0, f"val_{name}_den": den}
    assert math.isnan(pooled_ratio.pool_ratio_columns(cols)[f"val_{SELECTOR_NAME}"])


def test_pooled_column_refuses_a_column_without_sums() -> None:
    with pytest.raises(KeyError):
        pooled_ratio.pooled_column(SELECTOR_NAME, {"psnr": 1.0})


# --- selection --------------------------------------------------------------------------
MONITOR = f"val_{SELECTOR_NAME}_mean"


def test_the_monitor_resolves_lower_is_better_and_is_registered() -> None:
    assert metric_higher_is_better(MONITOR) is False
    assert MetricsRegistry.is_registered(SELECTOR_NAME)


def test_early_stopping_selects_the_lowest_and_never_a_nan_pass() -> None:
    cfg = EarlyStoppingConfigSchema(
        enabled=True, metric=MONITOR, mode="min", patience=21, min_delta=0.0
    )
    service = EarlyStoppingService(cfg)
    for iteration, value in ((7500, 0.30), (15000, float("nan")), (22500, 0.12), (30000, 0.2)):
        service.update(value, iteration)
    assert (service.best_iteration, service.best_value) == (22500, pytest.approx(0.12))
    nan_only = EarlyStoppingService(cfg)
    nan_only.update(float("nan"), 7500)
    assert nan_only.best_iteration != 7500


def test_the_seam_routes_the_selector_to_the_kspace_pass() -> None:
    from spectramr.infrastructure.training.strategies.diffusion import (
        DiffusionTrainingStrategy as D,
    )

    assert SELECTOR_NAME in D._K_SPACE_METRICS
    assert D.routes_context_metric(SELECTOR_NAME)


def test_the_selector_resolves_from_a_cold_import_of_the_package() -> None:
    code = (
        "import spectramr.core.metrics;"
        "from spectramr.core.metrics.registry import MetricsRegistry as R;"
        f"print(R.is_registered({SELECTOR_NAME!r}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"


@pytest.mark.parametrize("seed", [0, 42])
def test_the_cohort_masks_leave_every_ring_open_at_the_validation_rungs(seed) -> None:
    """A closed ring would make every pass NaN; the cohort's density_nested masks keep all three."""
    from spectramr.core.cascade_levels import CASCADING_LEVELS
    from spectramr.core.metrics.ring_power import _edges, _radius
    from spectramr.infrastructure.physics.sampling import DensityNestedKSpaceAccelerator

    size, lines, cpu = 256, 195, torch.device("cpu")
    accelerator = DensityNestedKSpaceAccelerator(
        num_timesteps=35, max_acceleration=32.0, center_fraction=0.08,
        min_center_fraction=0.02, seed=seed, line_axis="x",
    )  # fmt: skip
    ring = torch.bucketize(_radius(size, size, cpu), _edges(cpu), right=True) - 1
    acquirable = torch.zeros(size, size, dtype=torch.bool)
    acquirable[:, (size - lines) // 2 : (size - lines) // 2 + lines] = True
    for rung in CASCADING_LEVELS:
        t = accelerator.timestep_for_acceleration(float(rung))
        measured = accelerator.get_acceleration_mask((1, size, size), t)[0]
        assert measured.any(0).sum() == measured.all(0).sum(), "density_nested draws whole lines"
        unmeasured = (acquirable & ~measured).flatten()
        assert all(int((unmeasured & (ring == j)).sum()) > 100 for j in range(3)), rung
