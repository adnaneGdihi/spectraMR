"""On-device diagnostic windows: values against a direct reference, and the CSV round trip."""

from __future__ import annotations

import csv
import math
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from spectramr.core.metrics.diagnostic_columns import (  # noqa: E402
    KL_LATENT_SLOTS,
    kl_latent_columns,
    timestep_bin_starts,
    timestep_columns,
)
from spectramr.core.metrics.scalar_transfer import fuse_to_host  # noqa: E402
from spectramr.infrastructure.training.utils.metric_windows import (  # noqa: E402
    CriticDiagnosticsWindow,
    LatentKLWindow,
    TimestepBinnedError,
    per_latent_gaussian_kl,
    per_sample_squared_error,
)

pytestmark = pytest.mark.unit


def _reference_bins(errors: list[float], ts: list[int], horizon: int) -> list[float]:
    starts = timestep_bin_starts(horizon)
    sums, counts = [0.0] * len(starts), [0] * len(starts)
    for e, t in zip(errors, ts, strict=True):
        k = max(i for i, s in enumerate(starts) if s <= t)
        sums[k] += e
        counts[k] += 1
    return [s / c if c else math.nan for s, c in zip(sums, counts, strict=True)]


def test_squared_error_matches_reference_real_and_complex() -> None:
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(3, 2, 4, 4, generator=g), torch.randn(3, 2, 4, 4, generator=g)
    torch.testing.assert_close(per_sample_squared_error(a, b), ((a - b) ** 2).mean(dim=(1, 2, 3)))
    ac, bc = torch.complex(a, b), torch.complex(b, a)
    ref = (ac - bc).abs().pow(2).mean(dim=(1, 2, 3))
    torch.testing.assert_close(per_sample_squared_error(ac, bc), ref)
    with pytest.raises(ValueError):
        per_sample_squared_error(a, b[:, :1])


def test_timestep_window_matches_reference_over_several_steps_then_resets() -> None:
    horizon = 100
    window = TimestepBinnedError(horizon, "cpu")
    g = torch.Generator().manual_seed(1)
    all_err: list[float] = []
    all_t: list[int] = []
    for _ in range(5):
        err = torch.rand(6, generator=g)
        ts = torch.randint(0, horizon // 2, (6,), generator=g)
        window.update(err, ts)
        all_err += err.tolist()
        all_t += ts.tolist()
    drained = window.drain()
    assert list(drained) == list(timestep_columns(horizon))
    got = [v.item() for v in drained.values()]
    for g_v, r_v in zip(got, _reference_bins(all_err, all_t, horizon), strict=True):
        assert (math.isnan(g_v) and math.isnan(r_v)) or g_v == pytest.approx(r_v, rel=1e-6)
    assert all(math.isnan(v.item()) for v in window.drain().values())


def test_timestep_window_refuses_float_timesteps() -> None:
    with pytest.raises(TypeError):
        TimestepBinnedError(10, "cpu").update(torch.ones(2), torch.tensor([0.1, 0.5]))


@pytest.mark.parametrize("latent_shape", [(4, 5), (4, 40, 3, 3)])
def test_latent_kl_window_ranks_the_window_mean(latent_shape: tuple[int, ...]) -> None:
    g = torch.Generator().manual_seed(2)
    window = LatentKLWindow("cpu")
    steps = [
        (torch.randn(latent_shape, generator=g), torch.randn(latent_shape, generator=g))
        for _ in range(3)
    ]
    for mu, lv in steps:
        window.update(mu, lv)
    ref = sum(
        (0.5 * (mu**2 + lv.exp() - lv - 1)).transpose(0, 1).flatten(1).mean(1) for mu, lv in steps
    ) / len(steps)
    mu0, lv0 = steps[0]
    # Summing the per-latent KL over channels and averaging over the rest is the objective's KL.
    total = -0.5 * torch.sum(1 + lv0 - mu0**2 - lv0.exp(), dim=1).mean()
    torch.testing.assert_close(per_latent_gaussian_kl(mu0, lv0).sum(), total)
    ranked = torch.sort(ref, descending=True).values
    width = ranked.numel()
    if width > KL_LATENT_SLOTS:
        idx = torch.linspace(0, width - 1, KL_LATENT_SLOTS).round().long()
        expected = ranked[idx]
    else:
        expected = torch.cat([ranked, torch.full((KL_LATENT_SLOTS - width,), float("nan"))])
    got = torch.stack(list(window.drain().values()))
    torch.testing.assert_close(got, expected, equal_nan=True)
    assert got[0] == ranked.max() and got[min(width, KL_LATENT_SLOTS) - 1] == ranked.min()


def test_empty_latent_window_drains_nan_on_its_device() -> None:
    drained = LatentKLWindow("cpu").drain()
    assert list(drained) == list(kl_latent_columns())
    assert all(math.isnan(v.item()) for v in drained.values())


def test_base_strategy_drains_and_declares_every_window_column() -> None:
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    stub = types.SimpleNamespace(
        _metric_windows=(TimestepBinnedError(8, "cpu"), LatentKLWindow("cpu"))
    )
    declared = BaseTrainingStrategy.declared_metric_keys(stub)
    drained = BaseTrainingStrategy.drain_window_metrics(stub)
    assert declared == set(drained) == set(timestep_columns(8)) | set(kl_latent_columns())


def _write_training_csv(path: Path, rows: list[dict[str, float]]) -> None:
    fields = ["iteration", "epoch", *rows[0]]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({"iteration": (i + 1) * 10, "epoch": 0, **row})


def _drain_to_host(window: object) -> dict[str, float]:
    drained = window.drain()  # type: ignore[attr-defined]
    return dict(zip(drained, fuse_to_host(list(drained.values())), strict=True))


def test_emitted_columns_draw_both_plotters(tmp_path: Path) -> None:
    from spectramr.infrastructure.reporting.aggregator_flatten import _melt_metrics_csv
    from spectramr.infrastructure.reporting.plotters.generative import (
        diffusion_diagnostics,
        vae_diagnostics,
    )

    g = torch.Generator().manual_seed(3)
    t_window, kl_window = TimestepBinnedError(1000, "cpu"), LatentKLWindow("cpu")
    rows = []
    for _ in range(8):
        for _ in range(10):
            t_window.update(torch.rand(4, generator=g), torch.randint(0, 1000, (4,), generator=g))
            kl_window.update(torch.randn(4, 6, generator=g), torch.randn(4, 6, generator=g))
        rows.append(
            {
                "kl": 1.0,
                "reconstruction": 0.5,
                **_drain_to_host(t_window),
                **_drain_to_host(kl_window),
            }
        )
    csv_path = tmp_path / "training_metrics.csv"
    _write_training_csv(csv_path, rows)

    long_df = _melt_metrics_csv(csv_path, "train", "run", "arm")
    # Slots beyond a 6-wide latent are all-NaN and dropped by the aggregator.
    assert {c for c in kl_latent_columns() if c in set(long_df["metric"])} == set(
        kl_latent_columns()[:6]
    )
    assert diffusion_diagnostics.make(long_df, tmp_path / "diff.pdf", formats=("png",)) is not None
    assert vae_diagnostics.make(long_df, tmp_path / "vae.pdf", formats=("png",)) is not None
    assert (tmp_path / "diff.png").is_file() and (tmp_path / "vae.png").is_file()


def test_critic_columns_draw_the_gan_plotter(tmp_path: Path) -> None:
    """Window -> CSV -> the report aggregator -> ``gen_gan_diagnostics``."""
    from spectramr.infrastructure.reporting.aggregator_flatten import _melt_metrics_csv
    from spectramr.infrastructure.reporting.plotters.generative import gan_diagnostics
    from spectramr.models.losses.critic_diagnostics import critic_accuracy

    g = torch.Generator().manual_seed(4)
    window = CriticDiagnosticsWindow(("d_acc", "gp_norm"), "cpu")
    rows = []
    for _ in range(6):
        for _ in range(5):
            real, fake = torch.randn(4, 1, 6, 6, generator=g), torch.randn(4, 1, 6, 6, generator=g)
            window.update(
                {"d_acc": critic_accuracy(real, fake, 0.0), "gp_norm": torch.rand((), generator=g)}
            )
        rows.append({"d_total_loss": 1.0, **_drain_to_host(window)})
    csv_path = tmp_path / "training_metrics.csv"
    _write_training_csv(csv_path, rows)

    long_df = _melt_metrics_csv(csv_path, "train", "run", "arm")
    assert {"d_acc", "gp_norm"} <= set(long_df["metric"])
    assert gan_diagnostics.make(long_df, tmp_path / "gan.pdf", formats=("png",)) is not None
    assert (tmp_path / "gan.png").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sync debug mode needs CUDA")
def test_updates_and_drains_neither_sync_nor_trip_deterministic_mode() -> None:
    import warnings

    t_window, kl_window = TimestepBinnedError(1000, "cuda"), LatentKLWindow("cuda")
    pred, target = torch.randn(4, 2, 8, 8, device="cuda"), torch.randn(4, 2, 8, 8, device="cuda")
    pred_c = torch.complex(pred, target)
    ts = torch.randint(0, 1000, (4,), device="cuda")
    mu, lv = torch.randn(4, 20, 2, 2, device="cuda"), torch.randn(4, 20, 2, 2, device="cuda")
    torch.cuda.synchronize()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.cuda.set_sync_debug_mode("error")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            t_window.update(per_sample_squared_error(pred, target), ts)
            t_window.update(per_sample_squared_error(pred_c, target), ts)
            kl_window.update(mu, lv)
            drained = {**t_window.drain(), **kl_window.drain()}
    finally:
        torch.cuda.set_sync_debug_mode("default")
        torch.use_deterministic_algorithms(False)
    assert all(v.device.type == "cuda" for v in drained.values())


def test_critic_window_counts_each_column_on_its_own_then_resets() -> None:
    window = CriticDiagnosticsWindow(("d_acc", "gp_norm"), "cpu")
    window.update({"d_acc": torch.tensor(0.25), "gp_norm": torch.tensor(2.0)})
    window.update({"d_acc": torch.tensor(0.75), "ignored": torch.tensor(9.0)})
    drained = {k: v.item() for k, v in window.drain().items()}
    assert drained == {"d_acc": 0.5, "gp_norm": 2.0}
    assert all(math.isnan(v.item()) for v in window.drain().values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sync debug mode needs CUDA")
def test_critic_window_and_accuracy_do_not_sync() -> None:
    from spectramr.models.losses.critic_diagnostics import critic_accuracy

    window = CriticDiagnosticsWindow(("d_acc", "gp_norm"), "cuda")
    real, fake = torch.randn(4, 1, 6, 6, device="cuda"), torch.randn(4, 1, 6, 6, device="cuda")
    norm = torch.rand((), device="cuda")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        window.update({"d_acc": critic_accuracy(real, fake, 0.0), "gp_norm": norm})
        drained = window.drain()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert all(v.device.type == "cuda" for v in drained.values())
