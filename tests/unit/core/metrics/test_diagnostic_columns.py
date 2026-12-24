"""Column-name owner of the windowed generative diagnostics."""

from __future__ import annotations

import pytest

from spectramr.core.metrics.diagnostic_columns import (
    KL_LATENT_PREFIX,
    KL_LATENT_SLOTS,
    TIMESTEP_BINS,
    TIMESTEP_SQERR_PREFIX,
    column_index,
    kl_latent_columns,
    timestep_bin_count,
    timestep_bin_starts,
    timestep_columns,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("horizon", [1, 3, 8, 16, 17, 1000, 4000])
def test_bin_starts_match_the_floor_binning(horizon: int) -> None:
    n = timestep_bin_count(horizon)
    assert n == min(horizon, TIMESTEP_BINS)
    starts = timestep_bin_starts(horizon)
    for t in range(horizon):
        k = t * n // horizon
        assert starts[k] <= t
        assert k == n - 1 or t < starts[k + 1]


def test_short_horizon_gets_one_bin_per_rung() -> None:
    assert timestep_bin_starts(8) == tuple(range(8))


def test_names_round_trip_and_avoid_loss_and_psnr() -> None:
    cols = timestep_columns(1000)
    assert [column_index(c, TIMESTEP_SQERR_PREFIX) for c in cols] == list(timestep_bin_starts(1000))
    latents = kl_latent_columns()
    assert len(latents) == KL_LATENT_SLOTS
    assert [column_index(c, KL_LATENT_PREFIX) for c in latents] == list(range(KL_LATENT_SLOTS))
    for name in (*cols, *latents):
        assert "loss" not in name and "psnr" not in name


def test_foreign_names_do_not_parse() -> None:
    assert column_index("kl", KL_LATENT_PREFIX) is None
    assert column_index("kl_latent_x", KL_LATENT_PREFIX) is None


def test_non_positive_horizon_raises() -> None:
    with pytest.raises(ValueError):
        timestep_bin_count(0)


def test_critic_columns_are_the_names_the_gan_plotter_reads() -> None:
    from spectramr.core.metrics.diagnostic_columns import D_ACC_COLUMN, GP_NORM_COLUMN

    assert (D_ACC_COLUMN, GP_NORM_COLUMN) == ("d_acc", "gp_norm")
    for name in (D_ACC_COLUMN, GP_NORM_COLUMN):
        assert "loss" not in name and "psnr" not in name
