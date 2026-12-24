"""Off-grid relabelling and refusal of mask-reading metrics."""

from __future__ import annotations

import pytest

from spectramr.core.metrics.offgrid_partition import (
    offgrid_bases,
    offgrid_label,
    offgrid_refused,
    relabel_offgrid_metrics,
)


@pytest.mark.parametrize(
    ("key", "label"),
    [
        ("ring_power_ratio_mid1_unmeasured", "ring_power_ratio_mid1_uncovered"),
        ("ring_power_ratio_mid1_measured", "ring_power_ratio_mid1_covered"),
        ("val_unacquired_bin_nrmse_8x", "val_uncovered_bin_nrmse_8x"),
        ("acquired_bin_nrmse", "covered_bin_nrmse"),
        ("null_band_nrmse_outer", "uncovered_band_nrmse_outer"),
        ("fabrication_excess_16x", "fabrication_excess_uncovered_16x"),
        ("eta_null", "eta_uncovered"),
        ("heldout_slope_dev_unmeasured", "heldout_slope_dev_uncovered"),
        ("ring_nrmse_mid1", "ring_nrmse_mid1_offgrid"),
    ],
)
def test_every_mask_reading_column_gets_a_coverage_label(key: str, label: str) -> None:
    assert offgrid_label(key) == label


@pytest.mark.parametrize(
    "key",
    [
        "ndcr",
        "val_zf_ndcr_8x",
        "unobservable_error_fraction",
        "ring_input_noise_gain_mid1_measured",
        "heldout_sampler_rings_closed",
    ],
)
def test_metrics_that_need_a_measured_bin_are_refused(key: str) -> None:
    assert offgrid_refused(key)
    with pytest.raises(ValueError, match="grid coverage"):
        relabel_offgrid_metrics({key: 0.1})


def test_a_declared_refused_metric_raises_even_when_not_computed() -> None:
    with pytest.raises(ValueError, match="ndcr"):
        relabel_offgrid_metrics({"acquired_bin_nrmse": 0.1}, declared=["ndcr"])


def test_mean_bases_follow_the_relabelled_columns() -> None:
    """The ``_mean`` pooling reads ``<base>_<R>x``; its bases must be the relabelled ones."""
    aware = ["acquired_bin_nrmse", "ndcr", "ring_nrmse_high"]
    bases = offgrid_bases(["psnr", "acquired_bin_nrmse", "ndcr", "ring_nrmse_high"], aware)
    assert bases == ["psnr", "covered_bin_nrmse", "ring_nrmse_high_offgrid"]


def test_no_relabelled_column_keeps_a_cartesian_name() -> None:
    out = relabel_offgrid_metrics({"acquired_bin_nrmse": 0.1, "ring_nrmse_high": 0.2})
    assert out == {"covered_bin_nrmse": 0.1, "ring_nrmse_high_offgrid": 0.2}
