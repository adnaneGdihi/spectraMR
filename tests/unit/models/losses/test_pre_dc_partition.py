"""The pre-DC partition: the null band and the rung bins are disjoint and lie inside the support."""

from __future__ import annotations

import itertools

import pytest
import torch

from spectramr.models.losses.pre_dc_partition import aligned_mask, pre_dc_weights
from tests.utils.host_reads import host_reads

_REF = torch.zeros(1, 4, 4, 6)


def _support() -> torch.Tensor:
    a = torch.ones(1, 1, 4, 6)
    a[..., 4:] = 0.0  # two never-acquired columns
    return a


def _masks() -> dict[str, torch.Tensor | None]:
    half = torch.zeros(1, 1, 4, 6)
    half[..., ::2] = 1.0
    return {
        "unknown": None,
        "half": half,
        "covers_support": _support(),
        "all_ones": torch.ones(1, 1, 4, 6),
        "all_zero": torch.zeros(1, 1, 4, 6),
    }


@pytest.mark.parametrize(
    ("label", "support", "null_on", "rung_on"),
    [
        (label, support, null_on, rung_on)
        for label in _masks()
        for support in ("plane", None)
        for null_on, rung_on in itertools.product((True, False), repeat=2)
    ],
)
def test_the_two_weights_are_disjoint_and_inside_the_support(label, support, null_on, rung_on):
    a = _support() if support == "plane" else None
    null, rung = pre_dc_weights(_masks()[label], _REF, a, null_band_on=null_on, rung_on=rung_on)
    within = torch.ones(1, 1, 4, 6) if a is None else a
    zero = torch.zeros(1, 1, 4, 6)
    n = zero if null is None else null.expand_as(zero)
    r = zero if rung is None else rung.expand_as(zero)
    assert not (n * r).any(), "a bin is weighed by both terms"
    assert not ((n + r) * (1 - within)).any(), "a weighed bin lies outside the support"
    assert (null is None) == (not null_on)
    assert (rung is None) == (not rung_on or label == "unknown")


def test_a_rung_with_no_null_band_falls_back_to_the_support_only_without_the_rung_term():
    a, full = _support(), _support()
    null_alone, _ = pre_dc_weights(full, _REF, a, null_band_on=True, rung_on=False)
    assert torch.equal(null_alone, a), "the t=0 rung lost its only gradient"
    null_both, rung = pre_dc_weights(full, _REF, a, null_band_on=True, rung_on=True)
    assert not null_both.any() and torch.equal(rung, a)


@pytest.mark.parametrize("label", ["half", "covers_support", "all_ones", "all_zero"])
@pytest.mark.parametrize("rung_on", [True, False])
def test_the_weights_are_built_without_reading_the_device(label, rung_on):
    mask, support = _masks()[label], _support()
    assert not host_reads(
        lambda: pre_dc_weights(mask, _REF, support, null_band_on=True, rung_on=rung_on)
    )


def test_the_null_band_counts_only_acquired_unkept_bins():
    null, _ = pre_dc_weights(_masks()["half"], _REF, _support(), null_band_on=True, rung_on=False)
    # Columns 1 and 3 are unkept and acquired; column 5 is never acquired.
    assert float(null.sum()) == 2 * 4
    assert not null[..., 4:].any()


def test_a_rung_mask_that_overruns_the_support_is_clipped_to_it():
    """PLANTED: an all-ones identity mask on padded data; the old rung weight was the mask."""
    _, rung = pre_dc_weights(
        torch.ones(1, 1, 4, 6), _REF, _support(), null_band_on=False, rung_on=True
    )
    assert not rung[..., 4:].any()


def test_aligned_mask_collapses_a_non_broadcasting_coil_axis_and_refuses_another_plane():
    m = torch.zeros(1, 3, 4, 6)
    m[:, 1, 0, 0] = 1.0
    out = aligned_mask(m, _REF)
    assert out.shape == (1, 1, 4, 6) and float(out[0, 0, 0, 0]) == 1.0
    assert aligned_mask(torch.ones(1, 1, 4, 5), _REF) is None
    assert aligned_mask(None, _REF) is None
