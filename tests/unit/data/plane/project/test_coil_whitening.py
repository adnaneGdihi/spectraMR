"""``CoilWhitening`` against ``data/transforms/coil_whitening.py``: whitened coil images
(complex and interleaved), unit-RSS maps, the kept identity covariance, the unwhitener, the
stamp, refusals and history; alone and after a coil subset."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.config.schemas.data import M4RAW_DATASET_TYPES
from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, kspace_entries, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner_subset = twin(__name__, "spectramr.data.transforms.coil_subset")
owner = twin(__name__, "spectramr.data.transforms.coil_whitening")

# The owner mixes with MKL cgemm, the stage sums coils in order: a C-term float32 sum apart.
ATOL = dict.fromkeys(("input", "target", "kspace", "sensitivity_complex", "sensitivity"), 1e-05)
ATOL["coil_unwhitener"] = 1e-6
M4RAW = sorted(M4RAW_DATASET_TYPES)[0]
COMMITTED_COILS = single_repetition_covariance().shape[-1]


def _entries(coils=4, drop=(), seed=0):
    return {k: v for k, v in kspace_entries(coils=coils, seed=seed).items() if k not in drop}


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    "drop", [(), ("sensitivity",), ("sensitivity_complex", "sensitivity"), ("kspace",)]
)
def test_scan_whitening_writes_what_the_owner_writes(seed, drop):
    entries = _entries(drop=drop, seed=seed)
    want = owner.CoilWhitening(source="scan")(build(owner_tio, entries))
    got = P.CoilWhitening(source="scan")(build(T, entries))
    assert_same(want, got, atol=ATOL)
    assert got["coil_whitening_record"] == "zca;source=scan;coils=4"


@pytest.mark.parametrize("keep", [[0, 2], [1, 2, 3]])
def test_whitening_after_a_subset_whitens_the_kept_block(keep):
    entries = _entries()
    want = owner_tio.Compose(
        [owner_subset.CoilSubset(keep=keep, reference="subset"), owner.CoilWhitening(source="scan")]
    )(build(owner_tio, entries))
    with T.draw_scope("x", seed=1):
        got = T.Compose(
            [P.CoilSubset(keep=keep, reference="subset"), P.CoilWhitening(source="scan")]
        )(build(T, entries))
    assert_same(want, got, atol=ATOL)


def test_committed_whitening_uses_the_m4raw_matrix():
    entries = _entries(coils=COMMITTED_COILS, drop=("noise_covariance",))
    want = owner.CoilWhitening(source="committed", dataset_type=M4RAW)(build(owner_tio, entries))
    port = P.CoilWhitening(source="committed", dataset_type=M4RAW)
    got = port(build(T, entries))
    assert_same(want, got, atol=ATOL)
    declared = owner.CoilWhitening(source="committed", dataset_type=M4RAW).applied_record()
    assert port.applied_record() == declared


@pytest.mark.parametrize(
    "kwargs",
    [{"source": "fit"}, {"source": "committed", "dataset_type": "fastmri"}, {"source": None}],
)
def test_construction_errors_are_the_owners(kwargs):
    with pytest.raises(ValueError) as want:
        owner.CoilWhitening(**kwargs)
    with pytest.raises(ValueError) as got:
        P.CoilWhitening(**kwargs)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize(
    "drop, extra",
    [
        (("sensitivity_complex",), {}),
        (("noise_covariance",), {}),
        ((), {"extra": ("scalar", torch.zeros(3, 8, 6, 1, dtype=torch.complex64))}),
    ],
)
def test_apply_time_refusals_are_the_owners(drop, extra):
    entries = {**_entries(drop=drop), **extra}
    with pytest.raises(ValueError) as want:
        owner.CoilWhitening(source="scan")(build(owner_tio, entries))
    with pytest.raises(ValueError) as got:
        P.CoilWhitening(source="scan")(build(T, entries))
    assert str(got.value) == str(want.value)
