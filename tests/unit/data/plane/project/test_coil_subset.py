"""Family 2 (coil selection) against ``data/transforms/coil_subset.py``: masked coil images,
unit-RSS maps, masked covariance, ``coil_keep``, the full-coil reference, refusals, history; the
dropout given the owner's recorded keep set, and its native draw by distribution."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, kspace_entries, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.coil_subset")

# unit_coil_rss: torch's outer sum orders its last columns differently (native README, coil row 5).
MAPS_ATOL = {"sensitivity_complex": 2e-6, "sensitivity": 2e-6}


@pytest.mark.parametrize("keep", [[0, 2], [1], [3, 0, 1], [0, 1, 2, 3]])
@pytest.mark.parametrize("reference", ["full", "subset"])
@pytest.mark.parametrize(
    "drop", [(), ("sensitivity_complex",), ("sensitivity_complex", "sensitivity")]
)
def test_subset_writes_what_the_owner_writes(keep, reference, drop):
    entries = {k: v for k, v in kspace_entries().items() if k not in drop}
    want = owner.CoilSubset(keep=keep, reference=reference)(build(owner_tio, entries))
    got = P.CoilSubset(keep=keep, reference=reference)(build(T, entries))
    assert_same(want, got, atol=MAPS_ATOL)
    assert got["coil_keep"].dtype == torch.bool
    assert (
        P.CoilSubset(keep=keep, reference=reference).applied_record()
        == owner.CoilSubset(keep=keep, reference=reference).applied_record()
    )


def test_unit_rss_maps_are_within_two_float32_ulps():
    entries = kspace_entries(coils=6, seed=4)
    want = owner.CoilSubset(keep=[0, 3, 5])(build(owner_tio, entries))
    got = P.CoilSubset(keep=[0, 3, 5])(build(T, entries))
    for key in MAPS_ATOL:
        a, b = want[key].data, got[key].data
        ulp = torch.finfo(torch.float32).eps * a.abs().clamp_min(1e-30)
        assert ((a - b).abs() <= 2 * ulp + 1e-12).all(), key


@pytest.mark.parametrize("seed", range(12))
def test_dropout_given_the_owners_draws_is_the_owners_output(seed):
    entries = kspace_entries(seed=seed)
    torch.manual_seed(seed)
    want = owner.CoilDropout(probability=0.6, min_coils=2)(build(owner_tio, entries))
    port = P.CoilDropout(probability=0.6, min_coils=2)
    replay = {"CoilDropout": {"keep": want["coil_keep"]}}
    got = native.plane_stage_apply(port, build(T, entries), None, replay)
    want.applied_transforms.clear()
    assert_same(want, got, atol=MAPS_ATOL, history=False)


def test_dropout_native_draws_follow_the_owners_distribution():
    coils, p, n = 4, 0.5, 600
    fired, counts, kept_by_coil = 0, [], torch.zeros(coils)
    for i in range(n):
        with T.draw_scope(f"s{i}", seed=3):
            out = P.CoilDropout(probability=p, min_coils=2)(build(T, kspace_entries()))
        keep = out["coil_keep"]
        if not keep.all():
            fired += 1
            counts.append(int(keep.sum()))
            kept_by_coil += keep.float()
    assert abs(fired / n - p) < 4 * (p * (1 - p) / n) ** 0.5
    assert set(counts) == {2, 3}
    assert abs(counts.count(2) / len(counts) - 0.5) < 4 * (0.25 / len(counts)) ** 0.5
    share = kept_by_coil / kept_by_coil.sum()
    assert (share - 1 / coils).abs().max() < 0.05


def test_history_and_drawing_outside_a_scope_follow_the_plane_protocol():
    entries = kspace_entries()
    want = owner.CoilSubset(keep=[1, 2])(build(owner_tio, entries))
    got = P.CoilSubset(keep=[1, 2])(build(T, entries))
    assert [n for n, _ in got.applied_transforms] == [n for n, _ in want.applied_transforms]
    with pytest.raises(RuntimeError, match="draw_scope"):
        P.CoilDropout(probability=0.5)(build(T, entries))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"keep": []}, {"keep": [0, 0]}, {"keep": [-1, 2]}, {"keep": [0], "reference": "half"},
        {"keep": (1, 1.0)},
    ],
)  # fmt: skip
def test_subset_construction_errors_are_the_owners(kwargs):
    with pytest.raises(ValueError) as want:
        owner.CoilSubset(**kwargs)
    with pytest.raises(ValueError) as got:
        P.CoilSubset(**kwargs)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize(
    "kwargs", [{"probability": 1.0}, {"probability": -0.1}, {"probability": 0.2, "min_coils": 0}]
)
def test_dropout_construction_errors_are_the_owners(kwargs):
    with pytest.raises(ValueError) as want:
        owner.CoilDropout(**kwargs)
    with pytest.raises(ValueError) as got:
        P.CoilDropout(**kwargs)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize(
    ("extra", "make"),
    [
        ({}, lambda m: m.CoilSubset(keep=[4])),
        ({"coil_unwhitener": torch.eye(4)}, lambda m: m.CoilSubset(keep=[0])),
        ({"coil_keep": torch.ones(4, dtype=torch.bool)}, lambda m: m.CoilSubset(keep=[0])),
        ({}, lambda m: m.CoilDropout(probability=0.5, min_coils=4)),
        ({"input": ("scalar", torch.zeros(3, 8, 6, 1, dtype=torch.complex64))}, lambda m: m.CoilSubset(keep=[0])),
    ],
)  # fmt: skip
def test_apply_time_refusals_are_the_owners(extra, make):
    entries = {**kspace_entries(), **extra}
    torch.manual_seed(0)
    with pytest.raises(ValueError) as want:
        make(owner)(build(owner_tio, entries))
    with T.draw_scope("x", seed=1), pytest.raises(ValueError) as got:
        make(P)(build(T, entries))
    assert str(got.value) == str(want.value)
