"""The slice route serves what the group route serves, slice for slice (#1757, #2673).

The n2n and self_supervised M4Raw cohorts moved to ``data.slice_level_records``.
For the same (group, slice) the two routes must hand the model the same input,
target, second repetition, coil maps and masks, and validation must still write
one row per slice under the same identity keys. What legitimately differs is
pinned beside it: the k-space scale (``test_m4raw_slice_route_scan_level.py``).
"""

from __future__ import annotations

import pytest
import torch

from spectramr.data.collation.strategies import ImageCollateStrategy
from spectramr.data.m4raw.reads import _pe_support
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from spectramr.infrastructure.reporting.per_slice import SLICE_KEY
from spectramr.infrastructure.training.validation_rows import expand_depth, identifier_strings
from tests.fixtures import m4raw_slice_volumes as vols

_PATIENTS = ("2022061001", "2022061002")


def _files(tmp_path, *, maps: bool) -> tuple[list, dict]:
    files = []
    for g, patient in enumerate(_PATIENTS):
        files += vols.write_group(tmp_path / "data", patient, seed=g + 1)
    extra: dict = {}
    if maps:
        vols.write_maps(tmp_path / "maps", files)
        extra = {"coil_maps_root": tmp_path / "maps", "coil_maps_missing": "raise"}
    return files, extra


def _pair(tmp_path, *, maps: bool = True, transform=None, **kw):
    files, extra = _files(tmp_path, maps=maps)
    kw = {"single_contrast": True, "coil_processing_mode": "none", **extra, **kw}
    return (
        M4RawRepetitionDataset(files, transform=transform, **kw),
        M4RawRepetitionDataset(files, transform=transform, slice_level_records=True, **kw),
    )


_LOO = {
    "target_mode": "phase_aligned_mean",
    "nex_target_exclude_input": True,
    "emit_alternate_input": True,
}
_ROUTES = {
    "loo_mean_alt_maps": (_LOO, None),
    "rep_pair": ({"target_mode": "rep_pair", "nex_target_exclude_input": True}, None),
    "r2r": ({"target_mode": "r2r", "n2n_pairing": "ordered"}, None),
    "nullspace_committed": (
        {"target_mode": "nullspace_r2r", "n2n_pairing": "ordered", "r2r_whitening": "committed"},
        None,
    ),
}


@pytest.mark.parametrize("route", list(_ROUTES))
def test_every_image_of_a_slice_record_is_that_slice_of_the_group(tmp_path, route) -> None:
    """Equal up to float32 round-off: the phase-alignment sums run over a batch
    of six planes on one route and one plane on the other (measured <= 2e-5 on
    k-space values of order 10^2)."""
    kw, transform = _ROUTES[route]
    vol, sl = _pair(tmp_path, transform=transform, **kw)
    volumes = [vol[g] for g in range(len(vol))]
    assert len(sl) == len(vol) * vols.SLICES
    for k, record in enumerate(sl.index):
        g, s = record["group_index"], record["slice_index"]
        subject, whole = sl[k], volumes[g]
        names = set(subject.get_images_names())
        assert names == set(whole.get_images_names()), (route, names)
        assert {"input", "sensitivity_complex"} <= names
        for name in names:
            expected = whole[name].data[..., s : s + 1]
            torch.testing.assert_close(
                subject[name].data, expected, rtol=1e-5, atol=1e-4, msg=f"{route}:{name}"
            )
        for key in ("subject_id", "contrast", "repetition_group", "file_id"):
            assert subject[key] == whole[key], key
        assert int(subject["slice_index"]) == s


def test_the_comparison_sees_a_planted_off_by_one_slice(tmp_path) -> None:
    """The planted shape: a record serving its neighbour's slice. The tolerance
    above must not absorb it, or the equivalence test would pass vacuously."""
    vol, sl = _pair(tmp_path, maps=False, **_LOO)
    whole = vol[0]
    for name in ("input", "target", "input_alt"):
        neighbour = whole[name].data[..., 3:4]
        assert not torch.allclose(sl[2][name].data, neighbour, rtol=1e-5, atol=1e-4), name


def test_acquired_line_support_is_per_slice_on_a_record() -> None:
    """``_pe_support`` is the union over slices on a volume and one slice's on a
    record. M4Raw's sampled columns always carry noise, so the two agree on real
    data; a column that is exactly zero on one slice only is where they part."""
    kspace = torch.from_numpy(vols.volume(seed=3))
    assert torch.equal(_pe_support(kspace), _pe_support(kspace[2:3]))
    kspace[2, :, :, 5] = 0
    assert bool(_pe_support(kspace)[5]) and not bool(_pe_support(kspace[2:3])[5])


def _rows(dataset) -> list[tuple[str, ...]]:
    """What ``validation_batches.csv`` keys on: the real collate, ``expand_depth``
    and the row writer's identifier rendering, at validation batch size 1."""
    collate = ImageCollateStrategy(squeeze_depth_dim=True).collate
    batches = (collate([dataset[i]]) for i in range(len(dataset)))
    rows = []
    for batch in expand_depth(batches):
        cells = identifier_strings(batch, 1)
        rows.append(tuple(cells[key] for key in SLICE_KEY))
    return rows


def test_validation_writes_the_same_slice_rows_on_both_routes(tmp_path) -> None:
    vol, sl = _pair(tmp_path, maps=False, **_LOO)
    on_groups, on_slices = _rows(vol), _rows(sl)
    assert len(on_slices) == len(_PATIENTS) * vols.SLICES
    assert len(set(on_slices)) == len(on_slices), "a slice was scored twice"
    assert sorted(on_slices) == sorted(on_groups)
    assert all(all(cell != "" for cell in row) for row in on_slices)
    assert {row[2] for row in on_slices} == {str(s) for s in range(vols.SLICES)}
