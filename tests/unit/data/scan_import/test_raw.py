"""Raw files of every vendor sort into one known k-space, and what cannot be placed is refused."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from spectramr_io.testing import ge, ismrmrd, philips, twix

from spectramr.data.scan_import.convert import scan_reader
from spectramr.data.scan_import.raw import raw_volumes
from spectramr.infrastructure.physics.fft_ops import fft1c
from tests.unit.data.scan_import import _scans as scans


def _read(path, line_order="declared", volumes="all"):
    return list(raw_volumes(path, scan_reader(path), line_order, volumes))  # ty: ignore[invalid-argument-type]


def _stack(volume):
    return np.stack([g.kspace for g in volume.grids])


@pytest.mark.parametrize("vendor", sorted(scans.WRITERS))
def test_the_lines_sort_into_the_known_kspace(tmp_path, vendor):
    k = scans.kspace()
    path = scans.WRITERS[vendor](tmp_path, k)
    assert scan_reader(path) == vendor
    (volume,) = _read(path, "acquisition" if vendor == "ge" else "declared")
    want = np.round(k) if vendor == "ge" else k
    np.testing.assert_allclose(_stack(volume), want, atol=1e-6 * np.abs(want).max())
    assert volume.name == "volume" and volume.grids[0].sampled.all()
    assert volume.grids[0].recon_matrix == (scans.NY, scans.NX)


def test_a_ge_file_is_refused_until_the_line_order_is_accepted(tmp_path):
    path = scans.write_ge(tmp_path, scans.kspace())
    with pytest.raises(ValueError, match=r"which phase encoding each line holds.*line_order"):
        _read(path)


def test_echoes_become_volumes_chosen_by_name(tmp_path):
    k = np.round(scans.kspace()).swapaxes(1, 2)
    path = ge.write_pfile(tmp_path / "P1.7", np.stack([k, 2 * k], axis=1))
    first, second = _read(path, "acquisition")
    assert (first.name, second.name) == ("contrast0", "contrast1")
    np.testing.assert_allclose(_stack(second), 2 * _stack(first))
    assert [v.name for v in _read(path, "acquisition", ["*1"])] == ["contrast1"]
    with pytest.raises(ValueError, match="holds 2 volumes: contrast0, contrast1"):
        _read(path, "acquisition", "single")


def test_averages_are_averaged_and_missing_lines_stay_zero(tmp_path):
    k = scans.kspace()[:1]
    vectors = [
        philips.Vectors(k[0, :, y] * (1 + a), channels=(0, 1), labels={"ky": y - 4, "aver": a})
        for y in (0, 2, 4, 6, 7)
        for a in (0, 1)
    ]
    (volume,) = _read(philips.write_list_data(tmp_path / "raw", vectors))
    rows = volume.grids[0].sampled.any(axis=1)
    assert rows.tolist() == [True, False, True, False, True, False, True, True]
    np.testing.assert_allclose(volume.grids[0].kspace[:, rows], 1.5 * k[0][:, rows], rtol=1e-6)
    assert volume.notes == {"averages": 2, "phase_lines": 5}


def test_a_partial_fourier_scan_keeps_its_centre(tmp_path):
    k = scans.kspace()[:1]
    kept = range(3, scans.NY)  # ky -1 .. 3 of -4 .. 3
    vectors = [philips.Vectors(k[0, :, y], channels=(0, 1), labels={"ky": y - 4}) for y in kept]
    (volume,) = _read(philips.write_list_data(tmp_path / "raw", vectors))
    assert volume.grids[0].kspace.shape[1] == scans.NY
    np.testing.assert_allclose(volume.grids[0].kspace[:, 3:], k[0][:, 3:], rtol=1e-6)
    assert not volume.grids[0].sampled[:3].any()


def test_partitions_become_slices(tmp_path):
    k = scans.kspace()
    kz = fft1c(torch.from_numpy(np.concatenate([k, k[:1]])), dim=0).numpy()  # 4 partitions
    vectors = [
        philips.Vectors(kz[z, :, y], channels=(0, 1), labels={"ky": y - 4, "kz": z - 2})
        for z in range(4)
        for y in range(scans.NY)
    ]
    (volume,) = _read(philips.write_list_data(tmp_path / "raw", vectors))
    np.testing.assert_allclose(_stack(volume)[:3], k, atol=1e-5 * np.abs(k).max())
    del vectors[5]
    with pytest.raises(ValueError, match="undersampled along its partitions"):
        _read(philips.write_list_data(tmp_path / "cut", vectors))


def test_what_cannot_be_placed_is_refused_with_its_reason(tmp_path):
    k = scans.kspace()
    with pytest.raises(ValueError, match="reach step 7 of the 12"):
        _read(scans.write_twix(tmp_path, k, lines_declared=12))
    with pytest.raises(ValueError, match="its trajectory is 'spiral'"):
        _read(scans.write_ismrmrd(tmp_path, k, trajectory="spiral"))
    lines = [philips.Vectors(k[0, :, y], channels=(0, 1), labels={"ky": y - 4}) for y in range(8)]
    with pytest.raises(ValueError, match="given twice"):
        _read(philips.write_list_data(tmp_path / "twice", [*lines, lines[2]]))
    lines[1].labels["sign"] = -1
    with pytest.raises(ValueError, match="run backwards"):
        _read(philips.write_list_data(tmp_path / "epi", lines))


def test_a_reflected_siemens_line_is_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(twix.BIT, "reflect", 24)
    lines = [twix.Line(data=v) for v in scans.kspace()[0].swapaxes(0, 1)]
    lines[0].flags = ("reflect",)
    twix.write_twix(tmp_path / "epi.dat", [[*lines, twix.Line(flags=("acqend",))]])
    with pytest.raises(ValueError, match="run backwards"):
        _read(tmp_path / "epi.dat")


def test_a_reversed_ismrmrd_line_is_refused(tmp_path):
    heads, data, traj = ismrmrd.acquisitions([((ismrmrd.REVERSE,), 0, 0)], ns=20)
    path = ismrmrd.write(tmp_path / "epi.h5", heads, data, traj)
    with pytest.raises(ValueError, match="run backwards"):
        _read(path)
