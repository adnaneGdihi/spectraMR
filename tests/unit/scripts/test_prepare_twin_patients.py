"""The scripts that turn public scans into measured twin patients, on synthetic volumes."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("spectramr_io.measured_maps", reason="needs a spectramr_io with the twins")

from spectramr.data.encodings import read_nifti  # noqa: E402

FOLDER = Path(__file__).resolve().parents[3] / "scripts" / "data" / "scanner_twin"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, FOLDER / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


volumes = _load("twin_volumes")
kirby = _load("prepare_kirby_pilot")
reference = _load("prepare_adc_reference")
fit_adc = _load("fit_adc")


def _head(grid):
    """A head with one bright spot at the person's right front, in ``(z, y, x)``."""
    nx, ny, nz = grid.GetSize()
    z, y, x = np.meshgrid(*(np.linspace(-1, 1, n) for n in (nz, ny, nx)), indexing="ij")
    head = (x**2 / 0.6 + y**2 / 0.8 + z**2 / 0.8) < 1
    rng = np.random.default_rng(0)
    values = head * (100 + 20 * rng.random(head.shape))
    values[((x - 0.4) ** 2 + (y - 0.3) ** 2 + z**2 < 0.06)] = 300
    return values.astype(np.float32)


def test_registration_finds_a_shift_and_refuses_a_head_that_fits_mirrored_as_well(monkeypatch):
    grid = volumes.axial_grid((0, 0, 0), (48, 48, 24), (4.0, 4.0, 6.0))
    fixed = volumes.image_on(_head(grid), grid)
    moved = volumes.axial_grid((5.0, -3.0, 2.0), (48, 48, 24), (4.0, 4.0, 6.0))
    transform, check = volumes.register(fixed, volumes.image_on(_head(grid), moved))
    np.testing.assert_allclose(transform.TransformPoint((0, 0, 0)), (5, -3, 2), atol=1.5)
    assert check["motion"] == "rigid"
    assert check["mutual_information"]["rigid"] > 1.2 * check["mirrored"]
    # Two scans that share the scanner's coordinates: a worse fit must not replace no motion.
    monkeypatch.setattr(volumes, "rigid_transform", lambda *a, **k: transform)
    still, check = volumes.register(fixed, fixed)
    assert check["motion"] == "none" and still.TransformPoint((1, 2, 3)) == (1, 2, 3)
    ball = _head(grid)
    ball = (ball > 0) * (100.0 + 50 * (np.arange(48)[None, :, None] > 24))
    symmetric = volumes.image_on(ball, grid)
    with pytest.raises(ValueError, match="mirrored"):
        volumes.register(symmetric, symmetric)


def test_fitted_maps_match_the_signal_equations_with_a_wrong_flip_angle():
    t1, t2, pd, adc = (np.array(v, np.float32).reshape(1, 1, 3) for v in (
        (800.0, 1300.0, 3000.0), (70.0, 90.0, 400.0), (0.7, 0.8, 1.0), (0.7e-3, 0.9e-3, 3e-3)))  # fmt: skip
    b1 = np.array([0.8, 1.0, 1.15], np.float32).reshape(1, 1, 3)
    e1, tr = np.exp(-100 / t1), 6653.0
    vfa = [
        1e5 * np.sin(b1 * a) * (1 - e1) / (1 - np.cos(b1 * a) * e1)
        for a in np.deg2rad([15.0, 60.0])
    ]
    tse = [1e4 * pd * b1 * (1 - np.exp(-tr / t1)) * np.exp(-te / t2) for te in (28.24, 80.0)]
    rng = np.random.default_rng(1)
    directions = rng.normal(size=(12, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    directions[-1] = 0
    b = np.r_[np.full(11, 700.0), 0.0]
    # An anisotropic tensor whose mean diffusivity is adc.
    along = 1 + 0.5 * (3 * directions[:, 0] ** 2 - 1)
    dti = [1e4 * np.exp(-bi * adc * k) for bi, k in zip(b, along, strict=True)]
    protocol = {"flip": [15.0, 60.0], "tr_vfa": 100.0, "te": [28.24, 80.0], "tr_tse": tr,
                "b": b, "directions": directions}  # fmt: skip
    frames = {"vfa": vfa, "tse": tse, "dti": dti}
    maps = kirby.fit_maps(frames, b1, protocol)
    np.testing.assert_allclose(maps["T1"] * 1e3, t1, rtol=0.01)
    np.testing.assert_allclose(maps["T2"] * 1e3, t2, rtol=0.01)
    np.testing.assert_allclose(maps["M0"] / 1e4, pd, rtol=0.01)
    np.testing.assert_allclose(maps["ADC"], adc, rtol=0.01)
    # A signal that rises faster than sin a has no T1: fluid gets the ceiling, short-T2 tissue none.
    frames["vfa"] = [vfa[0], 10 * vfa[0]]
    assert (kirby.fit_maps(frames, b1, protocol)["T1"] == [[[0, 0, 4.5]]]).all()


def test_a_par_header_is_read_by_column_and_another_version_is_refused(tmp_path):
    row = ["0"] * 49
    row[0], row[30], row[33], row[35], row[42], row[47] = "3", "28.24", "700", "60", "7", "-1.0"
    text = "# title\n.    Protocol name                      :   WIP DE_TSE1.5iso SENSE\n"
    path = tmp_path / "kirby999a_5_1.par"
    path.write_text(text + " ".join(row) + "\n")
    fields, table = kirby.par_table(path)
    assert fields["Protocol name"] == "WIP DE_TSE1.5iso SENSE"
    assert [table[k][0] for k in ("slice", "te", "b", "flip", "direction", "g_rl")] == [
        3, 28.24, 700, 60, 7, -1,
    ]  # fmt: skip
    assert kirby.find_scan(tmp_path, "a", "DE_TSE1.5iso") == path
    with pytest.raises(FileNotFoundError, match="0 scans"):
        kirby.find_scan(tmp_path, "a", "DTIHR2.2")
    path.write_text(text + " ".join(row[:41]) + "\n")
    with pytest.raises(ValueError, match=r"version 4\.2"):
        kirby.par_table(path)


def test_assumed_maps_are_the_library_values_weighted_by_proton_density():
    shares = {
        "white_matter": np.array([1.0, 0.5, 0.0, 0.0]),
        "cortical_grey": np.array([0.0, 0.5, 0.0, 0.0]),
        "csf": np.array([0.0, 0.0, 1.0, 0.0]),
    }
    maps = reference.assumed_maps(shares, np.array([1.0, 0.8, 0.3, 0.0]))
    # T1 832 / 1331 / 4300 ms and PD 0.77 / 0.86 / 1 at 3 T in the library's table.
    mixed = (0.77 + 0.86) / (0.77 / 832 + 0.86 / 1331)
    np.testing.assert_allclose(maps["T1"] * 1e3, [832, mixed, 4300, 0], rtol=1e-5)
    np.testing.assert_allclose(maps["M0"], [0.77, 0.815, 1.0, 0], rtol=1e-5)


def test_the_posterior_channels_follow_synthsegs_label_file():
    assert reference.LABELS == [
        0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26, 28, 41, 42, 43, 44, 46,
        47, 49, 50, 51, 52, 53, 54, 58, 60,
    ]  # fmt: skip


def test_a_written_person_keeps_place_and_units_and_needs_every_status(tmp_path):
    grid = volumes.axial_grid((10.0, -20.0, 30.0), (6, 5, 4), (2.0, 2.0, 3.0))
    plane = np.zeros((4, 5, 6), np.float32)
    plane[3, 4, 0] = 1.5  # top, front, left
    maps, status = dict.fromkeys(volumes.MAPS, plane), dict.fromkeys(volumes.MAPS, "assumption")
    volumes.write_person(tmp_path, "P", grid, maps, status, {"source": "synthetic"})
    volume, affine = read_nifti(tmp_path / "P_T1.nii")
    assert float(volume[0, 0, 4, 3]) == 1.5
    # RAS mm: LPS x and y change sign.
    np.testing.assert_allclose(affine[:3, 3] + affine[:3, :3] @ [2.5, 2, 1.5], [-10, 20, 30])
    record = json.loads((tmp_path / "P.json").read_text())
    assert record["status"]["ADC"] == "assumption" and record["units"]["T1"] == "s"
    with pytest.raises(ValueError, match="unknown status"):
        volumes.write_person(tmp_path, "P", grid, maps, status | {"T1": "guess"}, {})
    with pytest.raises(ValueError, match="a person needs"):
        volumes.write_person(tmp_path, "P", grid, {"T1": plane}, status, {})


def test_the_fitted_adc_is_a_third_of_the_tensor_s_trace_and_the_average_volume_is_left_out():
    directions = np.random.default_rng(0).normal(size=(12, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    tensor = np.diag([1.7e-3, 0.4e-3, 0.3e-3])
    signal = np.exp(-700 * np.einsum("ni,ij,nj->n", directions, tensor, directions))
    # b = 0 first, the scanner's own average (no direction, here deliberately wrong) last.
    stack = 1000 * np.concatenate([[1.0], signal, [0.9]])[:, None, None, None]
    stack = np.broadcast_to(stack, (14, 2, 3, 4)).astype(np.float32)
    bvals = np.array([0.0] + [700.0] * 13)
    bvecs = np.concatenate([np.zeros((1, 3)), directions, np.zeros((1, 3))]).T
    adc, b0 = fit_adc.mean_diffusivity(stack, bvals, bvecs)
    np.testing.assert_allclose(adc, np.full((2, 3, 4), 0.8e-3), rtol=1e-3)
    np.testing.assert_allclose(b0, 1000)
    with pytest.raises(ValueError, match="six directions"):
        fit_adc.mean_diffusivity(stack[:4], bvals[:4], bvecs[:, :4])
