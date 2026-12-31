"""The simulated replay of a scan, on a scan that is itself simulated."""

from __future__ import annotations

import json

import pytest
import torch

from spectramr.data.measured_scan import read_measured_scan
from spectramr.data.scan_replay import ScannerOptions, compare, patient_maps, phantom_maps, simulate
from tests.fixtures.scan_folder import numbered, play_disc, sequence_text, write_folder

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    folder = tmp_path_factory.mktemp("scan")
    text = sequence_text()
    maps = phantom_maps("disc", read_measured_scan(write_folder(folder, numbered(), text)), CPU)
    return read_measured_scan(write_folder(folder / "disc", 3.0 * play_disc(text, maps), text))


def test_a_scan_of_the_same_object_is_reproduced_up_to_gain_and_noise(scan):
    played = simulate(scan, phantom_maps("disc", scan, CPU), ScannerOptions(), noise_seed=1)
    arrays, numbers = compare(scan, played.signal)
    assert numbers["readouts"] == numbers["samples_per_readout"] == 8
    clean = simulate(scan, phantom_maps("disc", scan, CPU), ScannerOptions(), None)
    same, exact = compare(scan, clean.signal)
    top = float(same["measured_kspace"].abs().max())
    assert torch.allclose(same["simulated_kspace"], same["measured_kspace"], atol=1e-4 * top)
    assert exact["gain"] == pytest.approx(3.0, rel=1e-4)
    assert exact["kspace_magnitude_difference"] < 1e-4 < numbers["kspace_magnitude_difference"]
    assert exact["measured"]["peak_offset_grid_steps_yx"] == [[0, 0]]
    assert arrays["measured_image"].shape == arrays["simulated_image"].shape == (1, 8, 8)


def test_an_echo_shifted_along_the_readout_is_seen(scan):
    moved = scan.signal.reshape(1, 8, 8).roll(2, dims=2).reshape(1, -1)
    _, numbers = compare(scan, moved)
    assert numbers["simulated"]["peak_offset_grid_steps_yx"] == [[0, 2]]


def test_another_number_of_samples_raises(scan):
    with pytest.raises(ValueError, match="simulated"):
        compare(scan, scan.signal[:, :-1])


def test_the_phantom_is_placed_in_mm(scan, tmp_path):
    row = {"center_mm": [50, 0], "radius_mm": 30, "t1_ms": 100, "t2_ms": 50, "pd": 0.5}
    path = tmp_path / "discs.json"
    path.write_text(json.dumps([row]))
    maps = phantom_maps(str(path), scan, CPU)
    inside = maps.pd > 0
    y, x = (v.float().mean() for v in torch.where(inside))
    # 12.5 mm per cell; the isocentre is the middle of voxel 4, between cells 8 and 9.
    assert (float(y), float(x)) == pytest.approx((8.5 + 50 / 12.5, 8.5))
    assert set(maps.t2_ms.unique().tolist()) == {0.0, 50.0} and maps.fov_mm == (200.0, 200.0)
    del row["pd"]
    path.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="needs center_mm"):
        phantom_maps(str(path), scan, CPU)
    with pytest.raises(ValueError, match="no phantom 'cube'"):
        phantom_maps("cube", scan, CPU)


def test_a_patient_is_rendered_at_the_field_of_the_scan(scan):
    maps = patient_maps("brain", "healthy", 1, scan, CPU)
    assert maps.field_t == scan.field_t and maps.slice_mm == scan.slab_mm
    assert maps.pd.shape == (16, 16)


def test_an_option_that_is_on_is_not_listed_as_left_out(scan):
    assert len(ScannerOptions().left_out()) == 2
    on = ScannerOptions(b0_axis="x", concomitant=True, slice_profile="small_tip")
    assert on.left_out() == []
    maps = phantom_maps("disc", scan, CPU)
    plain = simulate(scan, maps, ScannerOptions(), None).signal
    assert not torch.allclose(simulate(scan, maps, on, None).signal, plain, rtol=1e-3)
