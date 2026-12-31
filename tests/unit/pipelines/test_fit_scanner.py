"""A scanner with planted faults, played by the simulator's engine, is found again from its session file."""

from __future__ import annotations

import json
from dataclasses import replace

import h5py
import pytest
import torch
import yaml
from spectramr_io.scanner_errors import Motion
from spectramr_io.scanner_fields import HARMONICS, positions
from spectramr_io.scanner_twin import ScannerErrors

from spectramr.cli.app import main
from spectramr.config.schemas.data.scanner_twin import ScannerTwinPresetSchema
from spectramr.data.session_file import (
    ContrastScan,
    SessionFile,
    SessionRecord,
    write_session_file,
)
from spectramr.infrastructure.physics.differentiable_scan import Readouts
from spectramr.infrastructure.physics.scan_sequences import playable
from tests.unit.infrastructure.physics._small_scanner import FIELD_T, FOV, N, played, small_slice

SETTINGS = {
    "se": {"TR_ms": 500.0, "TE_ms": 30.0, "FA_deg": 90.0},
    "gre": {"TR_ms": 100.0, "TE_ms": 8.0, "FA_deg": 40.0},
}
FAMILY = {"se": "spin_echo", "gre": "gradient_echo"}
DELAY_US, SHIFT_MM = 5.0, 4.0
FIELD_HZ = {"x": 12.0, "xy": -8.0}


def session(folder, *, moves: bool = True, maps: bool = True):
    """The scans of ``SETTINGS`` by the simulator, with a field, a delay and one movement."""
    one = small_slice(1)
    x, y, z = positions((N, N), (N, N), one.fov_mm).float() / 100.0
    field = sum(hz * HARMONICS[name](x, y, z) for name, hz in FIELD_HZ.items())
    truth = replace(one, b0_hz=one.b0_hz + field)
    scans = {}
    for name, stated in SETTINGS.items():
        seq = playable(stated, matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=5.0).sequence
        reads = Readouts.of(seq, FIELD_T, FOV / N)
        shot = (reads.start / float(reads.timing["tr"])).round().long()
        late = torch.zeros(int(shot.max()) + 1, 3)
        late[int(shot[N // 2]) :, 0] = SHIFT_MM * moves
        motion = Motion(late.numpy(), torch.zeros_like(late).numpy())
        errors = ScannerErrors(motion=motion, gradient_delay_us=(DELAY_US, 0.0, 0.0))
        k = played(truth, seq, N, errors)[:, torch.argsort(reads.ky)][:, :, torch.argsort(reads.kx)]
        size = float(k.abs().max()) / 100  # above the error of so coarse an object grid
        gen = torch.Generator().manual_seed(len(scans))
        k = k + size * torch.complex(*(torch.randn(k.shape, generator=gen) for _ in range(2)))
        stated = {
            **stated,
            "family": FAMILY[name],
            "b_s_per_mm2": 0.0,
            "echo_train": 1.0,
            "voxel_mm": [FOV / N, FOV / N, 5.0],
            "field_t": FIELD_T,
            "noise_sd": size,
            "phase_encode_axis": -2.0,
        }
        scans[name] = ContrastScan(stated, kspace=k[None], mask=torch.ones(1, N, N))
    objects = {n: getattr(one, n)[None] for n in ("t1_ms", "t2_ms", "pd")} if maps else {}
    record = SessionRecord(
        "p1", "simulated", scans, coil_maps=one.coils[None], normalise_maps=False,
        object_maps=objects, scanner_errors={"b0_hz": one.b0_hz[None], "b1": one.b1[None]},
    )  # fmt: skip
    return write_session_file(folder / "session.h5", record)


def test_the_scanner_is_found_and_can_be_played_again(tmp_path, capsys):
    path, out = session(tmp_path), tmp_path / "out"
    command = ["fit-scanner", "-i", str(path), "-o", str(out), "--device", "cpu"]
    assert main([*command, "--motion-states", "2", "--fit", "b0", "gradient_delay", "motion"]) == 0
    said = capsys.readouterr().out
    assert "gradient_delay" in said and "se: sequence rebuilt from the settings: spin_echo" in said
    report = json.loads((out / "fit.json").read_text())
    assert report["misfit"]["before"] > 5.0 and report["misfit"]["after"] < 1.5
    preset = yaml.safe_load((out / "scanner.yaml").read_text())["fitted"]
    ScannerTwinPresetSchema.model_validate(preset | {"snr0": {"brain": 12.0}})
    assert preset["errors"]["gradient_delay_us"][0] == pytest.approx(DELAY_US, abs=0.6)
    # The preset plays the whole field: the one the file states and the planted change.
    one, (x, y, z) = small_slice(1), positions((N, N), (N, N), (FOV, FOV)).float() / 100.0
    planted = sum(hz * HARMONICS[name](x, y, z) for name, hz in FIELD_HZ.items())
    played_field = sum(hz * HARMONICS[n](x, y, z) for n, hz in preset["b0_harmonics"].items())
    tissue = one.pd > 0
    left = (played_field - one.b0_hz - planted)[tissue]
    assert left.square().mean().sqrt() < 0.2 * (one.b0_hz + planted)[tissue].square().mean().sqrt()
    assert 0 <= report["started_from"]["b0_hz_rms_not_in_preset"] < 1.0
    for name in SETTINGS:
        first, second = (r for r in report["estimates"]["motion"][name] if r["name"] == "x")
        assert second["value"] - first["value"] == pytest.approx(SHIFT_MM, abs=0.6)
        assert second["told"] and second["unit"] == "mm"
    with h5py.File(out / "corrected.h5") as f:
        images = f["se/image"][()]
    assert images.shape == (N, N)
    assert main(command) == 1  # what is there is not written over


def test_what_cannot_be_fitted_is_refused(tmp_path):
    from spectramr.pipelines.fit_scanner import fit_scanner

    cpu = torch.device("cpu")
    path = session(tmp_path)
    with pytest.raises(ValueError, match="no slice"):
        fit_scanner(path, tmp_path / "a", device=cpu, index=3)
    with pytest.raises(ValueError, match="t2w"):
        fit_scanner(path, tmp_path / "a", device=cpu, sequences={"t2w": path})
    (tmp_path / "bare").mkdir()
    with pytest.raises(ValueError, match="known object"):
        fit_scanner(session(tmp_path / "bare", maps=False), tmp_path / "a", device=cpu)


def _turned(path, folder):
    """The same session stored with its lines as columns."""
    file, turned = SessionFile(path), {}
    for name in file.names:
        stated = {**file.stated[name], "phase_encode_axis": -1.0}
        turned[name] = ContrastScan(
            stated, file.plane(f"contrasts/{name}/kspace", 0).mT[None], torch.ones(1, N, N)
        )
    maps = {n: file.plane(f"object/{n}", 0).mT[None] for n in ("t1_ms", "t2_ms", "pd")}
    fields = {n: file.plane(f"scanner_errors/{n}", 0).mT[None] for n in ("b0_hz", "b1")}
    record = SessionRecord(
        "p1", "simulated", turned, coil_maps=file.plane("coil_maps", 0).mT[None],
        normalise_maps=False, object_maps=maps, scanner_errors=fields,
    )  # fmt: skip
    folder.mkdir()
    return write_session_file(folder / "session.h5", record)


def test_a_scan_with_its_lines_along_columns_gives_the_same_scanner_named_by_the_file(tmp_path):
    from spectramr.pipelines.fit_scanner import fit_scanner

    rows = session(tmp_path)
    options = {
        "device": torch.device("cpu"), "shots": 2, "unknowns": ("b0", "gradient_delay", "motion"),
    }  # fmt: skip
    a = fit_scanner(rows, tmp_path / "a", **options)
    b = fit_scanner(_turned(rows, tmp_path / "turned"), tmp_path / "b", **options)
    assert (a["phase_encode_axis"], b["phase_encode_axis"]) == (-2, -1)

    def values(report, unknown, of):
        return {(r["index"], r["name"]): r["value"] for r in report["estimates"][unknown][of]}

    swap, mirrored = {"x": "y", "y": "x"}, ("x2-y2", "turn")
    for unknown, of in (("b0", "session"), ("gradient_delay", "session"), ("motion", "se")):
        first, second = values(a, unknown, of), values(b, unknown, of)
        expected = {
            (i, swap.get(n, n)): -v if n in mirrored else v for (i, n), v in first.items()
        }
        assert second == pytest.approx(expected, abs=0.02), unknown
    one, two = (yaml.safe_load((tmp_path / f / "scanner.yaml").read_text())["fitted"] for f in "ab")
    assert two["errors"]["gradient_delay_us"][:2] == pytest.approx(
        one["errors"]["gradient_delay_us"][1::-1], abs=0.01
    )
    assert two["b0_harmonics"]["y"] == pytest.approx(one["b0_harmonics"]["x"], abs=0.05)
    assert "phase_encode_axis: -1" in (tmp_path / "b" / "scanner.yaml").read_text()
    with h5py.File(tmp_path / "a" / "corrected.h5") as f, h5py.File(tmp_path / "b" / "corrected.h5") as g:
        left = abs(f["se/image"][()] - g["se/image"][()].T).max()
        assert left < 1e-2 * f["se/image"][()].max()


def test_options_that_would_be_ignored_are_refused(tmp_path):
    from spectramr.pipelines.fit_scanner import fit_scanner

    path = session(tmp_path)
    command = ["fit-scanner", "-i", str(path), "-o", str(tmp_path / "o"), "--device", "cpu"]
    with pytest.raises(SystemExit, match="--seed"):
        main([*command, "--seed", "3"])
    every = dict.fromkeys(SETTINGS, path)
    with pytest.raises(ValueError, match="dwell time"):
        fit_scanner(path, tmp_path / "o", device=torch.device("cpu"), sequences=every, dwell_us=10.0)
