"""``phase_encode_axis: -1`` against the library playing a sequence whose x and y gradients are
exchanged, with nothing renamed. SIMULATED."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.sequence_encoding", reason="needs a spectramr_io with sequences")

from spectramr_io import scanner_twin as library
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.sequence_encoding import encode, played_kspace
from spectramr_io.sequence_library import write_sequence

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_lines import (
    exchanged_maps,
    exchanged_scanner,
    sampled_lines,
)
from spectramr.data.plane.datasets._scanner_twin_reception import acquired_support

N, FOV = 32, 224.0
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
QUIET = {"snr0": {"brain": 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0}
SEEDS = {"patient_seed": 3, "item_seed": 5, "coil_seed": 1, "patient_class": "brain/tumour"}
FIELDS = {"b0_hz_max": 150.0, "b1_range": [0.8, 0.9], "b1_shading": 0.1}


def _twin(axis: int, **preset: Any) -> TwinScanner:
    config = {
        "matrix": N, "patients": ["brain/tumour"], "protocols": {"t1w": {"tr_ms": 3000, "te_ms": 20}},
        "protocol_of": {"brain": ["t1w"]}, "scanners": {"a": QUIET | preset},
        "phase_encode_axis": axis,
    }  # fmt: skip
    return TwinScanner(ScannerTwinConfigSchema.model_validate(config), serves_kspace=True)


def _item(axis: int, **preset: Any) -> dict[str, Any]:
    return _twin(axis, **preset).build("t1w", preset="a", **SEEDS)


def _gradients_exchanged(text: str) -> str:
    """The sequence with its x and y gradients exchanged, and the signature that no longer holds
    left out."""
    out, section = [], ""
    for line in text.split("[SIGNATURE]")[0].splitlines():
        if line.startswith("["):
            section = line
        elif section == "[BLOCKS]" and (row := line.split()) and row[0].isdigit():
            row[3], row[4] = row[4], row[3]
            line = " ".join(row)
        out.append(line)
    return "\n".join(out)


def _play(text: str, maps: Any, scanner: Any) -> torch.Tensor:
    code = encode(text)
    out = library.play(
        code.sequence, maps, scanner, matrix=(N, N), noise_seed=None, min_amplitude=0.01
    )
    kspace, sampled = played_kspace(out.signal, code, (N, N), (FOV, FOV))
    assert sampled.all()
    return kspace


def _errors(text: str) -> ScannerErrors:
    n = excitations(encode(text).sequence)
    move, turn = np.zeros((n, 3)), np.zeros((n, 3))
    move[n // 2 :, :2], turn[n // 2 :, 2] = (4.0, -9.0), 5.0
    return ScannerErrors(
        gradient_delay_us=(3.0, -5.0, 1.0), eddy=((0.01, 2.0),), motion=Motion(move, turn)
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", ["spin_echo", "gradient_echo"])
@pytest.mark.parametrize("effects", ["fields", "errors", "concomitant"])
def test_it_is_the_scan_with_the_two_gradients_exchanged(family, effects, device):
    twin = _twin(-1, **FIELDS)
    twin.device = torch.device(device)
    maps = twin.render("brain/tumour", 3, None, "a")
    scanner = twin.condition(generator_from_seed(5), maps, "a", "brain", 1).scanner
    assert scanner.coil_seed is None and scanner.b0_hz.std() > 0
    # Coherences that outlive a short TR are cut off in the order the engine meets them.
    kind = {
        "gradient_echo": {"flip_deg": 40, "tr_ms": 100},
        "spin_echo": {"dwell_us": 20.0, "tr_ms": 3000},
    }[family]
    text = write_sequence(family, matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=5.0, te_ms=20, **kind)
    if effects == "errors":
        scanner = replace(scanner, errors=_errors(text))
    if effects == "concomitant":  # a magnet across the bore, at a field where it shows
        maps = replace(maps, field_t=0.05)
        scanner = replace(scanner, field_t=0.05, b0_axis="x", concomitant=True)
    want = _play(_gradients_exchanged(text), maps, scanner)
    got = _play(text, exchanged_maps(maps), exchanged_scanner(scanner)).mT
    plain = _play(text, maps, scanner)
    assert (got - want).norm() < 1e-5 * want.norm()
    # Not the default scan, and not its label turned.
    assert (plain - want).norm() > 1e-2 * want.norm() < (plain.mT - want).norm()


def test_turning_the_patient_alone_leaves_out_what_belongs_to_the_scanner():
    """The same scan only while the scanner has no direction of its own: with coil maps, B0 and B1
    drawn over its bore, the turned patient lies in other fields."""
    for preset, same in ((QUIET, True), (FIELDS, False)):
        twin = _twin(-1, **preset)
        maps = twin.render("brain/tumour", 3, None, "a")
        scanner = twin.condition(generator_from_seed(5), maps, "a", "brain", 1).scanner
        if same:
            scanner = replace(scanner, coil_maps=torch.ones_like(scanner.coil_maps) / 2)
        _, seq = twin.full_sequence("brain", "t1w", maps.slice_mm)
        whole = library.scan(seq, exchanged_maps(maps), exchanged_scanner(scanner), noise_seed=None)
        patient = library.scan(seq, exchanged_maps(maps), scanner, noise_seed=None)
        gap = (whole.kspace - patient.kspace).norm() / whole.kspace.norm()
        assert gap < 1e-6 if same else gap > 0.05


def test_the_item_steps_its_lines_along_x_and_shows_the_same_upright_patient():
    noisy = {"snr0": {"brain": 20.0}, "acceleration": 2.0, "coils": {"kind": "seeded"}}
    rows, columns = (_item(axis, **noisy) for axis in (-2, -1))
    assert columns["mask"].shape == rows["mask"].shape == (1, N, N)
    torch.testing.assert_close(columns["mask"], rows["mask"].mT)
    assert (columns["mask"][0] == columns["mask"][0, :1]).all()
    assert not (columns["mask"][0] == columns["mask"][0, :, :1]).all()
    outside = ~columns["mask"].bool().expand_as(columns["measured_kspace"])
    assert (columns["measured_kspace"][outside] == 0).all()
    # Means over a pixel's cells instead of values at its centre.
    gap = columns["sensitivity_complex"] - rows["sensitivity_complex"]
    assert gap.abs().max() < 3e-3
    assert torch.equal(columns["lesion_mask"], rows["lesion_mask"])
    assert all(v.is_contiguous() for v in columns.values() if isinstance(v, torch.Tensor))


def test_equispaced_lines_are_those_of_a_measured_scan():
    preset = {"acceleration": 2.0, "center_fraction": 0.094, "line_pattern": "equispaced"}
    row = _twin(-2, **preset).config.scanners["a"]
    lines = sampled_lines(row, acquired_support(256, None), 1)
    assert lines == sampled_lines(row, acquired_support(256, None), 2)
    assert lines == sorted({*range(0, 256, 2), *range(116, 140)})
    # The mask of an M4Raw file, of which 195 lines were acquired.
    kept = sampled_lines(row, acquired_support(256, 195), 1)
    assert len(kept) == 110 and kept == [i for i in lines if 30 <= i <= 224]
    item = _item(-1, **preset)
    assert item["mask"][0, 0, ::2].all() and not item["mask"][0, 0, 1:12:2].any()


def test_only_the_shift_of_fat_tells_the_two_targets_of_uniform_fields_apart(monkeypatch):
    def gap() -> float:
        a, b = (i["target"] * i["scale"] for i in (_item(-2), _item(-1)))
        return float((a - b).norm() / a.norm())

    assert gap() > 0.1  # at 3 T fat moves along x in one, along y in the other
    render = TwinScanner.render

    def on_resonance(*a: Any, **k: Any) -> Any:
        maps = render(*a, **k)
        return replace(maps, ppm=torch.zeros_like(maps.ppm))

    monkeypatch.setattr(TwinScanner, "render", on_resonance)
    assert gap() < 0.01


def test_played_scans_turn_the_drawn_errors_with_the_gradients():
    errors = {"motion": {"kind": "step", "translation_mm": 6.0}, "gradient_delay_us": [4, 0, 0]}
    rows, columns = (_item(axis, errors=errors) for axis in (-2, -1))
    assert (rows["measured_kspace"] - columns["measured_kspace"]).abs().max() > 1e-3
    target = columns["target"]
    assert (columns["input"] - target).norm() > 0.01 * target.norm()


@pytest.mark.parametrize("scanner", ["seeded", "through_plane", "nonlinear"])
def test_what_would_not_keep_its_place_is_refused(scanner):
    from spectramr_io.scanner_gradients import GradientNonlinearity

    turned = ScannerErrors(motion=Motion(np.zeros((2, 3)), np.ones((2, 3))))
    bent = ScannerErrors(gradient_nonlinearity=GradientNonlinearity({}, {}, {}))
    given: dict[str, dict[str, Any]] = {
        "seeded": {"coil_seed": 1},
        "through_plane": {"coil_seed": None, "errors": turned},
        "nonlinear": {"coil_seed": None, "errors": bent},
    }
    with pytest.raises(ValueError, match=r"pass coil_maps|about z only|gradient_nonlinearity"):
        exchanged_scanner(library.ScannerCondition(3.0, **given[scanner]))
