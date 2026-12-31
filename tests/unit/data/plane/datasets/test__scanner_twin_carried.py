"""``data.scanner_twin.patient_field``: the off-resonance that goes with the patient. SIMULATED."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.patient_field", reason="needs a spectramr_io with that field")

from spectramr_io import functional_series, patient_twin
from spectramr_io.patient_susceptibility import patient_b0
from spectramr_io.patient_twin import PatientSpec
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_twin import ScannerCondition

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_body as body
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_carried import (
    breath_field,
    tissue_and_shim,
)
from spectramr.data.plane.datasets._scanner_twin_gas import GasFields
from spectramr.data.plane.datasets._scanner_twin_gridding import gridded
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane.datasets._scanner_twin_play import play_clean
from spectramr.data.plane.datasets._scanner_twin_series import without_errors
from spectramr.infrastructure.physics.fft_ops import ifft2c

N = 32
REST = (0.0, 0.0)
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
GRE = {
    "family": "gradient_echo",
    "tr_ms": 60,
    "te_ms": 12,
    "flip_deg": 20,
    "ideal_spoiling": True,
}
STEP = {"errors": {"motion": {"kind": "step", "translation_mm": 12.0, "rotation_deg": 0.0}}}
MT_GRE = {"tr_ms": 40, "te_ms": 8, "flip_deg": 8, "dummies": 60, "ideal_spoiling": False}
VOLUME = {"item": "volume", "volume": {"partitions": 4, "slice_mm": 4.0, "imaging": "closed_form"}}
MT = {
    "item": "saturation", "corrects": ["noise", "b0"],
    "saturation": {
        "scan": {"kind": "magnetisation_transfer", "offset_hz": 2000.0}, "solutes": [],
        "train": {"b1_ut": 5.0, "pulse_ms": 10.0}, "target": "series",
    },
}  # fmt: skip


def _item(value, patient="abdomen/healthy", row=None, device="cpu", preset=None, **over):
    anatomy = patient.split("/")[0]
    quiet = {"snr0": {anatomy: 1e7}, "acceleration": 1.0, "b0_hz_max": 40.0} | (preset or {})
    config = ScannerTwinConfigSchema(
        matrix=N, patients=[patient], protocols={"p": GRE | (row or {})},
        protocol_of={anatomy: ["p"]}, scanners={"a": quiet}, patient_field=value, **over,
    )  # fmt: skip
    scanner = TwinScanner.for_item(config, serves_kspace=False)
    scanner.device = torch.device(device)
    return item_kind(config.item).build(
        scanner, protocol="p", patient_class=patient, preset="a", patient_seed=3, item_seed=5,
        coil_seed=1,
    )  # fmt: skip


def _apart(a, b, key="input"):
    a, b = a[key] * a["scale"], b[key] * b["scale"]
    return float((a - b).abs().square().sum().sqrt() / b.abs().square().sum().sqrt())


def _frames(item, some):
    return {k: item[k][some] if item[k].ndim else item[k] for k in ("input", "target", "scale")}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("more", [{}, VOLUME, {"phase_encode_axis": -1}], ids=["scan", "volume", "columns"])  # fmt: skip
def test_a_still_patient_is_scanned_as_before_and_a_moving_one_is_not(more, device):
    given = {"susceptibility": True, "device": device, "row": {"dummies": 200}, **more}
    fixed, tissue = (_item(v, **given) for v in (None, "tissue"))
    assert _apart(tissue, fixed) < 1e-4
    fixed, off, tissue = (_item(v, preset=STEP, **given) for v in (None, "off", "tissue"))
    assert torch.equal(off["input"], fixed["input"])
    assert _apart(tissue, fixed) > 5e-3 and _apart(tissue, fixed, "target") < 1e-4


def test_an_ideal_target_has_no_field_and_a_corrected_one_neither():
    ideal = {"susceptibility": True, "preset": {"target_scanner": "ideal"}}
    fixed, tissue = (_item(v, **ideal) for v in (None, "tissue"))
    assert _apart(tissue, fixed, "target") < 1e-5
    fixed, tissue = (
        _item(v, "brain/healthy", MT_GRE, susceptibility=True, **MT) for v in (None, "tissue")
    )
    assert _apart(tissue, fixed, "target") < 1e-4 and _apart(tissue, fixed) < 1e-4
    torch.testing.assert_close(tissue["b0_hz"], fixed["b0_hz"], atol=1e-3, rtol=1e-4)
    assert fixed["b0_hz"].abs().max() > 5


def test_the_true_field_holds_what_the_patient_makes():
    given = {"susceptibility": True, "corrects": ["noise", "b0", "b1"]}
    given["preset"] = {"target_scanner": "ideal"}
    fixed, tissue = (_item(v, **given) for v in (None, "tissue"))
    torch.testing.assert_close(tissue["error_b0_hz"], fixed["error_b0_hz"], atol=1e-2, rtol=1e-4)


def test_a_phase_of_the_breath_has_its_own_field_under_the_shim_of_rest(monkeypatch):
    seen, real = [], body.breath_field

    def spy(config, spec, grid, b0=None):
        give = real(config, spec, grid, b0)

        def told(moved, phase):
            seen.append((give(moved, phase), spec, phase, grid))
            return seen[-1][0]

        return told

    monkeypatch.setattr(body, "breath_field", spy)
    breath = {"physiology": {"levels": 2, "heartbeat": False}, "susceptibility": True}
    fixed, tissue = (_item(v, **breath) for v in (None, "tissue"))
    assert _apart(tissue, fixed) > 1e-3
    out, spec, phase, grid = seen[-1]
    assert phase != REST and seen[0][0].b0_hz is None
    whole = patient_b0(spec, shim=2, phase=phase, shim_phase=REST, **grid)
    shim = patient_b0(spec, shim=2, parts=True, **grid)[1]
    torch.testing.assert_close(out.b0_hz, (whole - shim).to(out.b0_hz), atol=1e-2, rtol=1e-3)


@pytest.mark.parametrize("seed", [3, 4])
def test_a_beat_does_not_change_the_field(seed):
    grid = {"matrix": N, "fov_mm": 380.0, "field_t": 1.5, "shim_phase": REST}
    of = lambda *phase: patient_b0(PatientSpec("heart", "healthy", seed), phase=phase, **grid)  # noqa: E731
    assert torch.equal(of(0.5, 1.0), of(0.5, 0.0)) and not torch.equal(of(0.5, 0.0), of(0.0, 0.0))


def test_the_phase_of_two_echoes_is_that_of_a_field_moved_by_hand():
    """A patient 24 mm away: the phase that 4 ms add, with the field moved and left, is -2 pi 4 ms times
    the tissue's field shifted by hand less that field where it was."""
    n, pixels, echoes = 64, 4, (5, 9)
    rows = {f"e{te}": GRE | {"te_ms": te} for te in echoes}

    def field_seen(value):
        config = ScannerTwinConfigSchema(
            matrix=n, fov_mm={"abdomen": 384.0}, patients=["abdomen/healthy"], protocols=rows,
            protocol_of={"abdomen": list(rows)}, susceptibility=True, patient_field=value,
            scanners={"a": {"snr0": {"abdomen": 1e7}, "b0_hz_max": 0.0}},
        )  # fmt: skip
        twin = TwinScanner.for_item(config, serves_kspace=False)
        maps = twin.render("abdomen/healthy", 3)
        condition = twin.condition(torch.Generator().manual_seed(0), maps, "a", "abdomen", 1)
        seen, by = body.prepared(config, config.protocols["e5"], maps, condition)
        images = []
        for name in rows:
            code = twin.encoded("abdomen", name, maps.slice_mm, n)[1]
            many = excitations(code.sequence)
            there = np.tile([[pixels * 6.0, 0.0, 0.0]], (many, 1))
            away = ScannerErrors(motion=Motion(there, np.zeros((many, 3))))
            signal = play_clean(code, seen, replace(by.scanner, errors=away), n, 0.0, {}).signal
            images.append(ifft2c(gridded(signal, code, n, n, (384.0, 384.0))[0]))
        turn = (images[0].conj() * images[1]).sum(0)
        return maps, -turn.angle() / (2 * math.pi * 1e-3 * (echoes[1] - echoes[0]))

    (maps, left), (_, moved) = field_seen("off"), field_seen("tissue")

    def pool(x):
        return torch.nn.functional.avg_pool2d(x[None], 2)[0]

    grid = {"matrix": n, "fov_mm": 384.0, "field_t": 3.0, "parts": True}
    tissue = pool(patient_b0(PatientSpec("abdomen", "healthy", 3), **grid)[0])
    by_hand = tissue.roll(pixels, -1) - tissue
    liver = pool((maps.labels == maps.label_names.index("liver")).float())
    core = -torch.nn.functional.max_pool2d(-liver[None], 5, 1, 2)[0]
    inside = core.roll(pixels, -1) > 0.999
    assert inside.sum() > 50
    want, found = by_hand[inside], (moved - left)[inside]
    assert want.square().mean().sqrt() > 10  # Hz
    assert (found - want).square().mean() < 0.25**2 * want.square().mean()


CINE = {
    "item": "cine", "cine": {"frames": 6}, "physiology": {"heartbeat": True, "levels": 2},
    "susceptibility": True, "field_t": 1.5,
}  # fmt: skip
BALANCED = {"family": "balanced_ssfp", "tr_ms": 4.0, "te_ms": None, "flip_deg": 45, "dwell_us": 4.0,
            "pulse_ms": 0.6, "dummies": 0, "ideal_spoiling": False}  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("inflow", [False, True])
def test_every_state_of_a_breathing_cine_has_the_field_of_its_breath(monkeypatch, inflow, device):
    """Second route: the scanner itself given the whole field of the breath, one breath at a time."""
    more = CINE | {"cine": {"frames": 6, "inflow": inflow}, "heart_function": {"heart/healthy": {}}}
    given = {"patient": "heart/healthy", "row": BALANCED, "device": device, **more}
    tissue, off = _item("tissue", **given), _item(None, **given)
    assert torch.equal(off["input"], _item("off", **given)["input"])
    out = tissue["frame_breath"] == 1.0
    assert out.any() and not out.all()
    assert _apart(_frames(tissue, ~out), _frames(off, ~out), "target") < 1e-3
    assert _apart(_frames(tissue, out), _frames(off, out), "target") > 1e-2
    real = GasFields.of

    def breathed_out(self, maps, volume=None, offset_mm=0.0, *, shim=2, parts=False, b0=None):
        spec, grid = body.spec_of(maps, healthy=True)
        return real(self, maps, shim=shim) - patient_b0(spec, **grid) + patient_b0(
            spec, phase=(1.0, 0.0), shim_phase=REST, **grid)  # fmt: skip

    monkeypatch.setattr(GasFields, "of", breathed_out)
    whole = _item(None, **given)
    assert _apart(_frames(tissue, out), _frames(whole, out), "target") < 2e-3


def test_a_cine_that_holds_its_breath_is_scanned_as_before():
    still = CINE | {"physiology": {"heartbeat": True, "breathing": False, "levels": 2}}
    off, tissue = (_item(v, "heart/healthy", BALANCED, **still) for v in (None, "tissue"))
    assert _apart(tissue, off) < 1e-3 and _apart(tissue, off, "target") < 1e-3


@pytest.mark.parametrize(
    "value, field", [(None, "head"), ("off", "scanner"), ("tissue", "scanner")]
)
def test_a_series_hands_over_who_holds_the_field(monkeypatch, value, field):
    calls, real = [], functional_series.functional_series

    def spy(maps, scanner, *a, **kw):
        calls.append((maps, scanner, kw["field"]))
        return real(maps, scanner, *a, **kw)

    monkeypatch.setattr(functional_series, "functional_series", spy)
    epi = {"family": "echo_planar", "tr_ms": 2000, "te_ms": 30, "flip_deg": 77, "dwell_us": 8.0,
           "ideal_spoiling": False}  # fmt: skip
    run = {"volumes": 12, "paradigm": {"kind": "blocks", "on_s": 8.0, "off_s": 8.0}, "slices": 2}
    item = _item(
        value,
        "brain/healthy",
        epi,
        item="series",
        corrects=["b0"],
        functional=run,
        susceptibility=True,
    )
    (maps, seen, used), (bare, ideal, _) = calls
    assert used == field and ideal.b0_hz == 0.0
    assert all(m.b0_hz is None for m in bare)
    assert item["b0_hz"].abs().max() > 5
    assert seen.b0_hz.any()
    if value == "tissue":
        assert all(m.b0_hz.abs().max() > 1 for m in maps)
    else:
        assert all(m.b0_hz is None for m in maps)


def test_a_breath_gives_the_tissue_of_its_phase_and_no_shim():
    spec, grid = (
        PatientSpec("abdomen", "healthy", 3),
        {"matrix": N, "fov_mm": 380.0, "field_t": 3.0},
    )
    config = ScannerTwinConfigSchema(
        patient_field="tissue", patients=["abdomen/healthy"], protocols={"p": GRE},
        protocol_of={"abdomen": ["p"]}, scanners={"a": {"snr0": {"abdomen": 20.0}}}, susceptibility=True,
    )  # fmt: skip
    moved = patient_twin.render_patient(spec, phase=(0.5, 0.0), **grid)
    got = breath_field(config, spec, grid)(moved, (0.5, 0.0))
    tissue, _ = tissue_and_shim(spec, config.susceptibility_shim, (0.5, 0.0), **grid)
    assert torch.equal(torch.as_tensor(got.b0_hz), torch.as_tensor(tissue))


@pytest.mark.parametrize("named", [["b0"], ["noise"]])
def test_a_corrected_target_loses_the_field_of_the_tissue_with_that_of_the_scanner(named):
    spec = PatientSpec("abdomen", "healthy", 3)
    maps = patient_twin.render_patient(spec, matrix=N, fov_mm=380.0, field_t=3.0)
    maps = replace(maps, b0_hz=torch.full_like(maps.pd, 30.0))
    scanner = ScannerCondition(3.0, coil_seed=0, b0_hz=torch.full_like(maps.pd, 20.0))
    bare, ideal = without_errors(maps, scanner, named)
    kept = "b0" not in named
    assert (bare.b0_hz is not None) == kept
    assert bool(torch.as_tensor(ideal.b0_hz).any()) == kept
