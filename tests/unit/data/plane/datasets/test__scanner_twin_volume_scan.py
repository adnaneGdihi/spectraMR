"""What reaches the scan of a slab: errors, converter, artefacts, motion and gas. SIMULATED data."""

from types import SimpleNamespace
from typing import cast

import pytest
import torch

pytest.importorskip(
    "spectramr_io.scanner_lines", reason="needs a spectramr_io with errors in scan_volume"
)

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_volume_scan as slab
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane.datasets._scanner_twin_volume import VolumeScanner
from spectramr.infrastructure.physics.epg import simulate_full_epg_fse

N, NZ = 32, 8
GRE = {
    "family": "gradient_echo",
    "tr_ms": 10,
    "te_ms": 4.6,
    "flip_deg": 15,
    "ideal_spoiling": True,
}
STEP = {"kind": "step", "translation_mm": 4.0, "rotation_deg": 4.0}
BEND = {"x": {"x3-3xy2": 6.0}, "z": {"z3": 6.0}, "radius_mm": 100.0}


def _config(patient="brain/healthy", protocol=None, imaging="closed_form", over=None, **preset):
    anatomy = patient.split("/")[0]
    quiet = {"snr0": {anatomy: 1e7}, "acceleration": 1.0, "b0_hz_max": 0.0}
    return ScannerTwinConfigSchema(
        matrix=N, fov_mm={anatomy: 224.0 if anatomy == "brain" else 400.0}, item="volume",
        volume={"partitions": NZ, "slice_mm": 4.0, "imaging": imaging},
        patients=[patient], protocols={"g": GRE | (protocol or {})},
        protocol_of={anatomy: ["g"]}, scanners={"a": quiet | preset}, **(over or {}),
    )  # fmt: skip


def _item(*args, **kw):
    config = _config(*args, **kw)
    return item_kind("volume").build(
        TwinScanner.for_item(config, serves_kspace=False), protocol="g",
        patient_class=config.patients[0], preset="a", patient_seed=3, item_seed=5, coil_seed=1,
    )  # fmt: skip


def _raw(item, key):
    return item[key] * item["scale"]


@pytest.fixture(scope="module")
def plain():
    return _item()


@pytest.mark.parametrize(
    "preset, least",
    [
        ({"errors": {"gradient_delay_us": [8.0, -5.0, 6.0]}}, 0.01),
        ({"errors": {"eddy": [[0.05, 5.0]]}}, 0.01),
        ({"errors": {"motion": STEP}}, 0.02),
        ({"errors": {"motion": STEP | {"through_plane": True}}}, 0.02),
        ({"errors": {"gradient_nonlinearity": BEND}}, 0.01),
        ({"digitiser": {"bits": 6, "fill": 0.8, "oversampling": 1}}, 0.001),
        ({"artefacts": {"spike": 1.0}}, 0.001),
        ({"artefacts": {"emi": 1.0}}, 0.001),
    ],
)
def test_an_error_is_in_the_input_and_not_in_the_target(plain, preset, least):
    item = _item(**preset)
    change = _raw(item, "input") - _raw(plain, "input")
    assert change.norm() > least * _raw(plain, "input").norm()
    torch.testing.assert_close(_raw(item, "target"), _raw(plain, "target"), atol=1e-6, rtol=1e-5)


def test_through_plane_motion_is_another_motion():
    flat, through = (
        _item(errors={"motion": STEP | {"through_plane": on}})["input"] for on in (False, True)
    )
    assert (flat - through).norm() > 0.02 * flat.norm()


def test_a_field_that_the_scanner_has_is_in_both():
    low = {"field_t": 0.05, "offset_mm": 60.0, "snr0_field_t": 0.05}
    plain, bent = _item(**low), _item(**low, concomitant=True)
    for key in ("input", "target"):
        assert (_raw(bent, key) - _raw(plain, key)).norm() > 0.005 * _raw(plain, key).norm(), key
    torch.testing.assert_close(bent["input"], bent["target"], atol=2e-3, rtol=2e-3)


def test_fat_suppression_is_in_both():
    plain, dark = _item("abdomen/healthy"), _item("abdomen/healthy", {"fat_suppression": 1.0})
    for key in ("input", "target"):
        assert _raw(dark, key).sum() < 0.98 * _raw(plain, key).sum()


def test_a_breathing_patient_blurs_the_input_alone():
    # The 256 repetitions after the dummies last more than one breath.
    row = {"tr_ms": 40, "dummies": 400}
    still = _item("abdomen/healthy", row)
    moving = _item("abdomen/healthy", row, over={"physiology": {"levels": 2, "heartbeat": False}})
    assert (_raw(moving, "input") - _raw(still, "input")).norm() > 0.02 * _raw(
        still, "input"
    ).norm()
    assert torch.equal(_raw(moving, "target") > 0, _raw(still, "target") > 0)
    torch.testing.assert_close(_raw(moving, "target"), _raw(still, "target"), atol=1e-6, rtol=1e-5)


def test_the_gas_of_a_trunk_reaches_its_layers():
    config = _config("abdomen/healthy", over={"susceptibility": True})
    scanner = TwinScanner.for_item(config, serves_kspace=False)
    layers = cast(VolumeScanner, scanner).volume("abdomen/healthy", 3, None, "a")
    condition = scanner.condition(
        torch.Generator().manual_seed(0), layers[NZ // 2], "a", "abdomen", 1
    )
    field = condition.scanner.b0_hz
    assert field.shape == (NZ, *layers[0].pd.shape[-2:])
    assert (field[0] - field[-1]).abs().max() > 1.0


@pytest.mark.parametrize("motion", [None, STEP])
def test_the_engine_gives_the_closed_form_at_a_long_tr(motion):
    errors = {} if motion is None else {"errors": {"motion": motion}}
    row = {"tr_ms": 20000, "ideal_spoiling": False}
    closed = _item(protocol=row, **errors)
    engine = _item(protocol=row | {"min_amplitude": 1e-5}, imaging="engine", **errors)
    for key in ("input", "target"):
        difference = _raw(closed, key) - _raw(engine, key)
        assert difference.norm() < 2e-3 * _raw(engine, key).norm(), key


def test_a_clean_scan_is_imaged_once(monkeypatch):
    """The noise is added to the clean signal; only an error needs a second scan."""
    module, calls = slab.part("t", "scanner_closed", ("scan_volume",)), []
    scan = module.scan_volume

    def counted(*args, **kw):
        calls.append(kw.get("lines"))
        return scan(*args, **kw)

    monkeypatch.setattr(module, "scan_volume", counted)
    _item(acceleration=4.0)
    assert calls == [None]
    _item(acceleration=4.0, errors={"motion": STEP})
    assert calls[1] is None and 0 < len(calls[2]) < NZ * N


def test_the_provenance_names_the_imaging_and_its_tolerance():
    closed = TwinScanner.for_item(_config(), serves_kspace=False).stamp("g")
    assert closed["imaging"] == "closed_form" and closed["ideal_spoiling"] is True
    assert 0 < closed["error_tolerance"] < 1e-2
    played = _config(protocol={"ideal_spoiling": False}, imaging="engine")
    engine = TwinScanner.for_item(played, serves_kspace=False).stamp("g")
    assert engine["min_amplitude"] == 1e-3 and "error_tolerance" not in engine


FSE = {
    "family": "fast_spin_echo",
    "tr_ms": 3000,
    "te_ms": 40,
    "echo_train": 8,
    "echo_spacing_ms": 10,
    "dummies": 4,
    "ideal_spoiling": True,
}


def _train_item(preset=None, imaging="closed_form", row=None, over=None):
    config = ScannerTwinConfigSchema(
        matrix=N, fov_mm={"brain": 224.0}, item="volume",
        volume={"partitions": NZ, "slice_mm": 4.0, "imaging": imaging}, patients=["brain/healthy"],
        protocols={"g": FSE | (row or {})}, protocol_of={"brain": ["g"]},
        scanners={"a": {"snr0": {"brain": 1e7}, "acceleration": 3.0, "b0_hz_max": 0.0} | (preset or {})},
        **(over or {}),
    )  # fmt: skip
    return item_kind("volume").build(
        TwinScanner.for_item(config, serves_kspace=False), protocol="g",
        patient_class="brain/healthy", preset="a", patient_seed=3, item_seed=5, coil_seed=1,
    )  # fmt: skip


def test_the_lines_of_a_train_that_are_imaged_again_are_those_of_the_mask(monkeypatch):
    """A second scan of the picked lines of a patient who holds still changes nothing."""
    plain = _train_item()

    def holds_still(config, anatomy, protocol, layers, seed, *, redraw, **_):
        return lambda image, seq, scanner, **kw: image(seq, layers, scanner, noise_seed=None, **kw)

    monkeypatch.setattr(slab, "moving_volume", holds_still)
    torch.testing.assert_close(_train_item()["input"], plain["input"], atol=1e-5, rtol=1e-5)


def test_the_engine_gives_the_closed_form_of_a_train_with_artefacts():
    row, spike = {"tr_ms": 8000}, {"artefacts": {"spike": 1.0}}
    closed = _train_item(spike, row=row)
    engine = _train_item(spike, "engine", row | {"ideal_spoiling": False})
    for key in ("input", "target"):
        difference = _raw(closed, key) - _raw(engine, key)
        assert difference.norm() < 1e-2 * _raw(engine, key).norm(), key


@pytest.mark.parametrize(
    "preset", [{"errors": {"gradient_nonlinearity": BEND}}, {"concomitant": True}]
)
def test_the_closed_form_of_a_train_refuses_nonlinear_and_concomitant_fields(preset):
    with pytest.raises(ValueError, match="closed form of a 3-D fast spin echo"):
        _train_item(preset)


@pytest.mark.parametrize(
    "errors",
    [{"motion": STEP}, {"eddy": [[0.05, 5.0]]}, {"gradient_delay_us": [6.0, 4.0, 0.0]}],
    ids=lambda e: next(iter(e)),
)
def test_a_train_has_the_errors_of_the_scanner_in_its_input_alone(errors):
    row = {"tr_ms": 8000}
    still, wrong = _train_item(row=row), _train_item({"errors": errors}, row=row)
    torch.testing.assert_close(_raw(wrong, "target"), _raw(still, "target"), atol=1e-6, rtol=1e-5)
    change = _raw(wrong, "input") - _raw(still, "input")
    assert change.norm() > 5e-3 * _raw(still, "input").norm()
    engine = _train_item({"errors": errors}, "engine", row | {"ideal_spoiling": False})
    gap = _raw(wrong, "input") - _raw(engine, "input")
    assert gap.norm() < 0.35 * change.norm()


def test_the_engine_plays_a_train_of_a_moving_head():
    still = _train_item(imaging="engine", row={"ideal_spoiling": False, "tr_ms": 8000})
    moved = _train_item(
        {"errors": {"motion": STEP}}, "engine", {"ideal_spoiling": False, "tr_ms": 8000}
    )
    assert (_raw(moved, "input") - _raw(still, "input")).norm() > 0.02 * _raw(still, "input").norm()
    torch.testing.assert_close(_raw(moved, "target"), _raw(still, "target"), atol=1e-6, rtol=1e-5)


def test_the_library_train_is_the_framework_phase_graph_below_180_degrees():
    """At a TR long enough to recover fully, against ``infrastructure/physics/epg.py``."""
    closed = slab.part("t", "scanner_closed_echo", ("echo_amplitudes",))
    gen = torch.Generator().manual_seed(0)
    t1, t2, b1 = (lo + span * torch.rand(4, 5, generator=gen) for lo, span in
                  ((500.0, 1500.0), (40.0, 160.0), (0.7, 0.6)))  # fmt: skip
    pd = torch.ones_like(t1)
    for angle in (90.0, 130.0, 150.0):
        train = {"refocus": [angle] * 8, "flip": 90.0, "esp": 0.01, "tr": 1000.0,
                 "inversion": None, "ti": 0.0, "first": 0, "b": 0.0, "b_echo": [0.0] * 8,
                 "restore": None}  # fmt: skip
        maps = SimpleNamespace(pd=pd, t1_ms=t1, t2_ms=t2, adc=torch.zeros_like(pd))
        got = closed.echo_amplitudes(train, False, True)(0, maps, b1)
        rho, m1, m2, plus = (v[None, None] for v in (pd, t1, t2, b1))
        want = simulate_full_epg_fse(rho, m1, m2, plus, 90.0, angle, 8, 10.0)[0]
        torch.testing.assert_close(got, want[0].real, atol=1e-5, rtol=1e-4)


def test_lines_that_a_sequence_leaves_out_change_the_input_of_an_item_alone():
    half = {"sequence": {"acceleration": 2, "acs_lines": 4}}
    thin, full = (_item(protocol=p, imaging="engine") for p in (half, {}))
    target = _raw(full, "target")
    torch.testing.assert_close(_raw(thin, "target"), target, rtol=1e-4, atol=1e-5)
    off = [(_raw(i, "input") - target).norm() / target.norm() for i in (thin, full)]
    assert off[0] > 0.05 and off[1] < 1e-2
