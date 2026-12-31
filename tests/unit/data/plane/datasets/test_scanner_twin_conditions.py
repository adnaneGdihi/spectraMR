"""A preset's field, coils and errors. SIMULATED."""

import sys
from typing import Any, get_args

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.sequence_encoding", reason="needs a spectramr_io with sequences")

from spectramr_io.scanner_fields import HARMONICS

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_errors import Harmonic, ScannerTwinMotionSchema
from spectramr.config.schemas.data.scanner_twin_preset import ScannerTwinCoilSchema
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets import _scanner_twin_coil_maps as coil_maps
from spectramr.data.plane.datasets import _scanner_twin_conditions as conditions
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

SEEDS = {"patient_seed": 3, "item_seed": 5, "coil_seed": 1, "patient_class": "brain/tumour"}
HALBACH = {
    "field_t": 0.064, "snr0": {"brain": 40.0}, "b0_axis": "x", "b0_hz_max": 0.0, "b1_range": (1, 1),
    "coils": {"kind": "solenoid"},
}  # fmt: skip


def _scanner(protocol=None, item="scan", **scanners):
    config = ScannerTwinConfigSchema(
        matrix=32,
        patients=["brain/tumour"],
        protocols={"p": protocol or {"tr_ms": 500, "te_ms": 20}},
        protocol_of={"brain": ["p"]},
        scanners={
            k: {"snr0": {"brain": 12.0}, "acceleration": 1.0} | v for k, v in scanners.items()
        },
        item=item,
    )
    return TwinScanner(config, serves_kspace=False)


def _condition(preset, seed=0):
    scanner = _scanner(a=preset)
    maps = scanner.render("brain/tumour", 3, None, "a")
    return scanner.condition(generator_from_seed(seed), maps, "a", "brain", 1)


def test_the_schema_names_the_librarys_harmonics():
    assert set(get_args(Harmonic)) == set(HARMONICS)


def test_every_coil_kind_of_the_schema_has_a_builder():
    kinds = ScannerTwinCoilSchema.model_fields["kind"].annotation
    assert set(get_args(kinds)) == set(coil_maps.COIL_KINDS)


def test_harmonics_shading_and_axis_reach_the_library():
    plain, own = _condition(HALBACH), _condition(HALBACH | {"b0_harmonics": {"x": 50.0}})
    assert plain.field_t == 0.064 and plain.scanner.b0_axis == "x" and plain.closed_form
    slope = own.scanner.b0_hz - plain.scanner.b0_hz
    # 50 Hz at 100 mm along x: 0.5 Hz/mm over the 224 mm of the grid, none along y.
    step = 224.0 / slope.shape[-1]
    torch.testing.assert_close(
        slope.diff(dim=1).mean(), torch.tensor(0.5 * step).to(slope), rtol=1e-4, atol=0
    )
    assert slope.diff(dim=0).abs().max() < 1e-4
    shaded = _condition(HALBACH | {"b1_shading": 0.2}).scanner.b1_scale
    assert 0.05 < float(shaded.max() - 1) <= 0.2 or 0.05 < float(1 - shaded.min()) <= 0.2


@pytest.mark.parametrize(
    "preset",
    [HALBACH, {"field_t": 1.5, "coils": {"kind": "loop_ring"}}],
    ids=["solenoid", "loop_ring"],
)
def test_wire_coils_are_served_with_unit_norm_and_consistent_with_the_image(preset):
    scanner = _scanner(a=preset | {"snr0": {"brain": 1e6}})
    item = scanner.build("p", preset="a", **SEEDS)
    coils = item["sensitivity_complex"]
    torch.testing.assert_close(coils.abs().square().sum(0), torch.ones(32, 32))
    assert coils.abs().std(dim=(1, 2)).max() > 0.01  # shaped coils
    assert (item["input"] - item["target"]).abs().max() < 5e-3


def test_each_preset_renders_the_patient_at_its_own_field():
    scanner = _scanner(high={}, low=HALBACH)
    t1 = {k: scanner.render("brain/tumour", 3, None, k).t1_ms.max() for k in ("high", "low")}
    assert t1["low"] < t1["high"]
    fields = [scanner.build("p", preset=k, **SEEDS)["acquisition_vector"][0, 8] for k in t1]
    assert fields == [3.0, pytest.approx(0.064)]


@pytest.mark.parametrize(
    "preset", [{"field_t": 3.0, "coils": {"kind": "loop_ring"}}, {"field_t": 0.5, "coils": {"kind": "dielectric"}}],
)  # fmt: skip
def test_a_coil_that_does_not_exist_at_the_field_is_refused_at_construction(preset):
    with pytest.raises(ValueError, match="is not a coil at"):
        _scanner(a=preset)


def test_errors_a_library_does_not_have_are_refused_by_name(monkeypatch):
    conditions.twin_library()  # loaded first: its own module imports scanner_errors
    monkeypatch.setitem(sys.modules, "spectramr_io.scanner_errors", None)
    with pytest.raises(ImportError, match=r"scanner_twin\.scanners\.\*\.errors needs"):
        _scanner(a={"errors": {"gradient_delay_us": (2.0, 0.0, 0.0)}})
    with pytest.raises(ImportError, match=r"protocols\.\*\.fat_suppression needs"):
        _scanner({"tr_ms": 500, "te_ms": 20, "fat_suppression": 0.9}, a={})


@pytest.mark.parametrize("kind", ["jitter", "drift", "step"])
def test_motion_is_in_plane_reproducible_and_of_the_declared_size(kind):
    row = ScannerTwinMotionSchema(kind=kind, translation_mm=2.0, rotation_deg=1.0)
    moves, turns = zip(*(conditions._poses(row, 64, s) for s in range(200)), strict=True)
    moves, turns = np.stack(moves), np.stack(turns)
    assert not moves[..., 2].any() and not turns[..., :2].any()
    assert np.array_equal(conditions._poses(row, 64, 3)[0], moves[3])
    if kind == "jitter":
        assert moves[..., :2].std() == pytest.approx(2.0, rel=0.05)
    else:
        spread = np.ptp(moves[..., :2], axis=1)
        assert np.sqrt((spread**2).mean()) == pytest.approx(2.0, rel=0.15)
        assert np.abs(moves.mean(1)).max() < 1e-6


DRAWN: dict[str, Any] = {
    "gradient_delay_us": (3.0, 3.0, 0.0),
    "eddy": [(0.005, 10.0)],
    "motion": {"kind": "step", "translation_mm": 3.0, "rotation_deg": 3.0},
    "draw": {
        "clean_share": 0.25,
        "scales": {"brain": {"delay": (1, 2), "eddy": (0.5, 1), "motion": (2, 4)}},
    },
}


def test_error_sizes_are_drawn_per_item_in_their_ranges_with_clean_items():
    rows = [_condition({"errors": DRAWN}, seed).errors for seed in range(200)]
    again = _condition({"errors": DRAWN}, 7).errors
    assert again == rows[7]
    clean = [r for r in rows if not r.input_only]
    assert 30 < len(clean) < 70
    for row in (r for r in rows if r.input_only):
        assert 3.0 <= row.gradient_delay_us[0] <= 6.0 and row.gradient_delay_us[2] == 0.0
        assert 0.0025 <= row.eddy[0][0] <= 0.005
        assert 6.0 <= row.motion.translation_mm <= 12.0
    assert len({r.gradient_delay_us[0] for r in rows}) > 100


def test_each_error_can_be_absent_on_its_own():
    draw = DRAWN["draw"] | {"clean_share": 0.5, "clean_each": True}
    rows = [_condition({"errors": DRAWN | {"draw": draw}}, seed).errors for seed in range(200)]
    seen = [(any(r.gradient_delay_us), bool(r.eddy), r.motion is not None) for r in rows]
    assert len(set(seen)) == 8
    assert all(70 < sum(there) < 130 for there in zip(*seen, strict=True))


def test_drawing_sizes_leaves_the_field_draws_of_an_item_alone():
    plain = _condition({"errors": DRAWN | {"draw": None}}, 4)
    drawn = _condition({"errors": DRAWN}, 4)
    assert torch.equal(plain.scanner.b0_hz, drawn.scanner.b0_hz)
    assert plain.scanner.b1_scale == drawn.scanner.b1_scale


def test_draw_needs_every_anatomy_of_the_patients():
    scales = {"knee": {}}
    with pytest.raises(ValueError, match="no entry for \\['brain'\\]"):
        _scanner(a={"errors": DRAWN | {"draw": {"scales": scales}}})


def test_an_ideal_target_scanner_has_no_field_errors():
    preset = {"b0_hz_max": 50.0, "b1_range": (0.7, 0.7), "concomitant": True}
    condition = _condition(preset | {"target_scanner": "ideal"})
    assert (condition.target.b0_hz, condition.target.b1_scale) == (0.0, 1.0)
    assert condition.target.concomitant is False and condition.scanner.concomitant is True
    assert condition.scanner.b1_scale == pytest.approx(0.7)
    assert _condition(preset).target is None


def test_the_field_of_the_noise_measurement_reaches_the_library():
    assert _condition({"field_t": 0.0466, "snr0_field_t": 0.0466}).scanner.snr0_field_t == 0.0466


def test_a_k_space_centre_reference_leaves_that_excitation_unmoved():
    row = ScannerTwinMotionSchema(
        kind="jitter", translation_mm=3.0, rotation_deg=3.0, reference_pose="kspace_centre"
    )
    move, turn = conditions._poses(row, 40, 7, 24)
    assert not move[24].any() and not turn[24].any() and move.any()


def test_the_largest_errors_are_the_upper_ends_of_what_is_drawn():
    row = _scanner(a={"errors": DRAWN}).config.scanners["a"].errors
    largest = conditions.largest_errors(row, "brain")
    high = row.draw.scales["brain"]
    assert largest.gradient_delay_us == tuple(high.delay[1] * d for d in row.gradient_delay_us)
    assert largest.eddy == [(a * high.eddy[1], t) for a, t in row.eddy]
    assert largest.draw is None and conditions.largest_errors(None, "brain") is None


def test_the_medium_of_dielectric_coils_changes_the_transmit_field():
    def b1(**medium):
        scanner = TwinScanner(_dielectric_config(medium))
        maps = scanner.render("brain/healthy", 3, preset="a")
        gen = generator_from_seed(1)
        return scanner.condition(gen, maps, "a", "brain", 1).scanner.b1_scale

    default = b1()
    assert torch.equal(b1(head_radius_mm=100), default)
    air = b1(eps_r=1.0, sigma_s_m=0.0)
    assert float(air.max() - air.min()) < 0.5 * float(default.max() - default.min())


def _dielectric_config(medium):
    coils = {"kind": "dielectric", "dielectric": medium}
    return ScannerTwinConfigSchema(
        matrix=64, patients=["brain/healthy"], protocols={"t": {"tr_ms": 500, "te_ms": 15}},
        protocol_of={"brain": ["t"]},
        scanners={"a": {"field_t": 7.0, "snr0": {"brain": 10}, "coils": coils}},
    )  # fmt: skip
