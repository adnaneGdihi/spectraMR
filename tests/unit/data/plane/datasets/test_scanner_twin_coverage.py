"""Every degradation of the twin reaches the input, and the target only where it belongs to both.

Each cell compares an item with the same item scanned without the degradation, in physical units.
All data is SIMULATED.
"""

from dataclasses import replace
from functools import cache
from typing import Any, cast

import pytest
import torch

pytest.importorskip("spectramr_io.scanner_errors", reason="needs a spectramr_io with the errors")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_rodent import RODENTS
from spectramr.data.plane.datasets import (  # noqa: F401
    _scanner_twin_conditions,
    _scanner_twin_item,
    _scanner_twin_stack,
)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind

N = 16
#: A slice profile is integrated bin by bin and the engine pays for each one: 15 bins over 3
#: thicknesses take 300 s a cell at N=32; 2 over 1.5 sit either side of the centre.
FEW_BINS = {"slice_bins": 2, "slice_extent": 1.5}
#: The engine follows coherence pathways above this share (default 1e-4); 0.02 is 15x faster and
#: moves the measured changes by under 3 %.
MIN_AMPLITUDE = 0.02
KINDS = ("scan", "session", "stack")
#: Anatomies whose ADC has no source: their session and stack items are refused.
NO_SESSION = ("knee",)
SPIN = {"tr_ms": 600, "te_ms": 20}
EPI = {"family": "echo_planar", "tr_ms": 4000, "te_ms": 60, "dwell_us": 10}
TSE = {"family": "fast_spin_echo", "tr_ms": 4000, "te_ms": 60}
#: The library draws rodents from 7 T on, and their thin slices need the gradients of a small bore.
SMALL_BORE = {"max_grad_mt_m": 400.0, "max_slew_t_m_s": 3000.0}
#: A movement of size 0: the engine plays both scans of a cell, which then differ in one knob.
STILL = {"errors": {"motion": {"kind": "step"}}}


@pytest.fixture(autouse=True, scope="module")
def _strong_pathways_only():
    with pytest.MonkeyPatch.context() as patch:
        plain = _scanner_twin_item.played_acquisition
        patch.setattr(
            _scanner_twin_item,
            "played_acquisition",
            lambda *a, **k: plain(*a, **cast(dict[str, Any], k | {"options": {"min_amplitude": MIN_AMPLITUDE}})),
        )
        yield


def _fields(field_t):
    """A scanner without any degradation: the engine, so that its cell differs in one knob only."""
    quiet = {"acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": (1.0, 1.0), "field_t": field_t}
    return quiet | {"snr0": dict.fromkeys(ANATOMIES, 1e7)}


#: name -> (preset change, preset base change, protocol, protocol change, in the target too)
DEGRADATIONS = {
    "noise": ({"snr0": dict.fromkeys(ANATOMIES, 8.0)}, {}, SPIN, {}, False),
    "undersampling": ({"acceleration": 4.0}, {}, SPIN, {}, False),
    "b0": ({"b0_hz_max": 80.0}, {}, EPI, {}, True),
    "b1": ({"b1_range": (0.6, 0.6)}, {}, SPIN, {}, True),
    "b1_shading": ({"b1_shading": 0.3}, {}, SPIN, {}, True),
    "coil_shading": ({"coils": {"kind": "loop_ring"}}, {"field_t": 1.5}, SPIN, {}, True),
    "gradient_delay": ({"errors": {"gradient_delay_us": (8.0, 8.0, 0.0)}}, STILL, EPI, {}, False),
    "eddy": ({"errors": {"eddy": [(0.02, 5.0)]}}, STILL, EPI, {}, False),
    "motion": (
        {"errors": {"motion": {"kind": "step", "translation_mm": 20.0, "rotation_deg": 8.0}}},
        STILL, SPIN, {}, False,
    ),
    "gradient_nonlinearity": (
        {"errors": {"gradient_nonlinearity": {"x": {"x3-3xy2": 4.0}, "y": {"3x2y-y3": 4.0}}}},
        STILL, SPIN, {}, False,
    ),
    "concomitant": (
        {"concomitant": True}, STILL | {"field_t": 0.064, "b0_axis": "y"}, EPI, {}, True,
    ),
    "slice_profile": ({"errors": {"slice_profile": "bloch"}}, STILL, SPIN, {}, True),
    "digitiser": ({"digitiser": {"bits": 5}}, {}, SPIN, {}, False),
    "echo_train_blur": (
        {}, {}, TSE | {"echo_train": 1, "echo_spacing_ms": 60},
        {"echo_train": 8, "echo_spacing_ms": 12}, True,
    ),
    "fat_suppression": ({}, {}, SPIN, {"fat_suppression": 0.9}, True),
    "emi": ({"artefacts": {"emi": 0.5}}, {}, SPIN, {}, False),
    "spike": ({"artefacts": {"spike": 0.5}}, {}, SPIN, {}, False),
}  # fmt: skip
#: Those the ideal target scanner leaves out of the target.
IDEAL_REMOVES = ("b0", "b1", "b1_shading", "concomitant")
#: Changes of the maps rather than of the configuration.
MAP_CHANGES = ("chemical_shift", "thick_slice")


def _config(anatomy, kind, preset, protocol):
    rodent = {"size_cv": 0.1} if anatomy in RODENTS else None
    extra = SMALL_BORE if rodent else {}
    protocols = {"probe": protocol | extra}
    if kind != "scan":
        protocols["t1w"] = SPIN | extra
    return ScannerTwinConfigSchema(
        matrix=N,
        fov_mm={name: row.fov_mm for name, row in ANATOMIES.items()},
        patients=[f"{anatomy}/healthy"],
        rodent=rodent,
        protocols=protocols,
        protocol_of={anatomy: list(protocols)},
        scanners={"a": preset},
        item=kind,
        neighbor_slices=1 if kind == "stack" else None,
        connected_body={} if anatomy == "connected_body" else None,
    )


def _build(anatomy, kind, preset, protocol, render=None):
    scanner = TwinScanner(_config(anatomy, kind, preset, protocol), serves_kspace=False)
    conditions = scanner.condition
    cast(Any, scanner).condition = lambda *args: _few_bins(conditions(*args))
    if render is not None:
        plain = scanner.render
        cast(Any, scanner).render = lambda *args: render(plain, *args)
    name = "probe" if kind == "scan" else kind
    item = item_kind(kind).build(
        scanner, protocol=name, patient_class=f"{anatomy}/healthy", preset="a",
        patient_seed=3, item_seed=5, coil_seed=1,
    )  # fmt: skip
    seen = item["input"] * item["scale"]
    if kind == "stack":
        seen = torch.cat([seen, item["neighbor_contrasts"] * item["scale"]])
    return seen, item["target"] * item["scale"]


def _few_bins(condition):
    def few(scanner):
        errors = scanner and scanner.errors
        if errors is None or errors.slice_profile == "uniform":
            return scanner
        return replace(scanner, errors=replace(errors, **FEW_BINS))

    return condition._replace(scanner=few(condition.scanner), target=few(condition.target))


@cache
def _cached(anatomy, kind, preset, protocol):
    return _build(anatomy, kind, eval(preset), eval(protocol))


def _without_shift(plain, *args):
    maps = plain(*args)
    return replace(maps, ppm=torch.zeros_like(maps.ppm))


def _thick(plain, patient_class, seed, *args):
    from spectramr_io.tissue_maps import slab

    return slab([plain(patient_class, seed, *args), plain(patient_class, seed + 1, *args)])


def _merged(preset, change):
    """``change`` over ``preset``; the two ``errors`` blocks merge."""
    both = preset | change
    if "errors" in preset and "errors" in change:
        both["errors"] = preset["errors"] | change["errors"]
    return both


def changes(anatomy, kind, name, *, ideal=False):
    """Relative change of ``(input, target)`` that the degradation ``name`` makes."""
    if name in MAP_CHANGES:
        render = _without_shift if name == "chemical_shift" else _thick
        preset, protocol = _fields(7.0 if anatomy in RODENTS else 3.0), EPI
        base = _cached(anatomy, kind, repr(preset), repr(protocol))
        other = _build(anatomy, kind, preset, protocol, render)
    else:
        change, base_change, protocol, protocol_change, _ = DEGRADATIONS[name]
        preset = _fields(7.0 if anatomy in RODENTS else 3.0) | base_change
        if ideal:
            preset["target_scanner"] = "ideal"
        base = _cached(anatomy, kind, repr(preset), repr(protocol))
        other = _build(anatomy, kind, _merged(preset, change), protocol | protocol_change)
    return tuple(float((b - a).norm() / a.norm()) for a, b in zip(base, other, strict=True))


def check(anatomy, kind, name, *, ideal=False):
    moved, target = changes(anatomy, kind, name, ideal=ideal)
    both = name in MAP_CHANGES or (DEGRADATIONS[name][4] and not (ideal and name in IDEAL_REMOVES))
    assert moved > 1e-4, f"{name}: the input of {anatomy} {kind} does not change ({moved:.1e})"
    if both:
        assert target > 1e-4, f"{name}: the target of {anatomy} {kind} lacks it ({target:.1e})"
    else:
        assert target < 1e-5, f"{name}: the target of {anatomy} {kind} carries it ({target:.1e})"
    return moved, target


def _skip_what_no_rodent_has(anatomy, name):
    if anatomy not in RODENTS:
        return
    if "field_t" in DEGRADATIONS.get(name, ({}, {}))[1]:
        pytest.skip("this degradation is one of a low field, where the library draws no rodent")
    if RODENTS[anatomy][1] == "brain" and name in ("chemical_shift", "fat_suppression"):
        pytest.skip("the library draws no fat in the head of a rodent")


# chemical_shift removes the shift from the maps; thick_slice averages two slices of patients.
@pytest.mark.parametrize("name", [*DEGRADATIONS, *MAP_CHANGES])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("anatomy", ANATOMIES)
def test_each_degradation_reaches_the_input_and_the_target_only_by_design(anatomy, kind, name):
    _skip_what_no_rodent_has(anatomy, name)
    if kind != "scan" and anatomy in NO_SESSION:
        with pytest.raises(ValueError, match="sourced ADC"):
            check(anatomy, kind, name)
        return
    check(anatomy, kind, name)


@pytest.mark.parametrize("name", IDEAL_REMOVES)
@pytest.mark.parametrize("anatomy", ANATOMIES)
def test_an_ideal_target_scanner_leaves_the_field_errors_in_the_input_only(anatomy, name):
    _skip_what_no_rodent_has(anatomy, name)
    check(anatomy, "scan", name, ideal=True)


@pytest.mark.parametrize("name", ["gradient_delay", "gradient_nonlinearity", "motion"])
def test_a_dead_error_knob_is_caught(monkeypatch, name):
    monkeypatch.setattr(
        _scanner_twin_conditions, "input_errors", lambda condition, *_: condition.scanner
    )
    with pytest.raises(AssertionError, match="does not change"):
        check("brain", "scan", name)


def test_an_ideal_target_that_is_the_present_scanner_is_caught(monkeypatch):
    plain = TwinScanner.condition
    monkeypatch.setattr(TwinScanner, "condition", lambda *a: plain(*a)._replace(target=None))
    with pytest.raises(AssertionError, match="carries it"):
        check("brain", "scan", "b1", ideal=True)
