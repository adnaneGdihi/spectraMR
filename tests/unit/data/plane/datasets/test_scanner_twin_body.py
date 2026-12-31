"""The heart, abdomen and prostate through the route's item builder: motion, gas, visibility.
SIMULATED."""

from typing import Any

import pytest
import torch

pytest.importorskip(
    "spectramr_io.patient_motion", reason="needs a spectramr_io with moving patients"
)

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_body import drawn_body, prepared
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_neighbours import render_slab

N = 32
GRE = {"family": "gradient_echo", "tr_ms": 60, "te_ms": 5, "flip_deg": 20, "dummies": 4}
SE = {"tr_ms": 3000, "te_ms": 80}


def _scanner(patient, protocols, matrix=N, preset=None, **kw):
    anatomy = patient.split("/")[0]
    quiet = {"snr0": {anatomy: 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0}
    quiet |= preset or {}
    config = ScannerTwinConfigSchema(
        matrix=matrix,
        patients=[patient],
        protocols=protocols,
        protocol_of={anatomy: list(protocols)},
        scanners={"a": quiet},
        **kw,
    )
    return TwinScanner(config)


def _item(patient, protocol, **kw):
    seeds = {"patient_seed": 3, "item_seed": 5, "coil_seed": 1, "patient_class": patient}
    return _scanner(patient, {"p": protocol}, **kw).build("p", preset="a", **seeds)


def _error(item):
    return float((item["input"] - item["target"]).norm() / item["target"].norm())


def test_motion_blurs_the_input_and_leaves_the_target_alone():
    still = _item("heart/healthy", GRE)
    free = _item("heart/healthy", GRE, physiology={})
    held = _item("heart/healthy", GRE | {"ecg_gated": True, "breath_hold": True}, physiology={})
    scale = still["scale"] / free["scale"]
    torch.testing.assert_close(free["target"], still["target"] * scale, rtol=1e-5, atol=1e-6)
    assert _error(still) < 2e-3
    assert _error(free) > 10 * _error(still)
    assert _error(held) == pytest.approx(_error(still), abs=1e-3)


def test_a_target_at_the_gate_shows_the_heart_as_the_gated_scan_sees_it():
    gated = GRE | {"ecg_gated": True, "breath_hold": True}
    still = _item("heart/healthy", GRE)
    full = _item("heart/healthy", gated, physiology={"target_phase": "gate"})
    body = {"filling": "early_and_atrial", "target_phase": "gate"}
    filling = _item("heart/healthy", gated, physiology=body)
    shown = still["target"] / still["scale"]
    torch.testing.assert_close(full["target"] / full["scale"], shown, rtol=1e-5, atol=1e-6)
    moved = filling["target"] / filling["scale"] - shown
    assert float(moved.norm() / shown.norm()) > 0.02
    assert _error(filling) == pytest.approx(_error(still), abs=2e-3)


def test_a_still_anatomy_is_not_moved_by_the_block():
    """The knee of a config that moves the abdomen is scanned in closed form, bit for bit."""
    rows: dict[str, Any] = {
        "patients": ["knee/healthy", "abdomen/healthy"],
        "protocols": {"p": SE},
        "protocol_of": {"knee": ["p"], "abdomen": ["p"]},
        "matrix": N,
    }
    seeds = {"patient_seed": 3, "item_seed": 5, "coil_seed": 1, "patient_class": "knee/healthy"}
    a, b = (
        TwinScanner(ScannerTwinConfigSchema(**rows, **kw)).build("p", preset="nominal", **seeds)
        for kw in ({}, {"physiology": {"heartbeat": False}})
    )
    assert torch.equal(a["input"], b["input"]) and torch.equal(a["target"], b["target"])


def test_a_moving_patient_has_a_still_target_on_an_ideal_scanner():
    """The input moves in a poor field with gas; the target is that of a still patient in none."""
    poor = {"b0_hz_max": 200.0, "target_scanner": "ideal"}
    epi = {"family": "echo_planar", "tr_ms": 3000, "te_ms": 40, "dwell_us": 10.0}
    body = {"physiology": {}, "susceptibility": True}
    best = _item("heart/healthy", epi, preset={"target_scanner": "ideal"})
    ideal = _item("heart/healthy", epi, preset=poor, **body)
    same = _item("heart/healthy", epi, preset=poor | {"target_scanner": "same"}, **body)
    clean, target, bent = (i["target"] * i["scale"] for i in (best, ideal, same))
    torch.testing.assert_close(target, clean, rtol=1e-4, atol=1e-5)
    assert (bent - clean).norm() > 0.05 * clean.norm()
    torch.testing.assert_close(
        ideal["input"] * ideal["scale"], same["input"] * same["scale"], rtol=1e-5, atol=1e-6
    )


def test_artefacts_are_added_to_a_moving_scan():
    """They change the input of the moving patient by what they add to that of a still one."""
    spike = {"artefacts": {"spike": 1.0}}

    def kspace(preset, **kw):
        item = _item("heart/healthy", GRE, preset=preset, **kw)
        return item["measured_kspace"] * item["scale"], item["target"] * item["scale"]

    (moved, target), (spiked, same) = (kspace(p, physiology={}) for p in ({}, spike))
    still, _ = kspace({})
    torch.testing.assert_close(same, target, rtol=1e-5, atol=1e-6)
    assert (spiked - moved).norm() > 0.01 * moved.norm()
    assert (moved - still).norm() > 0.01 * still.norm()


def test_the_gas_shifts_the_image_near_it():
    epi = {"family": "echo_planar", "tr_ms": 3000, "te_ms": 40, "dwell_us": 10.0}
    plain, gas = (_item("heart/healthy", epi, susceptibility=v) for v in (False, True))
    assert _error(gas) < 2e-3, "the target carries the field too"
    change = (gas["target"] * gas["scale"] - plain["target"] * plain["scale"]).norm()
    assert change > 0.05 * (plain["target"] * plain["scale"]).norm()


def test_a_spin_echo_loses_the_blood_that_leaves_the_slice_and_a_gradient_echo_none():
    from spectramr_io.patient_motion import blood_outflow

    scanner = _scanner("heart/healthy", {"p": SE})
    maps = scanner.render("heart/healthy", 3)
    velocity = blood_outflow(maps, 0.0).record["blood"]["velocity_cm_s"]
    kept = max(0.0, 1 - velocity * 10 * (SE["te_ms"] / 2 * 1e-3) / maps.slice_mm)
    assert kept < 0.6
    blood = torch.nn.functional.avg_pool2d(
        (maps.labels == maps.label_names.index("blood")).float()[None], maps.oversample
    )
    for protocol, ratio in ((SE, kept), (GRE, 1.0)):
        items = [_item("heart/healthy", protocol, blood_outflow=v) for v in (True, False)]
        on, off = ((i["target"] * i["scale"])[blood > 0.99].mean() for i in items)
        assert on / off == pytest.approx(ratio, abs=0.03)


@pytest.mark.parametrize(
    "protocol",
    [
        {"family": "diffusion_echo_planar", "tr_ms": 3000, "te_ms": 90, "b_value": 50},
        {"family": "steam", "tr_ms": 3000, "te_ms": 40, "b_value": 50, "sequence": {"tm_ms": 100}},
    ],
)
def test_every_echo_of_refocusing_pulses_has_dark_blood(protocol):
    on, off = (
        i["target"] * i["scale"]
        for i in (_item("heart/healthy", protocol, blood_outflow=v) for v in (True, False))
    )
    assert (on - off).norm() > 0.1 * off.norm()


def test_every_family_that_refocuses_says_how_long_blood_must_stay():
    from spectramr.config.schemas.data.scanner_twin_families import FAMILY_ROWS
    from spectramr.data.plane.datasets._scanner_twin_slice_blood import _REFOCUSED

    # A balanced train keeps its blood, and a volume moves the blood of each vessel.
    without = {"molli", "multislice_spin_echo"}
    refocus = {name for name, row in FAMILY_ROWS.items() if not row.gradient_echo}
    assert refocus - without <= set(_REFOCUSED)


@pytest.mark.parametrize(
    ("patient", "protocol"),
    [
        ("prostate/cancer", {"tr_ms": 4000, "te_ms": 100}),
        ("abdomen/liver_lesion", {"tr_ms": 3000, "te_ms": 80}),
        ("abdomen/fatty_liver", {"tr_ms": 500, "te_ms": 15}),
        ("heart/infarct/acute", {"tr_ms": 3000, "te_ms": 60}),
    ],
)
def test_each_pathology_shows_in_a_contrast(patient, protocol):
    scanner = _scanner(patient, {"p": protocol}, matrix=128)
    maps = scanner.render(patient, 1)
    found = scanner.visibility(patient, maps)
    assert set(found) == {"p"} and abs(found["p"]) > 3.0


def test_a_trunk_lesion_is_compared_with_the_same_patient_healthy(monkeypatch):
    scanner = _scanner("abdomen/fatty_liver", {"p": SE}, matrix=64)
    maps = scanner.render("abdomen/fatty_liver", 1)
    from spectramr.data.plane.datasets import _scanner_twin_visibility as module

    monkeypatch.setattr(module, "healthy_twin", lambda *_: maps)
    assert scanner.visibility("abdomen/fatty_liver", maps)["p"] == 0.0


def test_the_gas_field_of_a_patient_is_made_once(monkeypatch):
    from spectramr_io import patient_susceptibility

    made, real = [], patient_susceptibility.patient_b0
    monkeypatch.setattr(
        patient_susceptibility, "patient_b0", lambda *a, **k: made.append(1) or real(*a, **k)
    )
    scanner = _scanner("heart/healthy", {"p": GRE}, susceptibility=True)
    seeds = {"preset": "a", "coil_seed": 1, "patient_class": "heart/healthy"}
    first = scanner.build("p", patient_seed=3, item_seed=5, **seeds)
    again = scanner.build("p", patient_seed=3, item_seed=5, **seeds)
    assert len(made) == 1 and torch.equal(first["input"], again["input"])
    scanner.build("p", patient_seed=4, item_seed=5, **seeds)
    assert len(made) == 2


def test_the_gas_field_of_a_slab_is_that_of_a_head_of_its_height():
    from spectramr_io import patient_susceptibility
    from spectramr_io.patient_twin import PatientSpec

    volume = {"partitions": 8, "slice_mm": 10.0}
    scanner = _scanner(
        "brain/healthy",
        {"p": GRE},
        item="volume",
        volume=volume,
        susceptibility=True,
        head_height_cv=0.1,
    )
    kw = {"matrix": N, "fov_mm": 224.0, "field_t": 3.0, "slices": 8, "slice_mm": 10.0}
    maps = render_slab(scanner, "brain/healthy", 3, slices=8, slice_mm=10.0, field_t=3.0)[0]
    tall, plain = (
        patient_susceptibility.volume_b0(
            PatientSpec("brain", "healthy", 3, head_height_cv=cv), **kw
        )
        for cv in (0.1, None)
    )
    assert torch.equal(scanner.gas.of(maps, scanner.config.volume), tall)
    assert not torch.equal(tall, plain)


def test_prepared_suppresses_fat_in_the_scan_and_in_its_ideal_target():
    scanner = _scanner(
        "knee/healthy", {"p": SE | {"fat_suppression": 1.0}}, preset={"target_scanner": "ideal"}
    )
    maps = scanner.render("knee/healthy", 3)
    gen, _ = scanner.plays("knee", "p", "a", 5)
    condition = scanner.condition(gen, maps, "a", "knee", 1)
    same, out = prepared(scanner.config, scanner.config.protocols["p"], maps, condition)
    assert same is maps  # no blood to darken
    assert out.scanner.errors.fat_suppression == out.target.errors.fat_suppression == 1.0
    slab, plain = prepared(scanner.config, scanner.config.protocols["p"], [maps, maps], None)
    assert slab == [maps, maps] and plain is None


@pytest.mark.parametrize(("own", "want"), [(0.0, (0.0, 0.0)), ({"q": 0.5}, (1.0, 0.5)), (None, (1.0, 1.0))])
def test_a_scanner_replaces_the_fat_suppression_of_the_protocols_it_names(own, want):
    rows = {"p": SE | {"fat_suppression": 1.0}, "q": SE | {"te_ms": 30, "fat_suppression": 1.0}}
    scanner = _scanner("knee/healthy", rows, preset={"fat_suppression": own})
    maps = scanner.render("knee/healthy", 3)
    gen, _ = scanner.plays("knee", "p", "a", 5)
    condition = scanner.condition(gen, maps, "a", "knee", 1)
    got = []
    for row in scanner.config.protocols.values():
        errors = prepared(scanner.config, row, maps, condition)[1].scanner.errors
        got.append(errors.fat_suppression if errors else 0.0)
    assert tuple(got) == want


FLOW_GRE = GRE | {"tr_ms": 30, "flip_deg": 40}


def _signal(item, key="target"):
    return item[key] * item["scale"]


def _blood(patient):
    maps = _scanner(patient, {"p": GRE}).render(patient, 3)
    share = (maps.labels == maps.label_names.index("blood")).float()[None]
    return torch.nn.functional.avg_pool2d(share, maps.oversample)[0] > 0.99


def test_flowing_blood_is_bright_in_a_gradient_echo_and_still_blood_changes_nothing():
    pytest.importorskip("spectramr_io.blood_flow")
    plain = _item("heart/healthy", FLOW_GRE)
    rest = _item("heart/healthy", FLOW_GRE, blood_flow={"systolic_cm_s": 0, "diastolic_cm_s": 0})
    assert torch.equal(rest["input"], plain["input"]) and torch.equal(
        rest["target"], plain["target"]
    )
    inflow = _item("heart/healthy", FLOW_GRE, blood_flow={"velocity_phase": False})
    blood = _blood("heart/healthy")
    on, off = (_signal(i)[0][blood].abs().mean() for i in (inflow, plain))
    assert on > 1.5 * off


def test_velocity_phase_takes_signal_from_the_blood_of_a_spin_echo():
    pytest.importorskip("spectramr_io.blood_flow")
    kw = {"blood_outflow": False}
    plain = _item("heart/healthy", SE, **kw)
    moving = _item("heart/healthy", SE, blood_flow={}, **kw)
    blood = _blood("heart/healthy")
    on, off = (_signal(i)[0][blood].abs().mean() for i in (moving, plain))
    assert on < 0.9 * off


def test_the_washout_of_a_spin_echo_takes_the_velocity_of_the_flow():
    pytest.importorskip("spectramr_io.blood_flow")
    scanner = _scanner(
        "heart/healthy", {"p": SE}, blood_flow={"systolic_cm_s": 0, "diastolic_cm_s": 0}
    )
    maps = scanner.render("heart/healthy", 3)
    out, _ = prepared(scanner.config, scanner.config.protocols["p"], maps, None)
    assert torch.equal(out.pd, maps.pd) and out.flow is not None


def test_a_beating_heart_takes_a_velocity_per_readout():
    pytest.importorskip("spectramr_io.blood_flow")
    body = {"physiology": {"breathing": False, "levels": 2}}
    pulsing = _item("heart/healthy", FLOW_GRE, blood_flow={}, **body)
    steady = _item("heart/healthy", FLOW_GRE, **body)
    assert not torch.allclose(_signal(pulsing, "input"), _signal(steady, "input"))


def test_the_target_shows_the_part_of_the_beat_that_is_asked_for():
    pytest.importorskip("spectramr_io.blood_flow")
    body = {"physiology": {"breathing": False, "levels": 2}}
    unset, diastole, systole, mean = (
        _item("heart/healthy", FLOW_GRE, blood_flow={"phase": phase}, **body)["target"]
        for phase in (None, "diastole", "systole", "mean")
    )
    assert torch.equal(unset, diastole)
    assert not torch.allclose(systole, diastole) and not torch.allclose(mean, diastole)


def test_the_ranges_of_breath_and_beat_reach_the_scan():
    body = {"rr_ms": [500, 510], "breath_s": [7, 8], "beat_start": [0.2, 0.3]}
    scanner = _scanner("heart/healthy", {"p": GRE}, physiology=body)
    for seed in range(5):
        _, drawn = drawn_body(scanner.config, "heart", scanner.config.protocols["p"], seed, ())
        assert 500 <= drawn.heartbeat.rr_ms <= 510 and 0.2 <= drawn.heartbeat.start <= 0.3
        assert 7 <= drawn.breathing.period_s <= 8


def test_a_fatty_liver_flows_in_both_of_its_pools():
    pytest.importorskip("spectramr_io.blood_flow")
    scanner = _scanner("abdomen/fatty_liver", {"p": GRE}, blood_flow={})
    maps = scanner.render("abdomen/fatty_liver", 3)
    out, _ = prepared(scanner.config, scanner.config.protocols["p"], maps, None)
    assert all(m.flow.systole is None for m in out.layers)
    item = scanner.build(
        "p", preset="a", patient_seed=3, item_seed=5, coil_seed=1,
        patient_class="abdomen/fatty_liver",
    )  # fmt: skip
    assert torch.isfinite(item["input"]).all()


def test_dephasing_near_gas_takes_signal_from_a_gradient_echo():
    pytest.importorskip("spectramr_io.blood_flow")
    long_te = GRE | {"te_ms": 30, "tr_ms": 100}
    body = {"susceptibility": True}
    kept = _item("abdomen/healthy", long_te, **body)
    lost = _item("abdomen/healthy", long_te, susceptibility_dephasing=True, **body)
    drop = (_signal(kept).abs() - _signal(lost).abs()).clamp(min=0).sum() / _signal(
        kept
    ).abs().sum()
    assert drop > 0.005
    ideal = {"target_scanner": "ideal"}
    a, b = (
        _item("abdomen/healthy", long_te, preset=ideal, susceptibility_dephasing=v, **body)
        for v in (False, True)
    )
    torch.testing.assert_close(_signal(a), _signal(b), rtol=1e-5, atol=1e-6)


def test_the_order_of_the_shim_decides_how_much_of_the_gas_field_is_left():
    scanner = _scanner("abdomen/healthy", {"p": GRE}, susceptibility=True)
    maps = scanner.render("abdomen/healthy", 3)
    body = maps.pd > 0
    left = [float(scanner.gas.of(maps, shim=order)[body].std()) for order in (0, 1, 2)]
    assert left[0] > left[1] > left[2] > 0
    kept = _item("abdomen/healthy", GRE, susceptibility=True, susceptibility_shim=2)
    raw = _item("abdomen/healthy", GRE, susceptibility=True, susceptibility_shim=0)
    assert not torch.equal(_signal(kept), _signal(raw))


def test_the_neighbours_of_a_stack_have_their_own_gas():
    pytest.importorskip("spectramr_io.blood_flow")
    body = {"susceptibility": True, "susceptibility_dephasing": True, "blood_flow": {}}
    two = {"a": GRE, "b": GRE | {"flip_deg": 5}}
    scanner = _scanner("abdomen/healthy", two, item="stack", neighbor_slices=1, **body)
    seeds = {"patient_seed": 3, "item_seed": 5, "coil_seed": 1, "patient_class": "abdomen/healthy"}
    central = scanner.render("abdomen/healthy", 3)
    gen, _ = scanner.plays("abdomen", "session", "a", 5)
    condition = scanner.condition(gen, central, "a", "abdomen", 1)
    above = render_slab(
        scanner, "abdomen/healthy", 3, slices=3, slice_mm=central.slice_mm, field_t=3.0
    )[2]  # fmt: skip
    there = scanner.gas.beside(scanner.config, condition, central, above)
    assert not torch.equal(there.scanner.b0_hz, condition.scanner.b0_hz)
    assert not torch.equal(there.scanner.b0_spread_hz, condition.scanner.b0_spread_hz)
    item = scanner.build("session", preset="a", **seeds)
    assert torch.isfinite(item["neighbor_contrasts"]).all()
