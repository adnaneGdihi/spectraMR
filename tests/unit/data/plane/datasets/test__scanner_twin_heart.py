"""The heart function and the beats an item draws. All data is SIMULATED."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("spectramr_io.rhythm_draws", reason="needs a spectramr_io with rhythms")

from spectramr_io.heart_rhythm import contraction
from spectramr_io.patient_motion import Breathing, Heartbeat, Physiology, phases
from spectramr_io.patient_twin import PatientSpec
from spectramr_io.pulseq import read_pulseq
from spectramr_io.sequence_library import write_sequence

from spectramr.config.schemas.data.scanner_twin_heart import ScannerTwinHeartFunctionSchema
from spectramr.config.schemas.data.scanner_twin_physiology import ScannerTwinPhysiologySchema
from spectramr.data.plane.datasets._scanner_twin_heart import (
    beating,
    breath_gated,
    function_of,
    gated_at,
    played_beats,
)


def body(**row):
    return SimpleNamespace(physiology=ScannerTwinPhysiologySchema(heartbeat=True, **row))


def functions(**rows):
    table = {k.replace("_", "/"): ScannerTwinHeartFunctionSchema(**v) for k, v in rows.items()}
    return SimpleNamespace(heart_function=table)


def test_each_patient_has_one_size_and_the_nearest_row_decides():
    config = functions(heart={"cavity": [0.9, 1.2]}, heart_infarct={"wall_motion": "akinetic"})
    sizes = [function_of(config, PatientSpec("heart", "healthy", i)).cavity for i in range(20)]
    assert min(sizes) >= 0.9 and max(sizes) <= 1.2 and len(set(sizes)) == 20
    assert function_of(config, PatientSpec("heart", "healthy", 3)).cavity == sizes[3]
    scar = function_of(config, PatientSpec("heart", "infarct", 3, stage="chronic"))
    assert scar.wall_motion == "akinetic" and scar.cavity == 1.0
    assert function_of(config, PatientSpec("brain", "healthy", 3)) is None
    assert (
        function_of(SimpleNamespace(heart_function=None), PatientSpec("heart", "healthy", 3))
        is None
    )


def test_the_gate_of_a_protocol_replaces_the_drawn_one_of_a_gated_scan_alone():
    heart = Heartbeat(900.0, gate_ms=630.0)
    body = SimpleNamespace(filling=None)
    cine = SimpleNamespace(cine=object(), physiology=body)
    assert gated_at(cine, SimpleNamespace(gate_ms=40.0), heart).gate_ms == 40.0
    assert gated_at(cine, SimpleNamespace(gate_ms=None), heart) is heart
    free = Heartbeat(900.0)
    assert gated_at(cine, SimpleNamespace(gate_ms=40.0), free) is free
    # Outside a cine it is full in mid-diastole, as the target shows it.
    plain = SimpleNamespace(cine=None, physiology=body)
    full = gated_at(plain, SimpleNamespace(gate_ms=None), heart)
    assert contraction(0.7, full.filling) == 0.0 < contraction(0.7, heart.filling)


def test_a_regular_heart_is_left_as_it_is():
    heart = Heartbeat(900.0)
    assert beating(body(), heart, 1, 20.0, gated=False) is heart


def test_trigger_errors_are_drawn_for_a_gated_scan_alone():
    config = body(missed_triggers=0.3)
    heart = Heartbeat(900.0, gate_ms=100.0)
    assert beating(config, heart, 1, 60.0, gated=False) is heart
    assert beating(config, heart, 1, 60.0, gated=True) != heart


@pytest.mark.parametrize("seed", range(4))
def test_the_beats_drawn_last_as_long_as_a_scan_whose_gate_misses_many(seed):
    shape = {"matrix": (32, 32), "fov_mm": (300.0, 300.0), "slice_mm": 8.0}
    code = write_sequence("gradient_echo", tr_ms=8.0, te_ms=3.0, flip_deg=10.0, **shape)
    seq = read_pulseq(code.encode())
    config = body(missed_triggers=0.5, rhythm={"kind": "atrial_fibrillation"})
    heart = Heartbeat(800.0, gate_ms=100.0, shots_per_beat=1)
    drawn = played_beats(config, Physiology(None, heart), None, seq, seed)
    # The library raises where the beats end before the scan.
    found = phases([e.t_excitation_s for e in seq.timeline()], drawn, 8e-3)
    assert (found[:, 1] >= 0).all() and len(drawn.heartbeat.beats_ms) > 32
    assert replace(drawn, heartbeat=heart) == Physiology(None, heart)


@pytest.mark.parametrize("missed", [0.0, 0.4])
@pytest.mark.parametrize("seed", range(3))
def test_a_navigator_reads_at_the_end_of_expiration_until_the_scan_is_over(missed, seed):
    shape = {"matrix": (32, 32), "fov_mm": (300.0, 300.0), "slice_mm": 8.0}
    code = write_sequence("gradient_echo", tr_ms=8.0, te_ms=3.0, flip_deg=10.0, **shape)
    seq = read_pulseq(code.encode())
    still = Physiology(Breathing(3.7), Heartbeat(900.0, gate_ms=100.0, shots_per_beat=1))
    times = [e.t_excitation_s for e in seq.timeline()]
    free = phases(times, played_beats(body(missed_triggers=missed), still, None, seq, seed), 8e-3)
    config = body(missed_triggers=missed, navigator={"window": 0.2})
    seen = phases(times, played_beats(config, still, None, seq, seed), 8e-3)
    assert free[:, 0].max() > 0.8
    assert seen[:, 0].max() < 0.35  # the gate opens 100 ms after the wave that was measured


def test_the_error_of_a_navigator_comes_from_the_seed_and_a_scan_without_one_is_as_it_was():
    still = Physiology(Breathing(3.7), Heartbeat(900.0, gate_ms=100.0))
    config = body(navigator={"window": 0.2, "error": 0.3})
    waves = [breath_gated(config, still, s, 60.0)[0].heartbeat.triggers_s for s in (1, 1, 2)]
    assert waves[0] == waves[1] != waves[2]
    assert breath_gated(body(), still, 1, 60.0) == (still, {})
