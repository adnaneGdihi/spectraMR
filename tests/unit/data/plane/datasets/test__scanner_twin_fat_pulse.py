"""``protocols.*.fat_suppression`` as a pulse: the library's ``FatPulse`` weighs the scan. SIMULATED."""

import math

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.fat_pulse", reason="needs a spectramr_io with a fat pulse")

from spectramr_io.fat_pulse import FatPulse

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_conditions as conditions
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind

N = 32
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
SE = {"tr_ms": 3000, "te_ms": 60}
GRE = {"family": "gradient_echo", "tr_ms": 60, "te_ms": 5, "flip_deg": 20, "dummies": 200, "ideal_spoiling": True}  # fmt: skip
EPI = {"family": "echo_planar", "tr_ms": 2000, "te_ms": 30, "flip_deg": 77, "dwell_us": 8.0}
VOLUME = {"item": "volume", "volume": {"partitions": 4, "slice_mm": 4.0, "imaging": "closed_form"}}
SERIES = {
    "item": "series", "corrects": ["noise"],
    "functional": {"volumes": 12, "paradigm": {"kind": "blocks", "on_s": 8.0, "off_s": 8.0}},
}  # fmt: skip


def _item(fat, patient, row, device, b0=0.0, matrix=N, **over):
    anatomy = patient.split("/")[0]
    preset = {"snr0": {anatomy: 1e7}, "acceleration": 1.0, "b0_hz_max": b0, "b1_range": [1, 1]}
    config = ScannerTwinConfigSchema(
        matrix=matrix, patients=[patient], protocols={"p": row | {"fat_suppression": fat}},
        protocol_of={anatomy: ["p"]}, scanners={"a": preset}, **over,
    )  # fmt: skip
    scanner = TwinScanner.for_item(config, serves_kspace=False)
    scanner.device = torch.device(device)
    item = item_kind(config.item).build(
        scanner, protocol="p", patient_class=patient, preset="a", patient_seed=3, item_seed=5,
        coil_seed=1,
    )  # fmt: skip
    return {k: item[k] * item["scale"] for k in ("input", "target")}


def _apart(a, b, key="input"):
    return float((a[key] - b[key]).norm() / b[key].norm())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "patient, row, more",
    [
        ("knee/healthy", SE, {}),
        ("abdomen/healthy", GRE, VOLUME),
        ("abdomen/healthy", SE, {"physiology": {"levels": 2, "heartbeat": False}}),
        ("brain/healthy", EPI, SERIES),
    ],
    ids=["scan", "volume", "breathing", "series"],
)
def test_a_pulse_on_resonance_takes_fat_and_off_resonance_does_not(patient, row, more, device):
    pulse = {"every_ms": 40.0}
    none, share, played = (_item(f, patient, row, device, **more) for f in (0.0, 1.0, pulse))
    assert _apart(played, share) < 0.5 * _apart(none, share)
    for key in ("input", "target"):
        assert _apart(played, share, key) > 1e-3
    off = [_item(f, patient, row, device, b0=300.0, **more) for f in (1.0, pulse)]
    assert _apart(off[1], off[0]) > 1.2 * _apart(played, share)


def _left(ppm, t1, t2, field_t, pulse, tr):
    """The magnetisation along z that ``pulse`` leaves for a 90 degree excitation every ``tr`` ms, over that
    without it: rotations and decay in 4000 steps, in the frame of the pulse."""
    steps = 4000
    dt = pulse["pulse_ms"] / steps
    t = (np.arange(steps) + 0.5) * dt - pulse["pulse_ms"] / 2
    shape = np.exp(-math.pi * (pulse["bandwidth_hz"] * t * 1e-3) ** 2)
    turns = math.radians(pulse["flip_deg"]) * shape / shape.sum()
    slip = 2 * math.pi * 42.577 * field_t * (ppm - pulse["offset_ppm"]) * dt * 1e-3
    wait = pulse["pulse_ms"] + pulse["delay_ms"]
    x, y, z = 0.0, 0.0, 1 - math.exp(-(tr - wait) / t1)
    for turn in turns:
        y, z = y * math.cos(turn) - z * math.sin(turn), y * math.sin(turn) + z * math.cos(turn)
        x, y = x * math.cos(slip) - y * math.sin(slip), x * math.sin(slip) + y * math.cos(slip)
        x, y = (v * math.exp(-dt / t2) for v in (x, y))
        z = 1 - (1 - z) * math.exp(-dt / t1)
    z = 1 - (1 - z) * math.exp(-pulse["delay_ms"] / t1)
    return z / (1 - math.exp(-tr / t1))


@pytest.mark.parametrize("bandwidth_hz", [150.0, 440.0])
@pytest.mark.parametrize("field_t", [3.0, 0.3])
def test_what_a_pulse_leaves_of_fat_and_water_is_that_of_the_bloch_equations(field_t, bandwidth_hz):
    n, patient = 64, "knee/healthy"
    pulse = {"flip_deg": 110.0, "pulse_ms": 8.0, "offset_ppm": -3.45, "delay_ms": 9.0,
             "bandwidth_hz": bandwidth_hz}  # fmt: skip
    none, played = (_item(f, patient, SE, "cpu", matrix=n, field_t=field_t) for f in (0.0, pulse))
    config = ScannerTwinConfigSchema(
        matrix=n, field_t=field_t, patients=[patient], protocols={"p": SE}, protocol_of={"knee": ["p"]}
    )  # fmt: skip
    maps = TwinScanner(config).render(patient, 3)
    found = {}
    for name in ("fat", "muscle"):
        cells = (maps.labels == maps.label_names.index(name)).float()
        pure = -torch.nn.functional.max_pool2d(-cells[None], 6, 2, 2)[0, :n, :n] > 0.999
        assert pure.sum() > 50
        t1, t2, ppm = (
            float(getattr(maps, k)[cells > 0].median()) for k in ("t1_ms", "t2_ms", "ppm")
        )
        want = _left(ppm, t1, t2, field_t, pulse, SE["tr_ms"])
        found[name] = float((played["target"][0][pure] / none["target"][0][pure]).median())
        assert found[name] == pytest.approx(abs(want), abs=0.02), name
    # At 3 T the pulse tells them apart; at 0.3 T, 43 Hz, 8 ms does not.
    if field_t == 3.0:
        assert found["fat"] < 0.4 and found["muscle"] > 0.95
    else:
        assert abs(found["fat"] - found["muscle"]) < 0.3 and found["muscle"] < 0.6


def test_the_pulse_has_the_values_of_the_configuration():
    row = {"flip_deg": 100, "pulse_ms": 9, "offset_ppm": -3.3, "bandwidth_hz": 300, "delay_ms": 8, "every_ms": 50}  # fmt: skip
    config = ScannerTwinConfigSchema(
        patients=["knee/healthy"], protocols={"p": SE | {"fat_suppression": row}},
        protocol_of={"knee": ["p"]},
    )  # fmt: skip
    condition = TwinScanner(config)  # refuses a library without the pulse
    assert condition.config.protocols["p"].fat_suppression.every_ms == 50
    library = conditions.twin_library()[1]
    seen = conditions.suppress_fat(
        library.ScannerCondition(3.0, 1, 1.0, coil_seed=1), config.protocols["p"].fat_suppression
    )
    assert seen.errors.fat_suppression == FatPulse(**row)


@pytest.mark.parametrize("item", ["saturation", "phase_contrast"])
def test_a_kind_without_the_pulse_refuses_it(item):
    from types import SimpleNamespace

    from spectramr.config.schemas.data.scanner_twin_fat import ScannerTwinFatPulseSchema
    from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_OPTIONS

    served, used = ITEM_OPTIONS["fat_pulse"]
    row = SimpleNamespace(fat_suppression=ScannerTwinFatPulseSchema())
    assert item not in served
    assert used(SimpleNamespace(protocols={"p": row})) == [
        "scanner_twin.protocols.p.fat_suppression as a pulse"
    ]
