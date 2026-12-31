"""The field of the gas of a patient in a magnet whose field lies along the patient or across. SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.patient_susceptibility")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_carried as carried
from spectramr.data.plane.datasets._scanner_twin_body import spec_of
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_library import part
from tests.unit.data.plane.datasets._twin_items import condition_of

GRE = {"family": "gradient_echo", "tr_ms": 60, "te_ms": 5, "flip_deg": 30, "ideal_spoiling": True}


def _twin(axis, patient="brain/healthy", **twin):
    anatomy = patient.split("/")[0]
    preset = {"snr0": {anatomy: 1e7}, "acceleration": 1.0, "b0_hz_max": 0.0, "b0_axis": axis}
    config = ScannerTwinConfigSchema(
        matrix=32, field_t=0.3, patients=[patient], protocols={"p": GRE},
        protocol_of={anatomy: ["p"]}, scanners={"a": preset}, susceptibility=True, **twin,
    )  # fmt: skip
    return TwinScanner.for_item(config, serves_kspace=False)


@pytest.mark.parametrize(("axis", "b0"), [("z", None), ("x", "x"), ("y", "y")])
def test_the_gas_is_magnetised_along_the_field_of_the_scanner(axis, b0):
    twin = _twin(axis)
    maps, condition = condition_of(twin)
    spec, grid = spec_of(maps, healthy=True)
    make = part("susceptibility", "patient_susceptibility", ("patient_b0",)).patient_b0
    want = make(spec, **grid, shim=twin.config.susceptibility_shim, b0=b0)
    torch.testing.assert_close(condition.scanner.b0_hz, want)


def test_the_fields_of_two_directions_are_kept_apart():
    twin = _twin("x")
    maps = twin.render("brain/healthy", 3, None, "a")
    along, across = twin.gas.of(maps), twin.gas.of(maps, b0=(1.0, 0.0, 0.0))
    assert not torch.allclose(along, across, atol=0.1)
    assert twin.gas.of(maps) is along and twin.gas.of(maps, b0=(1.0, 0.0, 0.0)) is across
    spread = [twin.gas.spread(maps, b0=b0) for b0 in (None, (1.0, 0.0, 0.0))]
    assert not torch.allclose(*spread)


def test_a_breathing_patient_keeps_the_direction(monkeypatch):
    """The field of every phase is asked for along the field of the scanner."""
    seen = []
    given = carried.tissue_and_shim

    def spy(*args, **grid):
        seen.append(grid.get("b0"))
        return given(*args, **grid)

    monkeypatch.setattr(carried, "tissue_and_shim", spy)
    patient = "abdomen/healthy"
    body = {"patient_field": "tissue", "physiology": {"levels": 2, "heartbeat": False}}
    twin = _twin("x", patient, **body)
    maps, condition = condition_of(twin, patient)
    twin.acquire("abdomen", "p", maps, condition, list(range(32)), 7)
    assert seen and set(seen) == {(1.0, 0.0, 0.0)}
