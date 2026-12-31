"""The phantom of vials that says how far a preset distorts. SIMULATED."""

import pytest

pytest.importorskip("spectramr_io.compare_geometry", reason="needs a spectramr_io with the phantom")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_geometry import geometry_facts
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

CLEAN = {"snr0": {"brain": 500}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": (1.0, 1.0)}
SE = {"tr_ms": 500, "te_ms": 20, "ideal_spoiling": True}
GRE = {"family": "gradient_echo", "tr_ms": 100, "te_ms": 8, "flip_deg": 20, "ideal_spoiling": True}


def _facts(protocol=SE, row=None, **scanners):
    config = ScannerTwinConfigSchema(
        matrix=64, fov_mm={"brain": 220.0}, patients=["brain/healthy"], protocols={"p": protocol},
        protocol_of={"brain": ["p"]}, scanners={n: CLEAN | s for n, s in scanners.items()},
        geometry_check={"spacing_mm": 40, "radius_mm": 10} if row is None else row, susceptibility=True,
    )  # fmt: skip
    twin = TwinScanner.for_item(config, serves_kspace=False)
    return geometry_facts(twin, {"brain": 5.0}).get("geometry_check")


@pytest.mark.parametrize("protocol", [SE, GRE | {"sequence": {"acceleration": 2, "acs_lines": 8}}])
def test_a_clean_scanner_shows_the_phantom_where_it_lies(protocol):
    found = _facts(protocol, a={})["a/brain/p"]
    assert found["found"] == found["vials"] == 25
    assert found["scale"] == pytest.approx((1, 1), abs=2e-3) and found["rest_mm"] < 0.1
    # Of a pixel of 3.4 mm.
    assert 1 < found["edge_mm"] < 7


def test_a_gradient_that_is_not_linear_moves_the_vials():
    bent = {"errors": {"gradient_nonlinearity": {"x": {"x3-3xy2": 6.0}}}}
    found = _facts(a={}, b=bent)
    assert found["b/brain/p"]["raw_mm"] > 5 * found["a/brain/p"]["raw_mm"]


def test_without_the_option_nothing_is_scanned():
    config = ScannerTwinConfigSchema(
        patients=["brain/healthy"], protocols={"p": SE}, protocol_of={"brain": ["p"]}
    )
    assert geometry_facts(TwinScanner.for_item(config, serves_kspace=False), {"brain": 5.0}) == {}
