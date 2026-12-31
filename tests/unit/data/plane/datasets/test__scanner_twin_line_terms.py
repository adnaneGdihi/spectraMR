"""Eddy currents across the axes and a drifting field in a slab of the scanner twin. SIMULATED."""

import pytest
import torch

pytest.importorskip(
    "spectramr_io.scanner_line_terms", reason="needs a spectramr_io with line terms"
)

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_line_terms import LineTermsSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane.datasets._scanner_twin_line_terms import line_terms, sized_terms

GRE = {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4.6, "flip_deg": 15, "ideal_spoiling": True}
MOTION = {"kind": "step", "translation_mm": 4.0}
TERMS = {
    "eddy_cross": {"eddy_cross": [["x", "y", 0.05, 5.0]]},
    "eddy_b0": {"eddy_b0": [["x", 20.0, 5.0]]},
    "field_drift": {"field_drift": {"hz_per_s": 5.0}},
    "warming": {"warming": {"settling_c": [[0.1, 5.0]]}},
}


def _item(terms=None, device="cpu", **errors):
    row = errors | ({"line_terms": terms} if terms else {})
    config = ScannerTwinConfigSchema(
        matrix=32, item="volume", volume={"partitions": 4, "slice_mm": 4.0},
        patients=["brain/healthy"], protocols={"g": GRE}, protocol_of={"brain": ["g"]},
        scanners={"a": {"snr0": {"brain": 1e7}, "acceleration": 1.0, "errors": row or None}},
    )  # fmt: skip
    scanner = TwinScanner.for_item(config, serves_kspace=False)
    scanner.device = torch.device(device)
    item = item_kind("volume").build(
        scanner, protocol="g", patient_class="brain/healthy", preset="a", patient_seed=3,
        item_seed=5, coil_seed=1,
    )  # fmt: skip
    return {k: item[k] * item["scale"] for k in ("input", "target")}


@pytest.mark.parametrize("errors", [{}, {"motion": MOTION}], ids=["still", "moving"])
@pytest.mark.parametrize("term", list(TERMS))
def test_each_term_changes_the_input_alone(term, errors):
    plain, item = _item(**errors), _item(TERMS[term], **errors)
    torch.testing.assert_close(item["target"], plain["target"], atol=1e-7, rtol=1e-5)
    change = (item["input"] - plain["input"]).norm() / plain["input"].norm()
    assert 1e-3 < change < 1.0


def test_a_warmer_magnet_lowers_the_field_with_its_strength():
    row = LineTermsSchema(warming={"c_per_s": 0.01})
    low, high = (line_terms(row, field)["field_drift"].hz_per_s for field in (0.05, 0.1))
    assert low < 0 and high == pytest.approx(2 * low)
    assert low == pytest.approx(-42.577e6 * 0.05 * 1400e-6 * 0.01, rel=1e-4)


def test_drawn_sizes_scale_the_eddy_currents_and_not_the_drift():
    row = LineTermsSchema(**TERMS["eddy_cross"], **TERMS["eddy_b0"], **TERMS["field_drift"])
    half, clean = sized_terms(row, 0.5), sized_terms(row, 0.0)
    assert half.eddy_cross == [("x", "y", 0.025, 5.0)] and half.eddy_b0 == [("x", 10.0, 5.0)]
    assert clean.eddy_cross == clean.eddy_b0 == []
    assert half.field_drift == clean.field_drift == row.field_drift
    assert line_terms(None, 3.0) == {} and sized_terms(None, 1.0) is None


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_terms_run_on_the_device_of_the_scan():
    terms = TERMS["eddy_cross"] | TERMS["eddy_b0"] | TERMS["field_drift"]
    host, device = (_item(terms, d)["input"] for d in ("cpu", "cuda"))
    assert device.is_cuda and (device.cpu() - host).norm() < 1e-3 * host.norm()
