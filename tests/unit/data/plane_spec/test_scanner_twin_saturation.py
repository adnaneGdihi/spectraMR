"""What the k-space output of ``item: saturation`` refuses."""

from typing import Any

import pytest

pytest.importorskip("spectramr_io.saturation_scan", reason="needs a spectramr_io with saturation")

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.data.plane_spec.scanner_twin_options import scanner_twin_defects
from spectramr.data.plane_spec.scanner_twin_saturation import saturation_defects
from tests.unit.data.plane.datasets._quantity_items import quantity_row

PRESET = {"snr0": {"brain": 9.0}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
RING = {"coils": {"kind": "dielectric"}}


def _data(output="kspace", target="series", corrects=("noise",), scanners=None):
    twin: dict[str, Any] = {
        "item": "saturation", "matrix": 32, "patients": ["brain/healthy"],
        "protocols": {"p": {"family": "gradient_echo", "tr_ms": 40, "te_ms": 8, "flip_deg": 8}},
        "protocol_of": {"brain": ["p"]}, "scanners": scanners or {"a": PRESET},
        "corrects": list(corrects),
        "saturation": {
            "scan": {"kind": "magnetisation_transfer", "offset_hz": 2000.0}, "solutes": [],
            "train": {"b1_ut": 5.0, "pulse_ms": 10.0}, "target": target,
        },
    }  # fmt: skip
    return DataConfigSchema(
        dataset_type="scanner_twin", domain={"output": output}, scanner_twin=twin
    )


def test_a_series_is_served_as_images_and_as_kspace():
    for output in ("image", "kspace"):
        assert not saturation_defects(_data(output))
        assert "data.domain.output" not in [k for k, _ in scanner_twin_defects(_data(output))]


@pytest.mark.parametrize(
    ("more", "key"),
    [
        ({"target": "mt_ratio"}, "data.scanner_twin.saturation.target"),
        (
            {"corrects": ("noise", "receive_bias"), "scanners": {"a": PRESET | RING}},
            "data.scanner_twin.corrects",
        ),
        (
            {"scanners": {"a": PRESET | {"n_coils": 2}, "b": PRESET}},
            "data.scanner_twin.scanners",
        ),
    ],
)
def test_what_is_no_series_of_kspace_is_refused(more, key):
    assert [k for k, _ in saturation_defects(_data(**more))] == [key]
    assert key in [k for k, _ in scanner_twin_defects(_data(**more))]
    assert not saturation_defects(_data("image", **more))


def test_other_kinds_are_not_looked_at():
    plain = DataConfigSchema(dataset_type="scanner_twin", domain={"output": "kspace"})
    assert not saturation_defects(plain)


@pytest.mark.parametrize(("name", "target"), [("t1rho", "t1rho_ms"), ("press", "concentrations")])
def test_a_map_or_a_spectrum_of_a_quantity_scan_is_no_kspace_either(name, target):
    pytest.importorskip("spectramr_io.t1rho")

    def data(output, **block):
        return DataConfigSchema(
            dataset_type="scanner_twin", domain={"output": output},
            scanner_twin=quantity_row(name, block={"target": target} | block),
        )  # fmt: skip

    [(key, message)] = saturation_defects(data("kspace"))
    assert key == "data.scanner_twin.quantity.target" and target in message
    assert not saturation_defects(data("image"))
    if name == "t1rho":
        assert not saturation_defects(data("kspace", target="series"))
